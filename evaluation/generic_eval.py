"""Evaluate bit-packed prediction masks against spatially calibrated annotations."""
from __future__ import annotations
import argparse
import os
# Set numerical library limits before importing NumPy; independent workers own CPUs.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.pop('WSI_NATIVE_MPP', None)
import csv
import fcntl
import importlib.metadata
import io
import json
import math
import platform
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import shapely
import yaml
from shapely.geometry import Polygon, mapping
from segmenteer.io.asap import _ring_from_annotation, _hex_to_rgb
from segmenteer.io.checkpoints import _record, read_checkpoint_record
from segmenteer.io.mask_store import MaskPrediction
from segmenteer.io.atomic import write_text_atomic
from segmenteer.benchmark.provenance import source_identity
from segmenteer.metrics.raster import EvaluationGrid, evaluate_raster
from common import (sig, grid_dict, from_grid, count_metrics,
                    slide_grid, compatible_calibration)
from reference import classified_reference, POLICY
from records import SCHEMA, COUNT_NAMES, METRIC_NAMES, canonical, digest, sha, utc, read_eval
import compact_store as store

HERE = Path(__file__).resolve().parent
# Presentation categories only; never an eligibility filter.
CLASSICAL = set('li otsu yen morphological watershed hsv-virchow hsv-threshold hsv-threshold-v2 fesi-rakhlin-native fesi fesi-basic entropy-masker-native entropy-masker histomicstk-native histomicstk double-pass-native double-pass canny-foreground background-subtractor'.split())

def read_reference(path):
    """Use a content snapshot, not path or mtime, as reference identity.

    Compare two reads of these small files. Retry inconsistent observations.
    Reference conversion is performed in memory.
    """
    last = None
    for attempt in range(3):
        try:
            first = path.read_bytes()
            if first == path.read_bytes():
                return first
        except OSError as exc:
            last = exc
        if attempt < 2: time.sleep(0.05 * (attempt + 1))
    raise ValueError(f'Cannot obtain a stable annotation content snapshot: {path}') from last


def reference_document(raw, suffix, tissue_groups=('tissue',), hole_groups=('hole',)):
    if suffix.lower() != '.xml':
        doc = json.loads(raw)
        # Require recognized GeoJSON classification labels.
        return doc, sha(raw)
    root = ET.fromstring(raw)
    if root.tag != 'ASAP_Annotations':
        raise ValueError('Expected ASAP_Annotations root')
    features = []
    degenerate = []
    for a in root.findall('./Annotations/Annotation'):
        name = a.get('Name', '<unnamed>')
        group = a.get('PartOfGroup', '').strip()
        kind = a.get('Type', '').strip().casefold()
        try:
            if kind not in ('polygon', 'spline'):
                raise ValueError(f'Unsupported annotation type {kind!r}')
            if group.casefold() in tissue_groups: cls = 'tissue'
            elif group.casefold() in hole_groups: cls = 'hole'
            else: raise ValueError(f'Unknown annotation group {group!r}')
            classification = {'name': cls}
            color = _hex_to_rgb(a.get('Color'))
            if color is not None: classification['color'] = color
            try:
                ring=_ring_from_annotation(a)
            except ValueError as exc:
                if 'has fewer than three distinct vertices' not in str(exc):raise
                degenerate.append({'name':name,'group':group,'reason':'fewer than three distinct finite vertices; zero polygonal area'})
                continue
            features.append({'type':'Feature', 'geometry':mapping(Polygon(ring)),
                             'properties':{'object_type':'annotation','classification':classification,
                                           'asap_name':name,'asap_group':group,'asap_color':a.get('Color'),
                                           'asap_type':kind.capitalize()}})
        except Exception as exc:
            raise ValueError(f'Annotation {name!r}: {exc}') from exc
    doc = {'type':'FeatureCollection','features':features}
    if degenerate:doc['asap_zero_area_annotations']=degenerate
    # Canonicalize XML annotations for compatibility with stored evaluation records.
    return doc, sha((json.dumps(doc, sort_keys=True, allow_nan=False)+'\n').encode())


def measurement(mpp, tolerance):
    return {'schema':SCHEMA,'package_source_sha256':source_identity()['package_source_sha256'],
            'evaluator_sha256':{f:sha((HERE/f).read_bytes()) for f in ('common.py','generic_eval.py','records.py','reference.py')},
            'mpp':mpp,'nsd_tolerance_um':tolerance,'backend':'raster-common','empty_reference_policy':'reject',
            'annotation_policy':POLICY,'geos_version':shapely.geos_version_string,
            'calibration_policy':'Native WSI header; compare prediction at rel_tol=1e-6',
            'boundary_metric':'contour-cell-edt-v1','metric_names':list(METRIC_NAMES),'count_names':list(COUNT_NAMES),
            'python_version':platform.python_version(),
            'dependencies':{k:importlib.metadata.version(k) for k in ('numpy','scipy','shapely','rasterio','affine','tifffile')}}


def compatible(old, new):
    return all(old.get(k)==v for k,v in new.items())


def inventory(root):
    root = Path(root)
    if (root / 'predictions').is_dir():
        root = root / 'predictions'
    cases={}; paths={}; cfgs={}; slides={}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/'configuration.yaml').is_file(): continue
        files=sorted(folder.glob('*.npz'))
        cfg=yaml.safe_load((folder/'configuration.yaml').read_text())
        if cfg.get('prediction_format') in ('geojson', 'xml'): continue
        if not files and cfg.get('storage_version') != 2: continue
        if cfg.get('layout')!='npz-packbits-v1' or cfg.get('run_id')!=folder.name:
            raise ValueError(f'Unsupported or inconsistent prediction configuration: {folder}')
        # The stored run ID distinguishes configurations without any whitelist.
        cid=folder.name
        if cid in ('.','..') or Path(cid).name!=cid: raise ValueError(f'Invalid run ID {cid!r}')
        options=(cfg['method'], cfg['parameters']) if cfg.get('storage_version') == 2 else None
        # All slide identities are read from existing prediction metadata, not WSI pixels.
        for p in files:
            try:
                r=read_checkpoint_record(p)
                if cfg.get('storage_version') == 2:
                    if r.get('storage_version') != 2 or r.get('run_id') != cid or r.get('config_fingerprint') != digest(cfg['configuration']):
                        raise ValueError('Prediction configuration identity mismatch')
                else:
                    o=r['provenance']['options']; current=(o['method'],o['explicit_parameters'])
                    if options is None: options=current
                    elif options!=current: raise ValueError('Mixed method parameters within run')
                image=Path(r['image_path']).resolve()
                if image.stem!=p.stem: raise ValueError('Prediction filename and WSI identity differ')
                if p.stem in slides and slides[p.stem]!=image: raise ValueError('Duplicate WSI stem with differing source paths')
                slides[p.stem]=image
                paths.setdefault(cid,{})[p.stem]=p
            except Exception as exc:
                raise ValueError(f'Invalid prediction inventory {p}: {exc}') from exc
        if options:
            method,params=options
            cases[cid]={'id':cid,'method':method,'parameters':params,'family':'classical' if method in CLASSICAL else 'deep-learning'}
            cfgs[cid]=cfg
            paths.setdefault(cid,{})
    if not cases: raise ValueError('No valid NPZ prediction runs found in experiment')
    return cases,paths,cfgs,slides


def cohort(a, slides):
    if a.dataset:
        expected={}
        with a.dataset.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                p=Path(row['path']); p=(p if p.is_absolute() else a.dataset.parent/p).resolve()
                if p.stem in expected: raise ValueError(f'Duplicate dataset stem: {p.stem}')
                expected[p.stem]=p
        if not expected or any(expected.get(s)!=p for s,p in slides.items()):
            raise ValueError('Dataset does not cover the discovered prediction identities')
        slides=expected
    if not slides: raise ValueError('No prediction slide identities; supply --dataset to evaluate a cohort with failed predictions')
    # Match exact slide stem, or the conventional _gt suffix. Refuse ambiguity.
    found=defaultdict(list)
    for p in sorted(a.ground_truth.rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.geojson','.json','.xml'):
            found[p.stem].append(p)
    refs={}; problems=[]
    for sid in sorted(slides):
        options=found[sid]+found[sid+'_gt']
        if len(options)!=1: problems.append((sid,[str(p) for p in options]))
        else: refs[sid]=options[0]
    if problems: raise ValueError(f'Missing/ambiguous ground truth for {len(problems)} slides: {problems[:12]}')
    if len(set(refs.values()))!=len(refs): raise ValueError('Annotation mapped to more than one slide')
    return dict(sorted(slides.items())),refs


def load_priors(roots, protocol, cases, destination):
    """Index compact archives once; legacy per-slide records are loaded lazily."""
    index=defaultdict(list); legacy=defaultdict(list); seen=set()
    metric_protocol={k:v for k,v in protocol.items() if k not in ('cohort_sha256','storage_format')}
    for root in roots:
        if not root.is_dir(): print('MIGRATION ROOT NOT FOUND |',root,flush=True);continue
        candidates=[root] if any((root/x).is_file() for x in ('protocol.json','configuration.yaml')) else sorted(root.glob('eval-*'))
        for directory in candidates:
            directory=directory.resolve()
            if directory in seen or directory==destination:continue
            seen.add(directory)
            compact=(directory/'protocol.json').is_file()
            try:
                old=json.loads((directory/'protocol.json').read_text()) if compact else yaml.safe_load((directory/'configuration.yaml').read_text())
                key=digest(old)
                if not directory.name.endswith(key[:12]) or not compatible(old,metric_protocol):
                    print('MIGRATION INCOMPATIBLE |',directory,flush=True);continue
                if compact:
                    for p in sorted(directory.glob('*.npz')):
                        try:
                            meta,rows=store.read(p)
                            if meta['protocol_sha256']!=key: raise ValueError('Prior archive protocol mismatch')
                        except Exception as exc:
                            print('MIGRATION REJECT |',p,str(exc),flush=True);continue
                        for sid,row in rows.items():
                            if row[0]['status']=='evaluated':index[(meta['case']['method'],sid)].append((row,str(p)))
                else:
                    raw=(directory/'configurations.json').read_bytes()
                    if sha(raw)!=old['configurations_sha256']:raise ValueError('Prior configuration checksum mismatch')
                    for c in json.loads(raw):
                        if Path(c['id']).name!=c['id']:raise ValueError('Invalid prior configuration ID')
                        legacy[c['method']].append((directory/'records'/c['id'],key,c['parameters']))
            except Exception as exc:
                raise ValueError(f'Cannot validate migration source {directory}: {exc}') from exc
    return index,legacy


def packed_prediction(p):
    """Read and validate packed bytes without unpacking until metrics are needed."""
    with zipfile.ZipFile(p) as z:
        r=_record(z)
        with z.open('mask.npy') as f: packed=np.lib.format.read_array(f,allow_pickle=False)
    if packed.dtype!=np.uint8 or packed.shape!=(r['packed_mask_bytes'],) or sha(packed.tobytes())!=r['mask_sha256']:
        raise ValueError('Packed mask checksum mismatch')
    return r,packed


def validate(r,cfg,case,sid,image,ins):
    m=r['mask']
    if cfg.get('storage_version') == 2:
        if r.get('storage_version') != 2 or r['status'] != 'success' or r['run_id'] != cfg['run_id'] or r['config_fingerprint'] != digest(cfg['configuration']):
            raise ValueError('Inconsistent prediction identity')
        if (cfg['method'], cfg['parameters']) != (case['method'], case['parameters']):
            raise ValueError('Inconsistent method parameters')
        if Path(r['image_path']).resolve() != image or image.stem != sid or r['image_fingerprint'] != ins:
            raise ValueError('Prediction slide identity mismatch or WSI changed since inference')
        return m
    prov=r['provenance']; inp=prov['input']
    if r['status']!='success' or r['run_id']!=cfg['run_id'] or r['config_fingerprint']!=digest(cfg['configuration']) or prov['configuration']!=cfg['configuration'] or prov['computation_fingerprint']!=cfg['computation_fingerprint']:
        raise ValueError('Inconsistent prediction provenance')
    if prov['options']['method']!=case['method'] or prov['options']['explicit_parameters']!=case['parameters']:
        raise ValueError('Inconsistent method parameters')
    if Path(r['image_path']).resolve()!=image or Path(inp['path']).resolve()!=image or image.stem!=sid:
        raise ValueError('Prediction slide identity mismatch')
    if r['image_fingerprint']!=ins or any(inp.get(k)!=v for k,v in ins.items()):raise ValueError('WSI changed since inference')
    return m


def reusable(row,meta,g):
    old=row[0]
    # Content and scientific identity, not annotation/prediction locations.
    return old['status']=='evaluated' and all(old.get(k)==meta[k] for k in ('slide_id','method','parameters','prediction_record_sha256','mask_sha256','annotation_sha256')) and grid_dict(from_grid(old['grid']))==grid_dict(g)


def equal_scores(x,y):
    a=x[2].copy();b=y[2].copy();i=METRIC_NAMES.index('evaluation_time_s');a[i]=b[i]=0
    return np.array_equal(x[1],y[1]) and np.array_equal(a,b,equal_nan=True)

_CTX=None

def init_worker(ctx):
    global _CTX
    _CTX=ctx


def process(task):
    sid,current=task
    a,slides,refs,ref_hashes,cases,paths,cfgs,key,prior,legacy,budget=_CTX
    counts=Counter();updates={}; image=slides[sid]
    available=[(cid,paths[cid][sid]) for cid in cases if sid in paths[cid]]
    for cid in current:
        if sid not in paths[cid]:updates[cid]=None;counts['removed_missing_prediction']+=1
    if not available:return sid,updates,counts,[]
    path=refs[sid]; problems=[]
    # One immutable reference content snapshot per slide, shared across methods.
    try:
        raw=read_reference(path)
        if sha(raw)!=ref_hashes[sid]:raise ValueError('Annotation content changed since preflight; resubmit against a stable reference directory')
        doc,ref_hash=reference_document(raw,path.suffix,a.tissue_group,a.hole_group)
        ins=sig(image)
    except Exception as exc:
        raise ValueError(f'Reference/WSI {sid}: {path}: {exc}') from exc
    grid=backend=ref=audit=None;cache={}
    for cid,p in available:
        case=cases[cid]; cfg=cfgs[cid]; start=time.perf_counter()
        meta={'protocol_sha256':key,'configuration':cid,'slide_id':sid,'method':case['method'],'parameters':case['parameters'],
              'prediction_path':str(p),'annotation_path':str(path),'annotation_sha256':ref_hash,'annotation_source_sha256':sha(raw),
              'input_signature':ins,'configuration_sha256':digest(cfg),'run_id':cfg['run_id'],'inference_record':None}
        try:
            before=sig(p);r,packed=packed_prediction(p);m=validate(r,cfg,case,sid,image,ins)
            if sig(p)!=before:raise ValueError('Prediction changed during read')
            meta.update(inference_record=r,prediction_record_sha256=digest(r),mask_sha256=r['mask_sha256'],prediction_signature=before)
            g=EvaluationGrid.create((m['native_width'],m['native_height']),tuple(m['native_mpp']),mpp=a.mpp)
            old=current.get(cid)
            if not a.verify and old is not None and reusable(old,meta,g):counts['reused']+=1;continue
            hits=[]
            if not a.verify:
                k=case['method']
                hits=[(row,src) for row,src in prior.get((k,sid),[]) if reusable(row,meta,g)]
                for folder,oldkey,params in legacy.get(k,[]):
                    if params != case['parameters']:continue
                    src=folder/(sid+'.npz')
                    if src.is_file():
                        try:row=read_eval(src)
                        except Exception as exc:
                            print('MIGRATION REJECT |',src,str(exc),flush=True);continue
                        if row[0]['protocol_sha256']==oldkey and reusable(row,meta,g):hits.append((row,str(src)))
            if hits:
                if any(not equal_scores(hits[0][0],h[0]) for h in hits[1:]):raise ValueError('Conflicting compatible prior scores; review before reuse')
                row,src=hits[0];old,c,v=row
                updates[cid]=store.signed({**old,**meta,'migrated_from':{'path':src,'record_sha256':old['record_sha256']}},c,v)
                counts['migrated']+=1;continue
            if a.migrate_only:
                if old is not None:updates[cid]=None
                counts['pending']+=1;continue
            if grid is None:grid,backend=slide_grid(image,a.mpp)
            if not compatible_calibration(g,grid):raise ValueError('Prediction disagrees with WSI header calibration')
            if ref is None:
                ref,audit=classified_reference(doc,image_size=(grid.native_width,grid.native_height),mpp=grid.native_mpp)
                audit['asap_zero_area_annotations']=doc.get('asap_zero_area_annotations',[])
                for repair in audit['annotation_repair_details']:
                    name=doc['features'][repair['feature_index']].get('properties',{}).get('asap_name')
                    if name is not None:repair['asap_name']=name
                if audit['annotation_repaired']:print('ANNOTATION REPAIRED |',sid,[(x['feature_index'],x['invalidity_reason']) for x in audit['annotation_repair_details']],flush=True)
            h,w=m['shape'];pred=MaskPrediction(np.unpackbits(packed,count=h*w,bitorder='little').reshape(h,w).view(np.bool_),m['native_width'],m['native_height'],tuple(m['native_mpp']),tuple(m['origin_level0']),tuple(m['extent_level0']))
            scores=evaluate_raster(pred,ref.geometry,grid,tolerance_um=a.nsd_tolerance_um,memory_mb=budget,reference_cache=cache)
            if not scores['ground_truth_area_mm2'] or scores['nsd'] is None:raise ValueError('Reference has no foreground at evaluation resolution')
            ct=count_metrics(scores,grid)
            scores.update(gt_outside_area_px2=ref.outside_area,reference_vector_area_px2=ref.geometry.area,reference_vector_area_mm2=ref.geometry.area*math.prod(grid.native_mpp)/1e6,evaluation_time_s=time.perf_counter()-start)
            meta.update(audit,status='evaluated',grid=grid_dict(grid),header_reader=backend,measured_at_utc=utc(),native_prediction_foreground_pixels=int(np.count_nonzero(pred.mask)))
            if sig(p)!=before:raise ValueError('Prediction changed during evaluation')
            updates[cid]=store.signed(meta,ct,[scores.get(k) if scores.get(k) is not None else np.nan for k in METRIC_NAMES]);counts['saved']+=1
            print(f'EVAL SAVED | {sid} | {cid} | Dice={scores["dice"]:.4f} | NSD={scores["nsd"]:.4f}',flush=True)
        except MemoryError as exc:
            problems.append(cid)
            if cid in current:updates[cid]=None
            print('MEMORY RETRY |',sid,cid,str(exc),flush=True)
        except Exception as exc:
            counts['error']+=1;print('EVAL ERROR |',sid,cid,str(exc),flush=True)
            updates[cid]=store.signed({**meta,'status':'evaluation_error','error':str(exc),'error_type':type(exc).__name__,'measured_at_utc':utc()},[-1]*4,[np.nan]*len(METRIC_NAMES))
        finally:
            packed=pred=None
    # A concurrent change is not committed; the next job may retry.
    if sha(read_reference(path))!=sha(raw) or sig(image)!=ins:raise ValueError(f'Reference or WSI content changed during evaluation: {sid}')
    return sid,updates,counts,problems


def run(a):
    root=a.experiment.resolve(strict=True);gt=a.ground_truth.resolve(strict=True);a.ground_truth=gt
    out=a.output.resolve() if a.output else root.with_name(root.name+'-evaluation')
    if not root.is_dir() or not gt.is_dir():raise ValueError('Experiment and ground truth must be directories')
    if any(out==p or p in out.parents or out in p.parents for p in (root,gt)):raise ValueError('Output must be separate from input directories')
    cases,paths,cfgs,slides=inventory(root);slides,refs=cohort(a,slides);ids=list(slides)
    # Validate labels and polygon repair once before launching expensive evaluation.
    # This avoids thousands of identical per-method errors for invalid references.
    failures=[]; repaired=0;degenerate=0;ref_hashes={}
    for sid,path in refs.items():
        try:
            raw=read_reference(path);ref_hashes[sid]=sha(raw)
            doc,_=reference_document(raw,path.suffix,a.tissue_group,a.hole_group)
            _,audit=classified_reference(doc);repaired+=audit['annotation_repaired_feature_count']
            for item in doc.get('asap_zero_area_annotations',[]):
                print('ANNOTATION ZERO AREA |',sid,item,flush=True);degenerate+=1
        except Exception as exc: failures.append((sid,str(path),str(exc)))
    if failures:raise ValueError(f'Ground-truth preflight failed for {len(failures)} slides: {failures[:12]}')
    print(f'GROUND TRUTH | {len(ids)} slides | {repaired} repaired features | {degenerate} zero-area annotations omitted',flush=True)
    cohort_text='slide_id\n'+''.join(x+'\n' for x in ids)
    # CSV writer handles unusual slide names without ambiguity.
    b=io.StringIO();w=csv.writer(b,lineterminator='\n');w.writerow(['slide_id']);w.writerows((x,) for x in ids);cohort_text=b.getvalue()
    protocol={**measurement(a.mpp,a.nsd_tolerance_um),'storage_format':'compact-content-v1','cohort_sha256':sha(cohort_text.encode())}
    key=digest(protocol);dest=out/f'eval-{a.mpp:g}mpp-nsd{a.nsd_tolerance_um:g}-{key[:12]}'
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.setup.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name,value in [('protocol.json',canonical(protocol)),('cohort.csv',cohort_text)]:
            p=dest/name
            if p.exists() and p.read_text()!=value:raise ValueError(f'Protocol mismatch: {p}')
            if not p.exists():write_text_atomic(p,value)
    print('EVALUATION PROTOCOL |',dest,flush=True)
    selected={cid:c for cid,c in cases.items() if not a.method or cid in a.method or c['method'] in a.method}
    if not selected or any(not any(x in (c['id'],c['method']) for c in selected.values()) for x in a.method):raise ValueError('Unknown method selection')
    prior,legacy=load_priors([out,*a.reuse_from],protocol,selected,dest)
    rows={};locks=[];total=Counter();retry=[]
    ctx=(a,slides,refs,ref_hashes,selected,paths,cfgs,key,prior,legacy,a.memory_mb/a.workers)
    try:
        for cid,c in sorted(selected.items()):
            lock=(dest/(cid+'.lock')).open('a');locks.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            p=dest/(cid+'.npz');rows[cid]={}
            if p.exists():
                meta,rows[cid]=store.read(p)
                if meta['case']!=c or meta['protocol_sha256']!=key or meta['slide_ids']!=ids:raise ValueError(f'Archive identity mismatch: {p}')
        init_worker(ctx)
        def commit(results):
            dirty=set()
            for sid,updates,counts,problems in results:
                total.update(counts)
                retry.extend((sid,cid) for cid in problems)
                for cid,row in updates.items():
                    if row is None:rows[cid].pop(sid,None)
                    else:rows[cid][sid]=row
                    dirty.add(cid)
            for cid in sorted(dirty):store.write(dest/(cid+'.npz'),selected[cid],key,ids,rows[cid])
            return len(dirty)
        pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(ctx,)) if a.workers>1 else None
        try:
            for offset in range(0,len(ids),a.save_every):
                batch=ids[offset:offset+a.save_every];tasks=[(sid,{cid:rs[sid] for cid,rs in rows.items() if sid in rs}) for sid in batch]
                n=commit(pool.map(process,tasks) if pool else map(process,tasks))
                print(f'COMMIT | {offset+len(batch)}/{len(ids)} slides | {n} archives | {dict(total)}',flush=True)
        finally:
            if pool:pool.shutdown(wait=True,cancel_futures=True)
        # Retry memory-limited cases sequentially, with the full configured budget.
        for sid,cid in list(retry):
            init_worker((a,slides,refs,ref_hashes,{cid:selected[cid]},paths,cfgs,key,prior,legacy,a.memory_mb))
            result=process((sid,{cid:rows[cid][sid]} if sid in rows[cid] else {}))
            if result[3]:
                total['error']+=1;print('MEMORY LIMIT |',sid,cid,'Increase --memory-mb or SLURM RAM',flush=True)
                # Remove obsolete scores rather than silently retain changed inputs.
                if sid in rows[cid]:rows[cid].pop(sid);store.write(dest/(cid+'.npz'),selected[cid],key,ids,rows[cid])
            else:commit([result])
        for cid,c in selected.items():
            p=dest/(cid+'.npz')
            if not p.exists():store.write(p,c,key,ids,rows[cid])
    finally:
        for lock in locks:lock.close()
    print('EVAL SUMMARY |',dict(total),flush=True)
    return int(total['error']>0)


def default_memory():
    try:
        total=int(os.environ.get('SLURM_MEM_PER_NODE','0')) or int(os.environ.get('SLURM_MEM_PER_CPU','0'))*int(os.environ.get('SLURM_CPUS_PER_TASK','1'))
    except ValueError:total=0
    return min(49152,total*.70) if total else 4096


def main(argv=None):
    p=argparse.ArgumentParser(prog='segmenteer evaluate',description=__doc__)
    p.add_argument('experiment',type=Path);p.add_argument('ground_truth',type=Path)
    p.add_argument('--output-dir','--output',dest='output',type=Path)
    p.add_argument('--dataset',type=Path,help='Optional CSV with path column to include slides without predictions')
    p.add_argument('--reuse-from',type=Path,action='append',default=[],help='Existing evaluation root or exact protocol; repeatable')
    p.add_argument('--migrate-only',action='store_true');p.add_argument('--verify',action='store_true')
    p.add_argument('--method',action='append',default=[]);p.add_argument('--mpp',type=float,default=5.);p.add_argument('--nsd-tolerance-um',type=float,default=100.)
    p.add_argument('--workers',type=int,default=min(4,int(os.environ.get('SLURM_CPUS_PER_TASK','1'))))
    p.add_argument('--memory-mb',type=float,default=default_memory());p.add_argument('--save-every',type=int,default=32)
    p.add_argument('--tissue-group',action='append',default=None);p.add_argument('--hole-group',action='append',default=None)
    a=p.parse_args(argv);a.tissue_group=tuple(x.casefold().strip() for x in (a.tissue_group or ['tissue']));a.hole_group=tuple(x.casefold().strip() for x in (a.hole_group or ['hole']))
    if set(a.tissue_group)&set(a.hole_group) or not all(math.isfinite(x) and x>0 for x in (a.mpp,a.nsd_tolerance_um,a.memory_mb)) or a.workers<1 or a.save_every<1 or (a.verify and a.migrate_only):p.error('Invalid settings')
    if 'SLURM_CPUS_PER_TASK' in os.environ and a.workers>int(os.environ['SLURM_CPUS_PER_TASK']):p.error('Workers exceed allocated CPUs')
    print(f'EVALUATION | workers={a.workers} | raster budget={a.memory_mb:g} MiB',flush=True)
    return run(a)

if __name__=='__main__':raise SystemExit(main())
