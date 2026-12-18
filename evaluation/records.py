"""Portable evaluation record I/O. Requires only NumPy, not Segmenteer or SOL."""
import hashlib,json,math,os,tempfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

SCHEMA = 'twi-evaluation-npz-v2'
COUNT_NAMES = ('tp','tn','fp','fn')
METRIC_NAMES = ('dice','iou','precision','recall','specificity','pixel_accuracy','balanced_error_rate','over_segmentation_rate','under_segmentation_rate','area_bias_pct','predicted_area_mm2','ground_truth_area_mm2','false_positive_area_mm2','false_negative_area_mm2','nsd','gt_slide_coverage_ratio','gt_outside_area_px2','evaluation_mpp_x','evaluation_mpp_y','evaluation_width','evaluation_height','evaluation_time_s','reference_vector_area_px2','reference_vector_area_mm2','prediction_outside_area_px2')

def canonical(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
def sha(x): return hashlib.sha256(x).hexdigest()
def digest(x): return sha(canonical(x).encode())
def utc(): return datetime.now(timezone.utc).isoformat()

def payload_hash(c,v):
    return sha(np.asarray(c,dtype='<i8').tobytes()+np.asarray(v,dtype='<f8').tobytes())

def atomic_npz(path,meta,counts,metrics):
    path.parent.mkdir(parents=True,exist_ok=True)
    c=np.asarray(counts,dtype='<i8'); v=np.asarray(metrics,dtype='<f8')
    meta={**meta,'schema':SCHEMA,'count_names':list(COUNT_NAMES),'metric_names':list(METRIC_NAMES),'numeric_sha256':payload_hash(c,v)}
    meta['record_sha256']=digest(meta)
    fd,tmp=tempfile.mkstemp(prefix='.pending-',suffix='.tmp',dir=path.parent)
    published=False
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,record=np.frombuffer(canonical(meta).encode(),dtype=np.uint8),counts=c,metrics=v)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path); published=True
    finally:
        if not published:Path(tmp).unlink(missing_ok=True)

def read_eval(path):
    with np.load(path,allow_pickle=False) as z:
        if len(z.files)!=3 or set(z.files)!={'record','counts','metrics'}: raise ValueError('Invalid evaluation members')
        raw=z['record']; c=z['counts']; v=z['metrics']
        if raw.ndim!=1 or raw.dtype!=np.uint8 or raw.nbytes>32*1024*1024: raise ValueError('Invalid record')
        m=json.loads(raw.tobytes())
    if m.get('schema')!=SCHEMA or m.get('metric_names')!=list(METRIC_NAMES) or m.get('count_names')!=list(COUNT_NAMES): raise ValueError('Invalid schema')
    if c.shape!=(4,) or c.dtype!=np.dtype('<i8') or v.shape!=(len(METRIC_NAMES),) or v.dtype!=np.dtype('<f8'): raise ValueError('Invalid arrays')
    if m['numeric_sha256']!=payload_hash(c,v) or m['record_sha256']!=digest({k:x for k,x in m.items() if k!='record_sha256'}): raise ValueError('Evaluation checksum mismatch')
    inference=m.get('inference_record')
    if inference is not None and m.get('prediction_record_sha256')!=digest(inference): raise ValueError('Inference metadata checksum mismatch')
    if m['status']=='evaluated':
        if inference is None or m.get('mask_sha256')!=inference.get('mask_sha256'): raise ValueError('Missing inference provenance')
        if np.any(c<0) or int(c.sum())!=m['grid']['width']*m['grid']['height']: raise ValueError('Invalid confusion counts')
        if np.isinf(v).any(): raise ValueError('Invalid metric')
        d=dict(zip(METRIC_NAMES,v)); tp,tn,fp,fn=map(int,c)
        if not tp+fn: raise ValueError('Empty reference')
        expected={'dice':2*tp/(2*tp+fp+fn),'iou':tp/(tp+fp+fn),'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else 0.,'under_segmentation_rate':fn/(tp+fn),'over_segmentation_rate':fp/(tp+fn),'pixel_accuracy':(tp+tn)/int(c.sum())}
        if any(not math.isclose(d[k],x,rel_tol=1e-12,abs_tol=1e-12) for k,x in expected.items()):raise ValueError('Inconsistent confusion-derived score')
        if not math.isfinite(d['nsd']) or not 0<=d['nsd']<=1: raise ValueError('Invalid NSD')
    elif m['status']=='evaluation_error':
        if not np.all(c==-1) or not np.isnan(v).all():raise ValueError('Invalid error record')
    else: raise ValueError('Unknown status')
    return m,c,v
