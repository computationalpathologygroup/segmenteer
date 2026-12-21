"""Store evaluation records in atomic, pickle-free configuration archives."""
import json, os, tempfile, copy
from pathlib import Path
import numpy as np
from records import canonical, digest, sha, payload_hash, SCHEMA, COUNT_NAMES, METRIC_NAMES

FORMAT='twi-evaluation-compact-v1'

def signed(meta, counts, metrics):
    m={k:v for k,v in meta.items() if k!='record_sha256'}
    c=np.asarray(counts,dtype='<i8'); v=np.asarray(metrics,dtype='<f8')
    m.update(schema=SCHEMA,count_names=list(COUNT_NAMES),metric_names=list(METRIC_NAMES),numeric_sha256=payload_hash(c,v))
    m['record_sha256']=digest(m)
    return m,c,v

def verify_row(m,c,v):
    if m.get('schema')!=SCHEMA or m.get('metric_names')!=list(METRIC_NAMES) or m.get('count_names')!=list(COUNT_NAMES): raise ValueError('Row schema mismatch')
    if m.get('numeric_sha256')!=payload_hash(c,v) or m.get('record_sha256')!=digest({k:x for k,x in m.items() if k!='record_sha256'}): raise ValueError('Row checksum mismatch')
    inf=m.get('inference_record')
    if inf is not None and m.get('prediction_record_sha256')!=digest(inf):raise ValueError('Inference record checksum mismatch')
    if m['status']=='evaluated':
        if inf is None or m.get('mask_sha256')!=inf.get('mask_sha256') or np.any(c<0) or int(c.sum())!=m['grid']['width']*m['grid']['height'] or np.isinf(v).any():raise ValueError('Invalid evaluated row')
        tp,tn,fp,fn=map(int,c);d=dict(zip(METRIC_NAMES,v))
        if not tp+fn or not 0<=d['nsd']<=1:raise ValueError('Invalid reference or NSD')
        expected={'dice':2*tp/(2*tp+fp+fn),'iou':tp/(tp+fp+fn),'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else 0.,'under_segmentation_rate':fn/(tp+fn),'over_segmentation_rate':fp/(tp+fn),'pixel_accuracy':(tp+tn)/int(c.sum())}
        if any(not np.isclose(d[k],x,rtol=1e-12,atol=1e-12) for k,x in expected.items()):raise ValueError('Inconsistent score')
    elif m['status']=='evaluation_error':
        if not np.all(c==-1) or not np.isnan(v).all():raise ValueError('Invalid error row')
    else:raise ValueError('Unknown row status')

def _intern(m, shared):
    # Store repeated immutable provenance sections once, without losing original JSON.
    m=dict(m); inf=m.get('inference_record')
    if inf is not None:
        inf=dict(inf); m['inference_record']=inf
        if isinstance(inf.get('provenance'),dict):
            prov=dict(inf['provenance']); refs={}
            for k,v in list(prov.items()):
                if k=='input':continue
                h=digest(v);shared.setdefault(h,v);refs[k]=h;del prov[k]
            inf['provenance']=prov;m['_shared_provenance']=refs
    return m

def _restore(m,shared):
    refs=m.pop('_shared_provenance',{})
    if refs:m['inference_record']['provenance'].update({k:shared[v] for k,v in refs.items()})
    return m

def write(path,case,key,ids,rows):
    ids=list(ids); index={s:i for i,s in enumerate(ids)}
    c=np.full((len(ids),len(COUNT_NAMES)),-1,dtype='<i8'); v=np.full((len(ids),len(METRIC_NAMES)),np.nan,dtype='<f8')
    rec={};shared={};status=['missing']*len(ids)
    for sid,(m,counts,metrics) in rows.items():
        i=index[sid];c[i]=counts;v[i]=metrics;rec[sid]=_intern(m,shared);status[i]=m['status']
    metadata={'format':FORMAT,'case':case,'protocol_sha256':key,'records':rec,'shared_provenance':shared,'count_names':list(COUNT_NAMES),'metric_names':list(METRIC_NAMES),'numeric_sha256':payload_hash(c,v),'slide_ids':ids,'status':status}
    metadata['sha256']=digest(metadata)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.pending-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,metadata=np.frombuffer(canonical(metadata).encode(),dtype=np.uint8),slide_ids=np.asarray(ids,dtype=str),status=np.asarray(status,dtype=str),counts=c,metrics=v,metric_names=np.asarray(METRIC_NAMES),count_names=np.asarray(COUNT_NAMES));f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)

def read(path,*,verify=True):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'metadata','slide_ids','status','counts','metrics','metric_names','count_names'}:raise ValueError('Invalid archive members')
        raw=z['metadata'];m=json.loads(raw.tobytes());ids=z['slide_ids'].tolist();status=z['status'].tolist();c=z['counts'];v=z['metrics']
        if raw.ndim!=1 or raw.dtype!=np.uint8 or z['metric_names'].tolist()!=list(METRIC_NAMES) or z['count_names'].tolist()!=list(COUNT_NAMES):raise ValueError('Invalid archive schema')
    if m.pop('sha256')!=digest(m) or m['format']!=FORMAT or m['numeric_sha256']!=payload_hash(c,v):raise ValueError('Archive checksum mismatch')
    if ids!=m['slide_ids'] or status!=m['status'] or len(set(ids))!=len(ids) or c.shape!=(len(ids),4) or v.shape!=(len(ids),len(METRIC_NAMES)) or c.dtype!=np.dtype('<i8') or v.dtype!=np.dtype('<f8'):raise ValueError('Archive layout mismatch')
    if m['metric_names']!=list(METRIC_NAMES) or m['count_names']!=list(COUNT_NAMES) or not set(m['records'])<=set(ids):raise ValueError('Invalid record index')
    shared=m.pop('shared_provenance'); rows={}
    for i,s in enumerate(ids):
        if s not in m['records']:
            if status[i]!='missing' or np.any(c[i]!=-1) or not np.isnan(v[i]).all():raise ValueError('Invalid missing row')
            continue
        r=_restore(m['records'][s],shared)
        if r['slide_id']!=s or r['configuration']!=m['case']['id'] or r['protocol_sha256']!=m['protocol_sha256'] or r['status']!=status[i] or r['method']!=m['case']['method'] or r['parameters']!=m['case']['parameters']:raise ValueError('Archive row identity mismatch')
        if verify:verify_row(r,c[i],v[i])
        rows[s]=(r,c[i],v[i])
    del m['records'];return m,rows
