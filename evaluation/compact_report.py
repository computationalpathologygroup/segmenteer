import argparse, csv, json, sys, os, math, re, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from records import METRIC_NAMES, COUNT_NAMES, digest, sha
import compact_store
import yaml
from segmenteer.plotting.metadata import load_metadata, normalize_slide

# Manuscript figure style.
DICE_COLORS = ('#D67E82', '#F0D78D', '#EEEFE9', '#B5DEE0', '#73C6E2', '#168EB3')
INK = '#252A2E'
MAGENTA = '#cf2778'
BLUE = '#73c6e2'
STAIN_NAMES = {'HE': 'H&E', 'PDL1': 'PD-L1', 'KI67': 'Ki-67', 'P16/KI67': 'p16/Ki-67'}
IHC_STAINS = {'ER','PGR','HER2','KI67','PDL1','BCL2','BCL6','CD10','MUM1','MYC','CMYC','P16','P16/KI67','CD68','CD34','SOX10','S100','P63','CKAE1/AE3','P53','PIN4','ERG','PSA','GR','AR','PTEN','SMA','CD31','CD3','CD20','SYP'}
METHOD_LABELS = {'Canny foreground':'Canny\nforeground', 'AtlasPatch-SAM2':'AtlasPatch-\nSAM2', 'TRIDENT PathProfiler':'TRIDENT\nPathProfiler', 'TRIDENT HEST':'TRIDENT\nHEST', 'NKI All Stains':'NKI All\nStains', 'TRIDENT SlideSegmenter':'TRIDENT\nSlideSegmenter', 'TRIDENT GrandQC':'TRIDENT\nGrandQC'}


def save(fig, folder, name, dpi=240):
    fig.savefig(folder / (name + '.pdf'), facecolor='white')
    print(folder / (name + '.pdf'))


def wrapped(name):
    if name in METHOD_LABELS:
        return METHOD_LABELS[name]
    return re.sub(r' \(([0-9.]+ (?:MPP)|[0-9.]+×)\)$', r'\n(\1)', name)


def plot_heatmap(meta, chosen, group, folder, metric, subtitle=None):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedLocator, FixedFormatter
    if not chosen or not meta[group].replace('', np.nan).notna().any():
        return
    values = meta[group].replace('', np.nan).fillna('Unknown')
    if group == 'Staining':
        values = values.map(lambda v: STAIN_NAMES.get(str(v).upper(), v))
    totals = values.value_counts().to_dict()
    classical = [item for item in chosen if item['family'] in CLASSICAL]
    deep = [item for item in chosen if item['family'] not in CLASSICAL]
    order = classical + deep
    data = {}
    for label in totals:
        ids = values.index[values.eq(label)]
        data[label] = [float(np.mean(v)) if (v := [it['scores'][sid] for sid in ids if sid in it['scores'] and np.isfinite(it['scores'][sid])]) else np.nan for it in order]
    # Across-method mean of displayed finite group means; never score missing cells as zero.
    means = {k:float(np.mean([x for x in v if np.isfinite(x)])) if np.isfinite(v).any() else np.nan for k,v in data.items()}
    def band(s):
        if group != 'Staining': return 0
        if str(s).upper() in {'H&E','HE','PAS','HHGM'}: return 0
        return 1 if totals[s]>=10 else 2 if totals[s]>1 else 3
    first_stains={'H&E':0,'HE':0,'PAS':1,'HHGM':2}
    labels = sorted(totals, key=lambda s:(band(s), first_stains.get(str(s).upper(),3) if group=='Staining' and band(s)==0 else 0, -means[s] if np.isfinite(means[s]) else float('inf'), str(s).casefold()))
    # Figure dimensions in points, with the origin at the top left.
    W=655.2; top=38.0776; rowstep=17.64; gap=19.5; tile_h=15.5147
    ys=[]; y=top; prev=None
    for s in labels:
        if prev is not None and band(s)!=prev: y+=gap
        ys.append(y); y+=rowstep; prev=band(s)
    last=ys[-1]+tile_h
    H=last+124.0463
    fig=plt.figure(figsize=(W/72,H/72),dpi=160,facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.set_axis_off()
    left,right=169.0163,547.0; family_gap=18.872 if classical and deep else 0
    # Maintain a fixed figure width across method counts.
    step=(right-left-family_gap)/(len(order)-.10)
    tw=.90*step
    xs=[left+j*step+(family_gap if classical and deep and j>=len(classical) else 0) for j in range(len(order))]
    cmap=LinearSegmentedColormap.from_list('segmenteer_dice',DICE_COLORS,N=512); norm=Normalize(0,1,clip=True)
    for s,y in zip(labels,ys):
        ax.text(162.5,y+tile_h/2,f'{s} (N={totals[s]})',ha='right',va='center',fontsize=9.5,color=INK)
        for x,v in zip(xs,data[s]):
            ax.add_patch(Rectangle((x,y),tw,tile_h,facecolor=cmap(norm(v)) if np.isfinite(v) else '#E4E4E4',edgecolor='white',linewidth=.62))
            ax.text(x+tw/2,y+tile_h/2,f'{v:.2f}' if np.isfinite(v) else '—',ha='center',va='center',fontsize=10.5,color='#1C2931')
        v=means[s]
        if np.isfinite(v):
            ax.add_patch(Rectangle((561.6,y+(tile_h-6)/2),49.1*v,6,facecolor='#566b75',edgecolor='none'))
            ax.text(561.6+49.1*v+4,y+tile_h/2,f'{v:.2f}',ha='left',va='center',fontsize=8,color=INK)
    texts=[ax.text(x+tw/2,last+6,wrapped(it['display']['method']),ha='right',va='top',rotation=60,rotation_mode='anchor',multialignment='right',fontsize=9.5,color=INK) for x,it in zip(xs,order)]
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    lowest=min(t.get_window_extent(renderer).y0 for t in texts)
    br=max(last+88,ax.transData.inverted().transform((0,lowest))[1]+12)
    # Extend page only if a longer actual method label would otherwise clip.
    if br+30>H:
        H=br+30;fig.set_size_inches(W/72,H/72);ax.set_ylim(H,0)
    for a,b,label in ((0,len(classical)-1,'Classical methods'),(len(classical),len(order)-1,'Deep learning')):
        if b<a:continue
        x1,x2=xs[a]-2,xs[b]+tw+2
        ax.plot([x1,x1,x2,x2],[br-3.4,br,br,br-3.4],color='#73777B',lw=.55)
        ax.text((x1+x2)/2,br+6,label,ha='center',va='top',fontsize=10,color='#384044')
    # Right-hand summary axis, and original low-to-high gradient legend.
    ax.plot([561.6,561.6],[top-0.64,last+1.9],color='#73777B',lw=.55)
    ax.plot([561.6,610.7],[last+1.9,last+1.9],color='#73777B',lw=.55)
    for v in (0,.5,1):
        x=561.6+49.1*v; ax.plot([x,x],[last+1.9,last+4.4],color='#73777B',lw=.55)
        ax.text(x,last+6,f'{v:g}',ha='center',va='top',fontsize=8,color=INK)
    title='Mean Dice' if metric=='dice' else 'Mean NSD'
    ax.text(561.6,last+20,title+'\nacross methods',ha='left',va='top',fontsize=9.5,color=INK)
    lx,ly,lw,lh=69.6,last+42.2,75.6,5.5
    for j in range(120):
        ax.add_patch(Rectangle((lx+j*lw/120,ly),lw/120+.04,lh,facecolor=cmap((j+.5)/120),edgecolor='none'))
    ax.add_patch(Rectangle((lx,ly),lw,lh,facecolor='none',edgecolor='#5D6670',linewidth=.55))
    ax.text(lx,ly-7,title,ha='left',va='bottom',fontsize=9.5,color=INK)
    for v,ha in ((0,'left'),(.5,'center'),(1,'right')):ax.text(lx+v*lw,ly+lh+5,f'{v:g}',ha=ha,va='top',fontsize=8.5,color=INK)
    name={'Organ':'organ_generalization','Data source':'data_source_generalization','Staining':'stain_generalization','Centre':'centre_generalization'}[group]+'_'+metric
    save(fig,folder,name);plt.close(fig)
    # Explicit cell denominators and group means are retained outside the artwork.
    pd.DataFrame([{'group':s,'configuration':it['run'],'mean':v,'evaluated':sum(sid in it['scores'] and np.isfinite(it['scores'][sid]) for sid in values.index[values.eq(s)]),'group_n':totals[s],'across_methods_mean':means[s]} for s in labels for it,v in zip(order,data[s])]).to_csv(folder/(name+'_cells.csv'),index=False)


def plot_pareto(chosen, timing, public, folder, metric, subtitle):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
    if not chosen or not public[0]['paired_n']:
        return
    agg = pd.DataFrame([{'name': row['method'], 'dice': row['paired_dice'], 'time': row['seconds'], 'device': ','.join(sorted(set(timing[item['run']].get('device', pd.Series(dtype=str)).dropna().astype(str))))} for item,row in zip(chosen,public)]).sort_values('time').reset_index(drop=True)
    x,y=agg.time.to_numpy(),agg.dice.to_numpy()
    agg['frontier']=[not np.any((x<=xi)&(y>=yi)&((x<xi)|(y>yi))) for xi,yi in zip(x,y)]
    labels={'Canny foreground':(5,5),'AtlasPatch-SAM2':(-6,9),'SlideSegmenter':(5,-4),'TRIDENT PathProfiler':(5,-7),'Entropy masker (5 MPP)':(4,5),'TRIDENT HEST':(-5,-6),'FESI (10 MPP)':(-5,-6),'BigPicture':(5,5),'CxTissueSeg':(5,6),'NKI All Stains':(5,-7)}
    def setup(ax):
        ax.set_facecolor('white')
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
        for side in ('left','bottom'):
            ax.spines[side].set_linewidth(.6)
            ax.spines[side].set_color('#30373c')
        ax.tick_params(labelsize=10,length=3,color='#30373c')
    def draw(ax,small):
        setup(ax)
        ax.set_xscale('log')
        ax.set_xlim(min(x)*.5,max(x)*(1.8 if not small else 1.45))
        ax.set_ylim(max(0,min(.65,float(min(y))-.025)),min(1.02,max(.973,float(max(y))+.025)))
        ax.grid(axis='y',linewidth=.4,color='#dce8ed')
        ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        front=agg[agg.frontier]
        ax.plot(front.time,front.dice,color=MAGENTA,lw=1.1,zorder=3)
        for r in agg.itertuples():
            ax.scatter(r.time,r.dice,s=38 if small else 47,marker='s' if 'cuda' in r.device.casefold() else 'o' if 'cpu' in r.device.casefold() else 'D',color=MAGENTA if r.frontier else BLUE,edgecolor='#9c235e' if r.frontier else '#168eb3',linewidth=.6,zorder=4)
        ax.set_ylabel(('Mean Dice' if metric=='dice' else 'Mean NSD'),fontsize=11)
        ax.set_xlabel('Mean processing time per WSI (s)',fontsize=10.5)
        from matplotlib.transforms import Bbox
        fig=ax.figure
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        bounds=ax.get_window_extent(renderer)
        radius=np.sqrt(38 if small else 47)*fig.dpi/144+1.6
        markers=[Bbox.from_bounds(px-radius,py-radius,2*radius,2*radius) for px,py in ax.transData.transform(np.column_stack([x,y]))]
        occupied=[]
        for r in agg.itertuples():
            dx,dy=labels.get(r.name,(5,5))
            options=[(dx,dy)]+[(sx*d,sy*h) for d in (6,12,20,32,46,60) for h in (6,12,20,32,46) for sx,sy in ((1,1),(-1,1),(1,-1),(-1,-1))]
            for ox,oy in options:
                t=ax.annotate(wrapped(r.name),(r.time,r.dice),xytext=(ox,oy),textcoords='offset points',ha='right' if ox<0 else 'left',va='center',fontsize=8.5,color=MAGENTA if r.frontier else '#263238',zorder=5)
                box=t.get_window_extent(renderer).expanded(1.02,1.06)
                if bounds.contains(box.x0,box.y0) and bounds.contains(box.x1,box.y1) and not any(box.overlaps(b) for b in occupied+markers):
                    occupied.append(box)
                    break
                t.remove()
            else:
                ax.annotate(wrapped(r.name),(r.time,r.dice),xytext=(dx,dy),textcoords='offset points',fontsize=8.5,color=MAGENTA if r.frontier else '#263238',zorder=5)
                print(f'{folder.name}: inspect Pareto label placement for {r.name}')
    fig,ax=plt.subplots(figsize=(7.2,4.0))
    fig.subplots_adjust(left=.115,right=.965,bottom=.17,top=.965)
    draw(ax,False)
    save(fig,folder,'pareto_top10_single_'+metric)
    plt.close(fig)
    fig=plt.figure(figsize=(9,3.9),facecolor='white')
    ax=fig.add_axes([50.544/648,(280.8-237.276)/280.8,(361.092-50.544)/648,(237.276-19.656)/280.8])
    bx=fig.add_axes([487.3/648,(280.8-237.276)/280.8,(635.4-487.3)/648,(237.276-19.656)/280.8])
    draw(ax,True)
    setup(bx)
    bx.set_xscale('log')
    ordered=agg.sort_values('dice',ascending=False)
    by_name={item['display']['method']:timing[item['run']] for item in chosen}
    names=list(ordered.name)
    for row,r in enumerate(ordered.itertuples()):
        vals=by_name[r.name].total_processing_time_s.to_numpy(float)
        p10,p25,p50,p75,p90=np.percentile(vals,[10,25,50,75,90])
        c=MAGENTA if r.frontier else BLUE
        pos=len(names)-1-row
        bx.plot([p10,p90],[pos,pos],color=c,linewidth=.8,zorder=2)
        bx.plot([p25,p75],[pos,pos],color=c,linewidth=3.3,solid_capstyle='butt',zorder=3)
        bx.scatter([p50],[pos],s=16,marker='o',facecolor='white',edgecolor='#30373c',linewidth=.7,zorder=4)
    bx.set_yticks(range(len(names)),names[::-1],fontsize=9)
    bx.tick_params(axis='y',length=0,pad=5)
    bx.set_ylim(-.6,len(names)-.4)
    bx.set_xlabel('Processing time (s)',fontsize=10.5)
    bx.xaxis.set_major_locator(LogLocator(base=10,subs=(1,)))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.grid(axis='x',linewidth=.4,color='#dce8ed')
    fig.text(38.8/648,.985,'a',fontsize=10,fontweight='bold',va='top',color=INK)
    fig.text(475/648,.985,'b',fontsize=10,fontweight='bold',va='top',color=INK)
    save(fig,folder,'pareto_top10_two_panel_'+metric)
    plt.close(fig)


METHOD_NAMES={'nki-all-stains-native':'NKI All Stains','atlaspatch-sam2-native':'AtlasPatch-SAM2','cx-tissue-seg-native':'CxTissueSeg','slidesegmenter-native':'SlideSegmenter','bigpicture-native':'BigPicture','icgi-nnunetv2-native':'ICGI nnU-Net v2','icgi-resenc-native':'ICGI ResEnc','hest-native':'HEST','tissueqc-native':'TissueQC','grandqc-native':'GrandQC','pathprofiler-native':'PathProfiler','entropy-masker-native':'Entropy masker','fesi-rakhlin-native':'FESI–Rakhlin','fesi':'FESI (legacy)','fesi-basic':'FESI-basic (legacy)','entropy-masker':'Entropy masker (legacy)','hsv-threshold-v2':'HSV threshold v2','hsv-threshold':'HSV threshold','canny-foreground':'Canny foreground','otsu':'Otsu','fastsam':'FastSAM','histomicstk-native':'HistomicsTK','li':'Li','yen':'Yen','hsv-virchow':'HSV Virchow'}

def display(c):
    p=c['parameters']; name=METHOD_NAMES.get(c['method'],c['method'].removesuffix('-native').replace('-',' ').title())
    if 'mpp' in p: name+=f" ({p['mpp']:g} MPP)"
    elif 'target_magnification' in p: name+=f" ({p['target_magnification']:g}×)"
    if p.get('holes_are_tissue') is False: name+=' [holes excluded]'
    return name

def overview_label(c):
    """Include the configured resolution in the method label."""
    label = display(c)
    if c['method'].startswith('trident-'):
        label = label.replace('Trident ', 'TRIDENT ', 1).replace('Pathprofiler', 'PathProfiler').replace(' Hest', ' HEST').replace(' Grandqc', ' GrandQC')
    if not any(key in c['parameters'] for key in ('mpp', 'target_magnification')):
        label += ' (Native)' if c['method'].endswith('-native') else ' (Default)'
    return label

def figure_name(c):
    if c['method'] in {'entropy-masker-native','entropy-masker','fesi','fesi-basic','fesi-rakhlin-native','otsu','hsv-threshold-v2','hsv-threshold','li','yen','watershed'}: return display(c)
    return METHOD_NAMES.get(c['method'],display(c))

def finite_number(x):
    return isinstance(x,(int,float,np.number)) and not isinstance(x,bool) and math.isfinite(x)

def summary(frame,cols,group_cols):
    rows=[]
    for key, g in frame.groupby(group_cols,dropna=False):
        if not isinstance(key,tuple): key=(key,)
        for col in cols:
            if col not in g: continue
            v=pd.to_numeric(g[col],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            if v.empty: continue
            q=v.quantile([.1,.25,.5,.75,.9,.95]); r=dict(zip(group_cols,key));r.update(metric=col,n=len(v),mean=v.mean(),std=v.std(),median=q[.5],p10=q[.1],q1=q[.25],q3=q[.75],iqr=q[.75]-q[.25],p90=q[.9],p95=q[.95],minimum=v.min(),maximum=v.max());rows.append(r)
    return pd.DataFrame(rows)

# Statistical reporting.
BOOTSTRAP_REPLICATES=10000
BOOTSTRAP_SEED=20261122
CLUSTER_COLUMN=None
CONFIRMED_INFERENCE_FAILURES=[]
TABLE_METRICS=['dice','nsd','iou','precision','recall','specificity','pixel_accuracy','balanced_error_rate','over_segmentation_rate','under_segmentation_rate','severe_failure_pct']
def csv_value(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v

def compute_index(root):
    """Index measurements by prediction identity, never by slide name alone."""
    from segmenteer.benchmark.compute_measurements import archives, read_measurements
    index, attempts, sessions = {}, [], []
    for path in archives(root):
        header, rows = read_measurements(path)
        for sid, session in header['sessions'].items():
            sessions.append({'run_id': header['run_id'], **session})
        for r in rows:
            attempts.append(r)
            if r['status'] == 'success' and r.get('prediction_id'):
                index[(r['run_id'], r['slide_id'], r['prediction_id'])] = r
    return index, attempts, sessions


def export_inference(root,dest,ids):
    if not root.is_dir():
        print(f'Inference directory unavailable: {root}',flush=True);return
    from segmenteer.io.checkpoints import read_checkpoint_record
    valid=set(ids); rows=[]; errors=[]
    experiment=root
    if (root/'predictions').is_dir(): root=root/'predictions'
    for folder in sorted(root.iterdir()):
        if not (folder/'configuration.yaml').is_file():continue
        for f in sorted(folder.glob('*.npz')):
            if f.stem not in valid:continue
            try:
                r=read_checkpoint_record(f)
                if r.get('run_id')!=folder.name or Path(r.get('image_path','')).stem!=f.stem:raise ValueError('prediction identity mismatch')
                rows.append({**{k:csv_value(v) for k,v in r.items()},'slide_id':f.stem,'prediction_file':str(f)})
            except Exception as e:errors.append({'run_id':folder.name,'slide_id':f.stem,'error':str(e)})
    pd.DataFrame(errors,columns=['run_id','slide_id','error']).to_csv(dest/'inference_export_issues.csv',index=False)
    if rows:
        f=pd.DataFrame(rows);f.to_csv(dest/'inference_per_slide.csv',index=False)
        d=dest/'inference_by_run';d.mkdir(exist_ok=True)
        for k,g in f.groupby('run_id'):g.to_csv(d/(k+'.csv'),index=False)
        cols=[k for k in f if k.endswith(('_s','_bytes','_megapixel')) or k in ('native_pixels','processed_pixels','magnification_used')]
        summary(f[f.status.eq('success')],cols,['run_id','timing_group'] if 'timing_group' in f else ['run_id']).to_csv(dest/'inference_statistics.csv',index=False)
    try:
        from segmenteer.benchmark.timing import collect_timings
        attempts=[{k:csv_value(v) for k,v in r.items()} for r in collect_timings(experiment) if Path(r.get('filename','')).stem in valid]
        if attempts:pd.DataFrame(attempts).to_csv(dest/'inference_latest_attempts.csv',index=False)
    except Exception as e:print(f'Native timing index unavailable: {e}',flush=True)

def export_per_configuration(dest,cases,ids,meta,records):
    base=pd.DataFrame({'slide_id':ids}).join(meta,on='slide_id');d=dest/'per_configuration';d.mkdir();all_frames=[]
    for c in cases:
        k=c['id'];f=base.copy();obs=pd.DataFrame(records.get(k,[]))
        if not obs.empty:f=f.merge(obs,on='slide_id',how='left',validate='one_to_one')
        for col,val in [('configuration',k),('method',c['method']),('display',display(c)),('family',c['family'])]:f[col]=val
        f['parameters_json']=json.dumps(c['parameters'],sort_keys=True)
        f['evaluation_status']=f['evaluation_status'].fillna('no_checkpoint') if 'evaluation_status' in f else 'no_checkpoint'
        for col in (*METRIC_NAMES,*COUNT_NAMES):
            if col not in f:f[col]=np.nan
        f.to_csv(d/(k+'.csv'),index=False);all_frames.append(f)
    full=pd.concat(all_frames,ignore_index=True);full.to_csv(dest/'all_evaluation_records.csv',index=False)
    d=dest/'per_method';d.mkdir()
    for k,g in full.groupby('method'):g.to_csv(d/(k+'.csv'),index=False)

def stain_stratum(label):
    v=str(label).strip().casefold()
    if not v or v in ('unknown','nan','none'):return 'Unknown'
    return 'H&E' if re.sub(r'[\s&\-_/]+','',v) in {'he','hematoxylineosin','haematoxylineosin'} else 'Non-H&E'

def bootstrap_rows(f,k):
    from statistics import NormalDist
    rng=np.random.default_rng(BOOTSTRAP_SEED);f=f.copy();f['stratum']=f.Staining.map(stain_stratum);f['severe_failure_pct']=np.where(f.dice.notna(),100*(f.dice<.5),np.nan)
    groups={g:f.loc[f.stratum.eq(g),TABLE_METRICS].to_numpy(float) for g in ('H&E','Non-H&E','Unknown')};res=[];boot={}
    for g,y in groups.items():
        n=len(y);valid=np.isfinite(y);y0=np.where(valid,y,0.);s=np.zeros((BOOTSTRAP_REPLICATES,len(TABLE_METRICS)));c=np.zeros_like(s)
        if n:
            for i in range(0,BOOTSTRAP_REPLICATES,250):
                w=rng.multinomial(n,np.full(n,1/n),size=min(250,BOOTSTRAP_REPLICATES-i));s[i:i+len(w)]=w@y0;c[i:i+len(w)]=w@valid.astype(float)
        boot[g]=(s,c)
    for g in ('Overall',*groups):
        keys=list(groups) if g=='Overall' else [g];y=np.concatenate([groups[x] for x in keys]);s=sum(boot[x][0] for x in keys);c=sum(boot[x][1] for x in keys);bs=np.divide(s,c,out=np.full_like(s,np.nan),where=c>0)
        for j,m in enumerate(TABLE_METRICS):
            v=y[:,j];v=v[np.isfinite(v)];n=len(v);mean=v.mean() if n else np.nan;bv=bs[:,j];bv=bv[np.isfinite(bv)];lo,hi=np.quantile(bv,[.025,.975]) if len(bv) else (np.nan,np.nan)
            if m=='severe_failure_pct' and n:
                z=NormalDist().inv_cdf(.975);p=mean/100;d=1+z*z/n;mid=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;lo,hi=100*max(0,mid-r),100*min(1,mid+r)
            q1,med,q3=np.quantile(v,[.25,.5,.75]) if n else (np.nan,np.nan,np.nan)
            res.append(dict(configuration=k,group=g,metric=m,n_scored=n,mean=mean,ci_lower=lo,ci_upper=hi,median=med,q1=q1,q3=q3,iqr=q3-q1,std=v.std(ddof=1) if n>1 else np.nan))
    return res

def export_tables(dest,df,meta,frames,chosen_ids,common,paired,byid,selected_only=False,all_method_ids=None):
    d=dest/'latex';d.mkdir();available=[];matched=[]
    all_method_ids = list(chosen_ids if all_method_ids is None else all_method_ids)
    table_ids = set(chosen_ids) | set(all_method_ids)
    for k,f in frames.items():
        if selected_only and k not in table_ids:continue
        print(f'BOOTSTRAP | {k}',flush=True)
        ar=bootstrap_rows(f,k);available+=ar
        if paired and set(common).issubset(f.index):
            ordered_common=sorted(common)
            # Bootstrap is order-dependent with a fixed seed; reuse only for identical row order.
            matched+=ar if list(f.index)==ordered_common else bootstrap_rows(f.loc[ordered_common],k)
    pd.DataFrame(available).to_csv(dest/'bootstrap_statistics_available.csv',index=False);pd.DataFrame(matched,columns=list(available[0])).to_csv(dest/'bootstrap_statistics_matched.csv',index=False)
    chosen=[{'run_id':k,'label':display(byid[k]),'algorithm_id':byid[k]['method']} for k in chosen_ids]
    use=matched if paired else available;lookup={(r['configuration'],r['metric'],r['group']):r for r in use}
    stats={m:{g:[lookup[k,m,g] for k in chosen_ids] for g in ('Overall','H&E','Non-H&E')} for m in TABLE_METRICS}
    meta_used=meta.loc[sorted(common)] if paired else meta
    for compact in (False,True):
        output_latex(d/('table1_compact.tex' if compact else 'table1_full_ci.tex'),chosen,meta_used.to_dict('index'),stats,compact=compact,paired=paired,expected=len(meta))
    all_methods = [{'run_id': k, 'label': overview_label(byid[k]),
                    'algorithm_id': byid[k]['method']} for k in all_method_ids]
    output_overall_latex(d/'table2_accuracy.tex', all_methods, lookup, expected=len(meta))
    top_methods = [{'run_id': k, 'label': overview_label(byid[k]),
                    'algorithm_id': byid[k]['method']} for k in chosen_ids]
    output_overall_latex(d/'table2_accuracy_top10.tex', top_methods, lookup,
                         expected=len(meta), top=True)
    lines=[r'\begin{table}[!htbp]',r'\centering',r'\caption{Computational performance of selected algorithms.}',r'\label{tab:twi_efficiency}',r'\begingroup\fontsize{8.5}{10.0}\selectfont',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}',r'\toprule',r'Method & N time & Mean (s) & Median (s) & P10--P90 (s) & RAM (MiB) & VRAM (MiB) \\',r'\midrule']
    def fmt(x,digits=2):return f'{x:.{digits}f}' if np.isfinite(x) else '--'
    for item in chosen:
        k=item['run_id'];f=frames[k].loc[sorted(common)] if paired else frames[k]
        v=pd.to_numeric(f.get('total_processing_time_s',pd.Series(np.nan,index=f.index)),errors='coerce');v=v[np.isfinite(v)&v.gt(0)]
        def mem(c):
            m=pd.to_numeric(f.get(c,pd.Series(np.nan,index=f.index)),errors='coerce');m=m[np.isfinite(m)&m.ge(0)]/2**20;return fmt(m.median(),1)
        cells=[latex_two_line_name(item['label'],item['algorithm_id']),str(len(v)),fmt(v.mean()),fmt(v.median()),fmt(v.quantile(.1))+'--'+fmt(v.quantile(.9)) if len(v) else '--',mem('peak_host_memory_bytes'),mem('peak_gpu_memory_bytes')]
        lines.append(' & '.join(cells)+r' \\[3.7pt]')
    lines += [r'\bottomrule',r'\end{tabular*}',r'\par\vspace{5pt}',r'\parbox{\linewidth}{\fontsize{8}{9.7}\selectfont\textit{Notes.} Total processing time per WSI. RAM and VRAM are medians of recorded peak host and GPU allocated memory. Missing measurements are not zero. Timing denominators may differ; see timing-group CSVs for hardware details. Superscript (T) denotes a TRIDENT implementation.}',r'\endgroup',r'\end{table}']
    (d/'table3_efficiency.tex').write_text('\n'.join(lines)+'\n')
    (d/'tables.tex').write_text('\\documentclass[10pt]{article}\n\\usepackage[margin=0.75in,letterpaper]{geometry}\n\\usepackage{booktabs,array,xcolor,longtable}\n\\begin{document}\n\\input{table2_accuracy.tex}\\clearpage\n\\input{table2_accuracy_top10.tex}\\clearpage\n\\input{table1_full_ci.tex}\\clearpage\n\\input{table3_efficiency.tex}\\clearpage\n\\end{document}\n')


def latex_escape(value: str) -> str:
    subs = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_",
            "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$",
            "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(subs.get(c, c) for c in value).replace("×",r"\ensuremath{\times}").replace("–","--")

def latex_cell(stat: dict, *, percent=False, ci=True, bold=False) -> str:
    if stat["n_scored"] == 0:
        return "--"
    fmt = "{:.1f}" if percent else "{:.3f}"
    mean = fmt.format(stat["mean"])
    if bold:
        mean = r"\textbf{" + mean + "}"
    if not ci:
        return mean
    ci_text = "[" + fmt.format(stat["ci_lower"]) + "--" + fmt.format(stat["ci_upper"]) + "]"
    return r"\shortstack[c]{" + mean + r"\\{\tiny " + ci_text + "}}"


def output_overall_latex(path: Path, selected: list, lookup: dict, *, expected: int, top: bool = False):
    """Export ranked accuracy for the supplied set of method configurations."""
    columns = ('dice', 'nsd', 'iou', 'severe_failure_pct',
               'under_segmentation_rate', 'over_segmentation_rate')
    digits = (3, 3, 3, 1, 3, 3)
    winners = []
    for j, metric in enumerate(columns):
        values = [round(r['mean'], digits[j]) for item in selected
                  if (r := lookup[item['run_id'], metric, 'Overall'])['n_scored']
                  and np.isfinite(r['mean'])]
        winners.append((max if j < 3 else min)(values) if values else None)
    header = (r'\textbf{Method} & \textbf{Dice (95\% CI)} & \textbf{NSD} & '
              r'\textbf{IoU} & \textbf{Fail (\%)} & \textbf{FN/GT} & \textbf{FP/GT} \\')
    lines = [r'\begingroup', r'\fontsize{10}{12}\selectfont',
             r'\setlength{\tabcolsep}{0pt}', r'\renewcommand{\arraystretch}{1.13}',
             r'\setlength{\LTleft}{0pt}', r'\setlength{\LTright}{0pt}',
             r'\setlength{\LTcapwidth}{\linewidth}',
             r'\begin{longtable}{@{}>{\raggedright\arraybackslash}p{.315\linewidth}'
             r'>{\raggedleft\arraybackslash}p{.235\linewidth}'
             r'*{5}{>{\raggedleft\arraybackslash}p{.09\linewidth}}@{}}',
             r'\caption{Overall tissue-background segmentation performance of '
             + (f'the top {len(selected)} methods' if top else f'all {len(selected)} eligible methods')
             + r' (one selected configuration per method).}'
             + (r'\label{tab:twi_overall_top10}\\' if top else r'\label{tab:twi_overall}\\'),
             r'\toprule', header, r'\midrule',
             r'\endfirsthead',
             r'\toprule', header, r'\midrule', r'\endhead',
             r'\midrule\multicolumn{7}{r}{\small Continued on next page}\\', r'\endfoot',
             r'\bottomrule', r'\endlastfoot']
    for item in selected:
        cells = [latex_method_name(item['label'], item.get('algorithm_id', ''))]
        for j, metric in enumerate(columns):
            r = lookup[item['run_id'], metric, 'Overall']
            if not r['n_scored'] or not np.isfinite(r['mean']):
                cells.append('--'); continue
            value = f"{r['mean']:.{digits[j]}f}"
            if round(r['mean'], digits[j]) == winners[j]:
                value = r'\textbf{' + value + '}'
            if j == 0 and np.isfinite(r['ci_lower']) and np.isfinite(r['ci_upper']):
                value += r'\,{' + r'\footnotesize ' + f"[{r['ci_lower']:.3f}--{r['ci_upper']:.3f}]" + '}'
            cells.append(value)
        lines.append(' & '.join(cells) + r' \\')
    notes = (f'{expected} expected slides. Configurations ranked by mean Dice. '
             'Fail denotes the percentage of scored slides with Dice below 0.50, not inference failures. '
             'FN/GT and FP/GT are false-negative and false-positive areas divided by ground-truth tissue area. '
             'Dice CIs use stain-stratified slide bootstrap resampling '
             f'({BOOTSTRAP_REPLICATES:,} draws). Bold indicates best displayed values, including ties. '
             'Configuration selection is not accounted for in the intervals. Missing or failed evaluations '
             'are not imputed; see coverage.csv for coverage details.')
    if any(is_trident(item.get('algorithm_id', ''), item['label']) for item in selected):
        notes += ' Superscript (T) denotes a TRIDENT implementation.'
    lines += [r'\end{longtable}', r'\noindent\parbox{\linewidth}{\fontsize{8}{10}\selectfont '
              r'\textit{Notes.} ' + latex_escape(notes) + '}', r'\endgroup']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

TRIDENT_METHOD_NAMES = {
    "trident-pathprofiler": "PathProfiler",
    "trident-hest": "HEST",
    "trident-grandqc": "GrandQC",
    "trident-rtlucassen": "SlideSegmenter",
    "trident-rtlucassen-v2": "SlideSegmenter v2",
    "trident-cpg": "CPG",
}


def is_trident(algorithm: str, label: str = "") -> bool:
    return algorithm.replace("_", "-").lower().startswith("trident-") or label.lower().startswith("trident ")


def method_name_parts(label: str, algorithm: str) -> tuple[str, str, bool]:
    """Separate the display name and its configuration suffix."""
    base, separator, setting = label.partition(" (")
    trident = is_trident(algorithm, label)
    if trident:
        base = TRIDENT_METHOD_NAMES.get(algorithm.replace("_", "-").lower(),
                                        re.sub(r"^trident\s+", "", base, flags=re.I))
    return base, separator + setting if separator else "", trident


def latex_method_name(label: str, algorithm: str) -> str:
    """Render TRIDENT identifiers as a superscript beside the method name."""
    base, setting, trident = method_name_parts(label, algorithm)
    return latex_escape(base) + (r"\textsuperscript{(T)}" if trident else "") + latex_escape(setting)


def latex_two_line_name(label: str, algorithm: str) -> str:
    """Format method labels on two baseline-aligned lines."""
    base, setting, trident = method_name_parts(label, algorithm)
    if trident:
        first = latex_escape(base) + r"\textsuperscript{(T)}"
        second = latex_escape(setting.strip()) if setting else r"\strut"
        return r"\shortstack[l]{" + first + r"\\" + second + "}"
    if algorithm == "atlaspatch_sam2":
        parts = ("AtlasPatch-", "SAM2")
    elif algorithm == "bigpicture":
        # Hole filling is reported in the notes, rather than crowding the label.
        base, match = label.split(" (", 1) if " (" in label else (label, "")
        parts = (base, "(" + match.split(");")[0].rstrip(")") + ")" if match else "")
    elif " (" in label:
        a, b = label.split(" (", 1)
        parts = (a, "(" + b)
    elif " " in label:
        words = label.split()
        cut = max(1, min(range(1, len(words)),
                         key=lambda k: max(len(" ".join(words[:k])),
                                           len(" ".join(words[k:])))))
        parts = (" ".join(words[:cut]), " ".join(words[cut:]))
    else:
        parts = (label, r"\strut")
    return r"\shortstack[l]{" + latex_escape(parts[0]) + r"\\" + (latex_escape(parts[1]) if parts[1] != r"\strut" else r"\strut") + "}"

def latex_twi_cell(stat: dict, *, percent: bool, show_ci: bool, bold: bool) -> str:
    if not stat["n_scored"]:
        return "--"
    fmt = "{:.1f}" if percent else "{:.3f}"
    center = fmt.format(stat["mean"])
    if bold:
        center = r"\textbf{" + center + "}"
    if show_ci:
        low_high = fmt.format(stat["ci_lower"]) + "--" + fmt.format(stat["ci_upper"])
    else:
        low_high = r"\phantom{0.000--0.000}"
    return r"\twival{" + center + "}{" + low_high + "}"

def output_latex(path: Path, selected: list, metadata: dict, stats: dict, *, compact: bool, paired: bool, expected: int):
    """Write a single-grid stain-stratified manuscript table.

    Requires booktabs, array and xcolor in the manuscript preamble. All method
    labels occupy two lines. The CI is on the second line within the metric cell.
    """
    nhe = sum(stain_stratum(x["Staining"]) == "H&E" for x in metadata.values())
    nnon = sum(stain_stratum(x["Staining"]) == "Non-H&E" for x in metadata.values())
    caption = ("Overall and stain-stratified tissue-background segmentation "
               f"performance of the {len(selected)} selected "
               f"algorithms on the evaluated TwI dataset ({expected} expected whole-slide images; {len(metadata)} in reporting cohort) "
               f"({nhe} H\\&E, {nnon} non-H\\&E, {len(metadata)-nhe-nnon} unknown stain).")
    columns = [("dice", "Overall"),
               ("dice", "H&E"), ("severe_failure_pct", "H&E"),
               ("under_segmentation_rate", "H&E"), ("over_segmentation_rate", "H&E"),
               ("dice", "Non-H&E"), ("severe_failure_pct", "Non-H&E"),
               ("under_segmentation_rate", "Non-H&E"),
               ("over_segmentation_rate", "Non-H&E")]
    winners = []
    for metric, group in columns:
        present = [row["mean"] for row in stats[metric][group] if row["n_scored"]]
        if metric == "dice":
            optimum = max(present) if present else float("nan")
        else:
            optimum = min(present) if present else float("nan")
        digits = 1 if metric == "severe_failure_pct" else 3
        # Highlight ties at the displayed precision.
        winners.append(round(optimum, digits))
    cap = ["% Stain-stratified manuscript table.",
           "% Requires \\usepackage{booktabs,array,xcolor,longtable} in the SPIE preamble.",
           "% Configurations are ranked by mean Dice.",
           r"\begin{table}[!htbp]", r"\centering", r"\caption{" + caption + "}",
           r"\label{tab:twi_top10}", r"\begingroup",
           r"\fontsize{8.5}{10.0}\selectfont", r"\setlength{\tabcolsep}{1.0pt}",
           r"\renewcommand{\arraystretch}{1.10}",
           r"\newcommand{\twival}[2]{\shortstack[c]{#1\\[-1pt]{\fontsize{7.05}{8.1}\selectfont\color{black!75}#2}}}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{1.03in}c@{\hspace{3.3pt}}c c c c@{\hspace{3.3pt}}c c c c@{}}",
           r"\toprule",
           r"\textbf{Method} & \multicolumn{1}{c}{\textbf{Overall}} & \multicolumn{4}{c}{\textbf{H\&E}} & \multicolumn{4}{c}{\textbf{Non-H\&E}} \\",
           r"\cmidrule(lr){2-2}\cmidrule(lr){3-6}\cmidrule(l){7-10}",
           r"& \textbf{Dice} & \textbf{Dice} & \shortstack[c]{\textbf{Dice $<0.5$}\\\textbf{(\%)}} & \textbf{FN/GT} & \textbf{FP/GT} & \textbf{Dice} & \shortstack[c]{\textbf{Dice $<0.5$}\\\textbf{(\%)}} & \textbf{FN/GT} & \textbf{FP/GT} \\",
           r"\midrule"]
    for i, method in enumerate(selected):
        cells = [latex_two_line_name(method["label"], method["algorithm_id"])]
        for k, (metric, group) in enumerate(columns):
            stat = stats[metric][group][i]
            digits = 1 if metric == "severe_failure_pct" else 3
            bold = stat["n_scored"] > 0 and round(stat["mean"], digits) == winners[k]
            cells.append(latex_twi_cell(stat, percent=metric == "severe_failure_pct",
                                       show_ci=(not compact or metric == "dice"), bold=bold))
        cap.append(" & ".join(cells) + (r" \\[3.7pt]" if i != len(selected)-1 else r" \\"))
    cap += [r"\bottomrule", r"\end{tabular*}", r"\par\vspace{5pt}"]
    notes = ("Point estimates are shown above their 95\\% confidence intervals. "
             + ("Matched-slide analysis. " if paired else "Available-case analysis; method-specific denominators may differ. ") +
             "Higher Dice is better; lower values indicate better performance for "
             "all other metrics. Dice $<0.50$ denotes the severe-failure percentage. "
             "FN/GT and FP/GT denote false-negative and false-positive area relative "
             "to ground-truth tissue area. "
             "Mean-metric CIs use stain-stratified bootstrap resampling "
             f"({BOOTSTRAP_REPLICATES:,} draws); severe-failure percentages use "
             + ("cluster-bootstrap CIs. " if CLUSTER_COLUMN else "Wilson CIs. ")
             + "Bold identifies the best displayed result per column, including ties; "
             "it does not establish statistical superiority. "
             "Configuration selection is exploratory and not accounted for in the CIs. "
             "Missing and failed evaluations are not imputed. ")
    confirmed = [r for r in selected if any(run == r["run_id"] for run, _ in
                                       ((run_id_from_path(key[0]), key[1]) for key in
                                        CONFIRMED_INFERENCE_FAILURES))]
    if confirmed:
        notes += ("A repeatedly unsuccessful SlideSegmenter inference is scored "
                  "as Dice=0 and as a severe failure; no FN/GT or FP/GT is "
                  "imputed because no mask was generated. ")
    incomplete = []
    for i, r in enumerate(selected):
        dice_n = stats["dice"]["Overall"][i]["n_scored"]
        geom_n = stats["under_segmentation_rate"]["Overall"][i]["n_scored"]
        if dice_n != len(metadata) or geom_n != len(metadata):
            incomplete.append(f"{latex_method_name(r['label'], r['algorithm_id'])}: Dice n={dice_n}, geometric rates n={geom_n}")
    if incomplete:
        notes += "Effective denominators: " + "; ".join(incomplete) + ". "
    if any(is_trident(r["algorithm_id"], r["label"]) for r in selected):
        notes += "Superscript (T) denotes a TRIDENT implementation. "
    if compact:
        notes = notes.replace("Point estimates are shown above their 95\\% confidence intervals.",
                              "Dice point estimates are shown above their 95\\% confidence intervals; other metrics are point estimates only.")
    cap += [r"\parbox{\linewidth}{\raggedright\fontsize{8}{9.7}\selectfont\textit{Notes.} " + notes + "}",
            r"\endgroup", r"\end{table}"]
    path.write_text("\n".join(cap) + "\n", encoding="utf-8")


def cohort_ids(p, protocol):
    if protocol.get('storage_format') == 'compact-content-v1':
        raw=(p/'cohort.csv').read_bytes()
        if sha(raw)!=protocol['cohort_sha256']:raise ValueError('Invalid cohort checksum')
        return pd.read_csv(p/'cohort.csv',dtype=str,keep_default_na=False)['slide_id'].tolist()
    return [Path(x).stem for x in pd.read_csv(p/'benchmark-dataset.csv')['path']]


def report_protocol(path):
    p=Path(path).resolve(); protocol=json.loads((p/'protocol.json').read_text()); key=digest(protocol)
    if p.name != f"eval-{protocol['mpp']:g}mpp-nsd{protocol['nsd_tolerance_um']:g}-{key[:12]}": raise ValueError(f'Protocol directory identity mismatch: {p}')
    if protocol.get('storage_format')!='compact-content-v1':
        for filename,field in [('benchmark-dataset.csv','dataset_sha256'),('benchmark-annotations.csv','annotation_mapping_sha256')]:
            if sha((p/filename).read_bytes())!=protocol[field]:raise ValueError(f'Invalid input manifest: {filename}')
    ids=cohort_ids(p,protocol)
    byid={}; records={}
    for f in sorted(p.glob('*.npz')):
        m,rows=compact_store.read(f)
        cid=m['case']['id']
        if f.stem!=cid or cid in byid or m['protocol_sha256']!=key or m['slide_ids']!=ids:raise ValueError(f'Archive identity mismatch: {f}')
        byid[cid]=m['case'];records[cid]=(f,rows)
    if not byid:raise ValueError('No compact evaluation archives found')
    # Never compare scores calculated against different reference contents.
    refs={}
    for cid,(_,rows) in records.items():
        for sid,(row,_,_) in rows.items():
            if row['status']!='evaluated':continue
            h=row['annotation_sha256']
            if sid in refs and refs[sid]!=h:
                raise ValueError(f'Mixed ground-truth content for {sid}; refresh all configurations against the same annotation directory before reporting')
            refs[sid]=h
    return p,protocol,key,byid,records

def metadata_for(path):
    """Find metadata by column headers, not fixed dataset or worksheet names."""
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    from segmenteer.plotting.metadata import _xlsx_rows, MAIN
    def key(s):return re.sub(r'[^a-z0-9]+','',str(s).casefold())
    aliases={'slide_id':('slideid','slide','wsiid'), 'source':('datasource','source'),
             'stain':('staining','stain'), 'organ':('organ','tissueorgan'),
             'center':('sourcesite','centre','center','institution')}
    result={}
    def consume(rows,label):
        for row in rows:
            vals={key(k):str(v or '').strip() for k,v in row.items()}
            fields={field:next((vals[a] for a in names if vals.get(a)), '') for field,names in aliases.items()}
            sid=fields['slide_id']
            if not sid:continue
            k=normalize_slide(sid)
            if k not in result:result[k]=fields;continue
            for field in ('source','stain','organ','center'):
                if result[k][field] and fields[field] and result[k][field]!=fields[field]:raise ValueError(f'Conflicting {field} metadata for {sid} in {label}')
                if fields[field]:result[k][field]=fields[field]
    if path.suffix.lower()=='.xlsx':
        with ZipFile(path) as z:
            root=ET.fromstring(z.read('xl/workbook.xml'))
            for sheet in root.findall(f'{MAIN}sheets/{MAIN}sheet'):
                name=sheet.get('name');consume(_xlsx_rows(z,name),name)
    elif path.suffix.lower()=='.csv':
        with path.open(newline='',encoding='utf-8-sig') as f:consume(csv.DictReader(f),str(path))
    else:raise ValueError('Metadata must be .xlsx or .csv')
    if not result:raise ValueError(f'No slide ID metadata found in {path}')
    return result

def run_protocol(target,a,meta_source):
    p,protocol,key,byid,records=target
    start=last=time.perf_counter()
    def stage(label):
        nonlocal last
        now=time.perf_counter();print(f'STAGE | {label} | {now-last:.2f}s | total={now-start:.2f}s',flush=True);last=now
    print(f'PROTOCOL | {p} | mode={a.mode}',flush=True)
    cases=list(byid.values())
    ids=cohort_ids(p,protocol)
    n_expected=len(ids)
    if not ids or len(set(ids))!=n_expected:raise ValueError('Empty or duplicate cohort')
    keys=[normalize_slide(x) for x in ids]
    if len(set(keys))!=n_expected: raise ValueError('Slide normalization collision')
    meta=pd.DataFrame([meta_source.get(k,{}) for k in keys],index=ids).reindex(columns=['stain','organ','source','center']).rename(columns={'stain':'Staining','organ':'Organ','source':'Data source','center':'Centre'}).fillna('')
    for group in meta:
        print(f'METADATA | {group}: {(meta[group]!="").sum()}/{n_expected}',flush=True)
    dest=a.output/p.name/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    (dest/'evaluation_sources.json').write_text(json.dumps({'compact_protocol':str(p),'protocol_sha256':key,'live_inputs_revalidated':False,'archives':{k:str(v[0]) for k,v in records.items()}},indent=2)+'\n')
    global CLASSICAL
    CLASSICAL={c['method'] for c in cases if c['family']=='classical'}
    rows=[];coverage=[];issues=[];observations={}
    compute_root = getattr(a, 'compute_measurements', None) or getattr(a, 'predictions', None)
    compute, attempts, sessions = compute_index(compute_root) if compute_root is not None else ({}, [], [])
    if compute_root is not None and not attempts:
        print(f'No compute measurements found at {compute_root}; accuracy reporting remains available.', flush=True)
    if a.mode == 'full' and attempts:
        valid_ids=set(ids)
        pd.DataFrame([{k:csv_value(v) for k,v in r.items()} for r in attempts if r['slide_id'] in valid_ids]).to_csv(dest/'compute_attempts.csv',index=False)
        pd.DataFrame([{k:csv_value(v) for k,v in r.items()} for r in sessions]).to_csv(dest/'compute_sessions.csv',index=False)
    for c in cases:
        k=c['id']; observations[k]=[]; file,archive_rows=records[k]; valid=errors=invalid=0; observed=set()
        for sid,(m,counts,metrics) in sorted(archive_rows.items()):
            if sid not in ids:
                issues.append({'configuration':k,'slide_id':sid,'error':'outside dataset'});continue
            observed.add(sid)
            try:
                if m['configuration']!=k or m['slide_id']!=sid or m['protocol_sha256']!=key or m['method']!=c['method'] or m['parameters']!=c['parameters']: raise ValueError('checkpoint identity mismatch')
                observation={'slide_id':sid,'evaluation_status':m['status'],'evaluation_error':m.get('error'),'evaluation_record_sha256':m.get('record_sha256'),'prediction_record_sha256':m.get('prediction_record_sha256'),'evaluation_checkpoint':str(file)}
                if a.mode=='full':observation.update({'inference_'+name:csv_value(v) for name,v in (m.get('inference_record') or {}).items()})
                if m['status']!='evaluated':
                    observations[k].append(observation)
                    errors+=1;issues.append({'configuration':k,'slide_id':sid,'error':m.get('error','evaluation error')});continue
                inf=m['inference_record']
                measured = compute.get((k, sid, m.get('prediction_record_sha256')))
                if measured is not None and measured.get('image_fingerprint') == inf.get('image_fingerprint'):
                    inf = {**inf, **measured}
                    if a.mode == 'full': observation.update({'inference_'+name:csv_value(v) for name,v in measured.items()})
                row={'configuration':k,'method':c['method'],'family':c['family'],'slide_id':sid,'display':display(c),'device':inf.get('device'),'timing_group':inf.get('timing_group'),'measurement_phase':inf.get('measurement_phase'),'evaluation_protocol':p.name,'evaluation_checkpoint':str(file)}
                row.update(zip(COUNT_NAMES,map(int,counts)));row.update(zip(METRIC_NAMES,map(float,metrics)))
                for name,v in inf.items():
                    if name.endswith(('_s','_bytes','_megapixel')) and finite_number(v):row[name]=v
                row.update({name:v for name,v in inf.items() if name in ('native_pixels','processed_pixels','gpu_process_memory_samples','host_memory_samples','magnification_used') and finite_number(v)})
                observation.update({name:row[name] for name in (*COUNT_NAMES,*METRIC_NAMES)})
                observations[k].append(observation)
                rows.append(row);valid+=1
            except Exception as e:
                observations[k].append({'slide_id':sid,'evaluation_status':'invalid_record','evaluation_error':str(e),'evaluation_checkpoint':str(file)})
                invalid+=1;issues.append({'configuration':k,'slide_id':sid,'error':str(e)})
        print(f'READ | {k} | valid={valid} invalid={invalid} errors={errors}',flush=True)
        coverage.append({'configuration':k,'method':c['method'],'expected':n_expected,'evaluated':valid,'evaluation_errors':errors,'invalid_records':invalid,'no_checkpoint':n_expected-len(observed),'coverage':valid/n_expected})
    cov=pd.DataFrame(coverage);cov.to_csv(dest/'coverage.csv',index=False)
    pd.DataFrame(issues,columns=['configuration','slide_id','error']).to_csv(dest/'evaluation_issues.csv',index=False)
    meta.to_csv(dest/'metadata_matched_to_manifest.csv',index_label='slide_id')
    stage('read and validate evaluation checkpoints')
    if a.mode=='full':
        export_per_configuration(dest,cases,ids,meta,observations)
        stage('per-method and configuration CSVs')
        if a.predictions is not None: export_inference(a.predictions,dest,ids)
        stage('inference exports')
    if not rows: print('No valid evaluations; coverage and raw records exported',flush=True);return
    df=pd.DataFrame(rows).join(meta,on='slide_id');df.to_csv(dest/'metrics.csv',index=False)
    metric_cols=list(METRIC_NAMES)+list(COUNT_NAMES); timing_cols=[x for x in df if x.endswith(('_s','_bytes','_megapixel')) and x not in metric_cols]
    if a.mode=='full':
        summary(df,metric_cols,['configuration']).to_csv(dest/'statistics_available.csv',index=False)
        if timing_cols: summary(df,timing_cols,['configuration','timing_group']).to_csv(dest/'timing_memory_statistics.csv',index=False)
        for group in meta:
            summary(df,metric_cols,['configuration',group]).to_csv(dest/('statistics_by_'+group.lower().replace(' ','_')+'.csv'),index=False)
        stage('descriptive and subgroup statistics')
    frames={k:g.set_index('slide_id') for k,g in df.groupby('configuration')}
    eligible=[k for k in frames if len(frames[k])/n_expected>=a.min_coverage]; common=set.intersection(*(set(frames[k].index) for k in eligible)) if eligible else set()
    paired_ranking=bool(common)
    if not paired_ranking or len(common)/n_expected<a.min_coverage:
        print('REPORT INCOMPLETE | insufficient matched coverage; raw CSVs saved; publication figures and tables skipped',flush=True)
        pd.DataFrame(columns=['configuration','rank_mean_dice','ranking_n','selected','figure_label','full_label']).to_csv(dest/'ranking.csv',index=False)
        print('REPORT |',dest,flush=True)
        return
    ranking_pool=eligible
    ranking={k:float(frames[k].loc[sorted(common),'dice'].mean() if paired_ranking else frames[k].dice.mean()) for k in ranking_pool}
    ordered=sorted(ranking,key=lambda k:(-ranking[k],k)); all_method_ids=[];seen=set()
    for k in ordered:
        if byid[k]['method'] in seen:continue
        seen.add(byid[k]['method']);all_method_ids.append(k)
    chosen_ids=all_method_ids[:10]
    pd.DataFrame([{'configuration':k,'rank_mean_dice':ranking[k],'ranking_n':len(common) if paired_ranking else len(frames[k]),'selected':k in chosen_ids,'selected_for_accuracy_table':k in all_method_ids,'figure_label':figure_name(byid[k]),'full_label':display(byid[k])} for k in ordered]).to_csv(dest/'ranking.csv',index=False)
    if paired_ranking:
        if a.mode=='full':
            matched=df[df.configuration.isin(eligible)&df.slide_id.isin(common)];summary(matched,metric_cols,['configuration']).to_csv(dest/'statistics_matched.csv',index=False)
        pd.DataFrame({'slide_id':sorted(common)}).to_csv(dest/'matched_slides.csv',index=False)
    stage('ranking and cohort selection')
    for metric in ('dice','nsd'):
        chosen=[]
        for k in chosen_ids:
            f=frames[k].loc[sorted(common)] if paired_ranking else frames[k]
            chosen.append({'run':k,'family':byid[k]['method'],'display':{'method':figure_name(byid[k])},'scores':f[metric].dropna().to_dict()})
        sub=None
        for group in meta:
            plot_heatmap(meta.loc[sorted(common)] if paired_ranking else meta,chosen,group,dest,metric,sub)
        # Use paired valid timing and accuracy observations for Pareto analysis.
        if 'total_processing_time_s' not in df: continue
        timing_base=common if paired_ranking else set.intersection(*(set(frames[k].index) for k in chosen_ids))
        if not timing_base: print(f'No common slides for {metric}; skipping Pareto',flush=True);continue
        timing={}
        for k in chosen_ids:
            f=frames[k].loc[sorted(timing_base)].copy();v=pd.to_numeric(f.total_processing_time_s,errors='coerce');timing[k]=f.loc[np.isfinite(v)&v.gt(0)&f[metric].notna()]
        pair=set.intersection(*(set(f.index) for f in timing.values()))
        if not pair: print(f'No common valid timings for {metric}; skipping Pareto',flush=True);continue
        for k in timing:timing[k]=timing[k].loc[sorted(pair)]
        public=[{'method':figure_name(byid[k]),'configuration':k,'paired_dice':float(timing[k][metric].mean()),'seconds':float(timing[k].total_processing_time_s.mean()),'paired_n':len(pair)} for k in chosen_ids]
        plot_pareto(chosen,timing,public,dest,metric,None)
        pd.DataFrame(public).rename(columns={'paired_dice':f'mean_{metric}'}).to_csv(dest/f'pareto_{metric}_data.csv',index=False)
    stage('PDF figures')
    if a.mode!='figures':
        export_tables(dest,df,meta,frames,chosen_ids,common,paired_ranking,byid,selected_only=a.mode=='manuscript',all_method_ids=all_method_ids)
        stage('bootstrap and LaTeX tables')
    (dest/'README.txt').write_text(f'Evaluation report. {n_expected} expected slides. Protocol: {p}\nManifest configurations: {len(cases)}; evaluated pairs: {len(rows)}. Eligibility threshold: {a.min_coverage:.1%}; common ranking cohort: {len(common)}.\nHeatmaps use common cohort when possible, otherwise available cases; per-cell counts and row means are exported in *_cells.csv. Missing values are grey and not scored zero. Figure artwork omits cohort captions; use this README and matched_slides.csv for interpretation. Distinct methods ranked by Dice; the overview table includes all eligible methods, and figures use the top ten with the same configurations shown for NSD. Pareto is within this subset, not global. Magenta=non-dominated; cyan=dominated; squares=CUDA; circles=CPU; diamonds=other/unknown. Runtime whiskers=P10–P90, thick intervals=P25–P75, white marker=median. CPU/CUDA are mixed; inspect timing groups/hardware before final interpretation. Runtime uses total_processing_time_s. Missing checkpoints are not scored zero and may include failed inference, missing/unfinished evaluation, or undiscovered/missing predictions. LaTeX tables and bootstrap_statistics CSVs use slide-level H&E/non-H&E/unknown stratification (10,000 replicates), Wilson severe-failure intervals, no historical failure imputation. The overall accuracy tables include all eligible methods and a separate top-ten subset, with one selected configuration per method; stain-stratified and computational performance tables summarize the top ten methods. All evaluation records include {n_expected} expected slides per discovered configuration; optional separate inference exports include predictions outside that manifest. Native timing index exports latest attempts when available; missing predictions are not automatically failures. No website export.\n',encoding='utf-8')
    # Record omissions explicitly; do not imply that quick runs contain full exports.
    with (dest/'README.txt').open('a',encoding='utf-8') as out:
        out.write(f'Report mode: {a.mode}.\nRead-only compact report: {p}. Each configuration is loaded once. Migrated records retain their original record checksum and source path. Live prediction and annotation files are not revalidated; this is a report of stored measurements. Concurrent jobs may add records after this scan.\n')
        if a.mode!='full':out.write('Quick report: bulk per-method/per-configuration, independent inference exports and descriptive/subgroup statistics are omitted. metrics.csv, coverage, ranking and figure data are retained.\n')
        if a.mode=='figures':out.write('Bootstrap CSVs and LaTeX tables are omitted.\n')
        if a.mode=='manuscript':out.write('Bootstrap CSVs include only selected manuscript configurations; all four LaTeX tables are generated using 10,000 replicates.\n')
    print(f'REPORT | {dest} | valid={len(rows)} | eligible={len(eligible)} | common={len(common)}',flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description='Report from consolidated evaluation archives (PDF figures, LaTeX tables, CSVs)');p.add_argument('metadata',type=Path,nargs='?');p.add_argument('--evaluation',type=Path,required=True,help='Exact compact protocol directory or root containing exactly one protocol');p.add_argument('--output',type=Path,required=True);p.add_argument('--min-coverage',type=float,default=.95);p.add_argument('--predictions',type=Path,help='Optional independent inference export in full mode only');p.add_argument('--compute-measurements',type=Path,help='Experiment root or compute_measurements directory');p.add_argument('--mode',choices=('full','manuscript','figures'),default='manuscript');a=p.parse_args(argv)
    if not 0<=a.min_coverage<=1:p.error('min-coverage must be 0..1')
    source=a.evaluation.resolve(); dest=a.output.resolve()
    if source==dest or source in dest.parents or dest in source.parents:p.error('Separate report output required')
    if not (source/'protocol.json').is_file():
        candidates=[x for x in sorted(source.glob('eval-*')) if (x/'protocol.json').is_file()]
        if len(candidates)!=1:p.error(f'Expected one compact protocol, found {candidates}; select exact directory')
        source=candidates[0]
    started=time.perf_counter(); target=report_protocol(source)
    print(f'STAGE | load and validate compact archives | {time.perf_counter()-started:.2f}s',flush=True)
    m=metadata_for(a.metadata) if a.metadata else {};plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
    run_protocol(target,a,m)

if __name__=='__main__':main()
