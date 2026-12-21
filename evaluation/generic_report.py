"""Generate statistical reports from evaluation and compute archives."""
import argparse
import os
from pathlib import Path

def main(argv=None):
    p=argparse.ArgumentParser(prog='segmenteer report',description=__doc__)
    p.add_argument('evaluation',type=Path)
    p.add_argument('metadata',type=Path,nargs='?',help='Optional slide metadata workbook or CSV')
    p.add_argument('--output-dir','--output',dest='output',type=Path)
    p.add_argument('--mode',choices=('figures','manuscript','full'),default='manuscript')
    p.add_argument('--min-coverage',type=float,default=.95)
    p.add_argument('--compute-measurements',type=Path,help='Experiment root or compute_measurements directory; optional')
    p.add_argument('--predictions',type=Path,help='Optional independent inference export in full mode')
    a=p.parse_args(argv);root=a.evaluation.resolve()
    base=root.parent if (root/'protocol.json').is_file() else root
    out=a.output or base.with_name(base.name+'-reports')
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable]='1'
    from compact_report import main as report
    args=[str(a.metadata)] if a.metadata else []
    args+=['--evaluation',str(root),'--output',str(out),'--mode',a.mode,'--min-coverage',str(a.min_coverage)]
    if a.compute_measurements is None and base.name.endswith('-evaluation'):
        candidate=base.with_name(base.name[:-len('-evaluation')])/'compute_measurements'
        if candidate.is_dir(): a.compute_measurements=candidate
    if a.compute_measurements:args+=['--compute-measurements',str(a.compute_measurements)]
    if a.predictions:args+=['--predictions',str(a.predictions)]
    return report(args)

if __name__=='__main__':main()
