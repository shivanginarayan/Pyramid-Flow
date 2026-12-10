"""Paired exploratory source-clip bootstrap for guided minus flow-only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def metrics(y,p):
    fault=y=='broken'
    return np.array([(p==y).mean(),(p[fault]=='broken').mean() if fault.any() else np.nan])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('flowse','single_scale_pf'),required=True)
    ap.add_argument('--draws',type=int,default=2000);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    out=HERE/('results_pf' if args.model=='single_scale_pf' else 'results')
    data=pd.read_csv(out/'decisions.csv');rng=np.random.RandomState(args.seed);rows=[]
    for detector in sorted(data.detector.unique()):
        a=data[(data.detector==detector)&(data.method=='flow_only')].set_index('pair_id').sort_index()
        b=data[(data.detector==detector)&(data.method=='fault_guided')].set_index('pair_id').sort_index()
        if not a.index.equals(b.index) or not (a.state==b.state).all():raise ValueError('Mismatched pairs')
        source=a.source_id.to_numpy(); state=a.state.to_numpy()
        label=np.where(state=='broken','broken','normal') if detector=='clean_normal_1nn' else state
        pa=a.prediction.to_numpy();pb=b.prediction.to_numpy()
        by_state={s:np.unique(source[state==s]) for s in ('good','broken','heavyload')}
        indices={g:np.flatnonzero(source==g) for g in np.unique(source)}
        if any(len(v)==0 for v in by_state.values()):raise ValueError('Missing state')
        actual=metrics(label,pb)-metrics(label,pa); draws=[]
        for _ in range(args.draws):
            groups=np.concatenate([rng.choice(v,len(v),replace=True) for v in by_state.values()])
            idx=np.concatenate([indices[g] for g in groups])
            draws.append(metrics(label[idx],pb[idx])-metrics(label[idx],pa[idx]))
        draws=np.array(draws)
        for j,name in enumerate(('accuracy','broken_recall')):
            low,high=np.percentile(draws[:,j],[2.5,97.5])
            rows.append(dict(detector=detector,metric=name,difference=float(actual[j]),ci_low=float(low),ci_high=float(high),
                             bootstrap_draws=args.draws,n_sources=len(indices),seed=args.seed))
    pd.DataFrame(rows).to_csv(out/'paired_source_bootstrap.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
