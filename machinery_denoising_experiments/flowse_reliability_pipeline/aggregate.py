"""Collect fixed-budget comparisons and simulate random review baselines."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--draws',type=int,default=2000);args=ap.parse_args()
    rng=np.random.RandomState(1729);results=[];random_rows=[]
    for steps,seed in ((24,7),(24,42),(24,123),(8,42)):
        root=HERE/'results'/f'flowse_{steps}_seed_{seed}'
        summary=pd.read_csv(root/'summary.csv');summary.insert(0,'steps',steps);summary.insert(1,'split_seed',seed)
        results.append(summary)
        decisions=pd.read_csv(root/'decisions.csv')
        for detector in sorted(decisions.detector.unique()):
            d=decisions[(decisions.detector==detector)&(decisions.method=='flowse_only')]
            faulty=d.state.eq('broken').to_numpy();pred=d.denoised_alarm.to_numpy(dtype=bool)
            for budget in (.1,.2,.3,.5):
                n=len(d);k=round(n*budget);samples=[]
                for _ in range(args.draws):
                    review=np.zeros(n,dtype=bool);review[rng.choice(n,k,replace=False)]=True
                    samples.append([np.sum(review&faulty),np.sum((~review)&faulty&~pred),
                                    np.sum((~review)&(~faulty)&pred)])
                a=np.asarray(samples);row=dict(steps=steps,split_seed=seed,detector=detector,budget=budget,
                                               review_count=k,draws=args.draws,random_seed=1729)
                for i,name in enumerate(('review_faults','missed_faults','false_alarms')):
                    row[name+'_mean']=float(a[:,i].mean())
                    row[name+'_p05']=float(np.quantile(a[:,i],.05));row[name+'_p95']=float(np.quantile(a[:,i],.95))
                random_rows.append(row)
    out=HERE/'results';pd.concat(results,ignore_index=True).to_csv(out/'all_settings.csv',index=False)
    pd.DataFrame(random_rows).to_csv(out/'offline_random_review_distribution.csv',index=False)
    print('Saved all settings and',args.draws,'random-review allocations per setting')
if __name__=='__main__':main()
