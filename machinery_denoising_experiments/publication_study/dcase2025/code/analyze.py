"""Fixed normal-only diagnostics and source/target AUROC analysis."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parents[1]
METHODS=['noisy','three_stage_pf','single_scale_pf','flowse']

def feat(x):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(128,259) or not np.isfinite(x).all(): raise ValueError('Invalid Mel')
    return np.concatenate([x.mean(1),x.std(1)])

def percentile(ref,score):
    return np.searchsorted(np.sort(ref),score,side='right') / len(ref)

def scores(ref,test):
    mean=ref.mean(0); std=ref.std(0)
    if np.all(std<1e-6): raise ValueError('Degenerate reference features')
    std=np.maximum(std,1e-6)
    r=(ref-mean)/std;t=(test-mean)/std
    rn=np.linalg.norm(r,axis=1);tn=np.linalg.norm(t,axis=1)
    if np.any(rn<1e-12) or np.any(tn<1e-12): raise ValueError('Zero feature norm')
    rr=r/rn[:,None];tt=t/tn[:,None]
    similarities=rr@rr.T;np.fill_diagonal(similarities,-np.inf)
    knn_ref=1-np.max(similarities,axis=1);knn_test=1-np.max(tt@rr.T,axis=1)
    var=np.maximum(r.var(0),.01)
    gauss_ref=np.mean((r*r)/var+np.log(var),axis=1)
    gauss_test=np.mean((t*t)/var+np.log(var),axis=1)
    return {'cosine_1nn':(knn_ref,knn_test),'diagonal_gaussian':(gauss_ref,gauss_test)}

def main():
    m=pd.read_csv(HERE/'data/manifest.csv')
    if len(m)!=1200 or m.pair_id.duplicated().any(): raise ValueError('Unexpected manifest')
    data={name:{} for name in METHODS}
    for row in m.itertuples(index=False):
        data['noisy'][row.pair_id]=feat(torch.load(row.tensor_path,map_location='cpu')['noisy'])
        for method in METHODS[1:]:
            path=HERE/'results/full'/method/'predictions'/f'{row.pair_id:04d}.npy'
            data[method][row.pair_id]=feat(np.load(path))
    records=[]
    for machine,g in m.groupby('machine'):
        ref=g[g.role=='reference'];test=g[g.role=='test']
        if len(ref)!=100 or len(test)!=200: raise ValueError(f'Bad counts {machine}')
        by_method={}
        for method in METHODS:
            r=np.stack([data[method][i] for i in ref.pair_id]);t=np.stack([data[method][i] for i in test.pair_id])
            by_method[method]=scores(r,t)
        for detector in ('cosine_1nn','diagonal_gaussian'):
            for method in METHODS:
                ref_score,test_score=by_method[method][detector]
                calibrated=percentile(ref_score,test_score)
                for row,score in zip(test.itertuples(index=False),test_score):
                    records.append(dict(machine=machine,pair_id=row.pair_id,domain=row.domain,label=int(row.condition=='anomaly'),detector=detector,method=method,score=float(score)))
                if method!='noisy':
                    nr,nt=by_method['noisy'][detector]
                    fused=(percentile(nr,nt)+calibrated)/2
                    for row,score in zip(test.itertuples(index=False),fused):
                        records.append(dict(machine=machine,pair_id=row.pair_id,domain=row.domain,label=int(row.condition=='anomaly'),detector=detector,method='average_noisy_'+method,score=float(score)))
    d=pd.DataFrame(records)
    out=HERE/'results/analysis';out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'test_scores.csv',index=False)
    summary=[]
    for (machine,detector,method),g in d.groupby(['machine','detector','method']):
        row=dict(machine=machine,detector=detector,method=method,n=len(g),pauc=roc_auc_score(g.label,g.score,max_fpr=.1))
        for domain in ('source','target'):
            h=g[g.domain==domain]
            if len(h)!=100 or h.label.sum()!=50:raise ValueError(f'Unexpected labels {machine} {domain}')
            row[domain+'_auc']=roc_auc_score(h.label,h.score)
        summary.append(row)
    s=pd.DataFrame(summary);s.to_csv(out/'per_machine.csv',index=False)
    s.groupby(['detector','method'],as_index=False)[['source_auc','target_auc','pauc']].mean().to_csv(out/'macro_summary.csv',index=False)
    print(s.groupby(['detector','method'])[['source_auc','target_auc','pauc']].mean().to_string(),flush=True)
if __name__=='__main__':main()
