"""Exploratory cross-dataset proxy, with no Ottawa training or calibration."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score
from evaluate import read,outputs,predict,knn_score,mod,CHECKPOINTS

HERE=Path(__file__).resolve().parent;BASE=HERE.parent
EXT=BASE/'selective_denoising/ottawa_frozen_test'


def main():
    torch.set_num_threads(4)
    frame=pd.read_csv(EXT/'manifest.csv')
    if len(frame)!=192 or frame.pair_id.duplicated().any():raise ValueError('Bad manifest')
    items=[torch.load(p,map_location='cpu') for p in frame.tensor_path]
    noisy=torch.stack([p['noisy'] for p in items]).numpy();clean=torch.stack([p['clean'] for p in items]).numpy()
    y=frame.fault.to_numpy();ids=frame.pair_id.to_numpy();methods=[];details=[]
    train,_,tc=read('train');val,vnoisy,vclean=read('validation')
    seen=set();idx=[]
    for i,item in enumerate(train):
        group=item['pair_id']//3
        if item['state']!='broken' and group not in seen:seen.add(group);idx.append(i)
    ref=tc[idx];vnorm=np.array([v['state']!='broken' for v in val])
    networks={}
    for name,path in CHECKPOINTS.items():
        ck=torch.load(path,map_location='cpu');net=mod.StateCNN().eval();net.load_state_dict(ck['model'],strict=True);networks[name]=net
    for model in ('flowse','single_scale_pf'):
        voutputs=outputs(val,'validation',model=model)
        voutputs.update(noisy=vnoisy,clean=vclean)
        for method in ('noisy','starting_'+model,'flow_only','fault_guided'):
            if method=='noisy':x=noisy
            else:
                directory=(EXT/'predictions'/model if method.startswith('starting_') else
                           HERE/('runs_pf' if model=='single_scale_pf' else 'runs')/method/'outputs/ottawa')
                x=np.stack([np.load(directory/f'{i:04d}.npy') for i in ids])
            if x.shape!=noisy.shape or not np.isfinite(x).all():raise ValueError('Invalid output')
            score=knn_score(ref,x);vs=knn_score(ref,voutputs[method]);threshold=float(np.percentile(vs[vnorm],95))
            row=dict(model=model,method=method,n=len(y),source_recordings=frame.source_id.nunique(),
                     mean_mse=float(((x-clean)**2).mean()),knn_mixture_auroc=float(roc_auc_score(y,score)),
                     knn_fault_recall=float((score[y==1]>threshold).mean()),
                     knn_false_alarms=int((score[y==0]>threshold).sum()),knn_normals=int((y==0).sum()),
                     knn_threshold_idmt_validation=threshold)
            for name,net in networks.items():
                pred=(predict(net,x)==1).astype(int)
                row[name+'_accuracy']=float(accuracy_score(y,pred))
                row[name+'_balanced_accuracy']=float(balanced_accuracy_score(y,pred))
                row[name+'_fault_recall']=float(pred[y==1].mean());row[name+'_false_alarms']=int(pred[y==0].sum())
                t=frame[['pair_id','source_id','condition','fault','load','speed_code','snr_db']].copy()
                t['model']=model;t['method']=method;t['detector']=name;t['predicted_fault']=pred
                t['mse']=((x-clean)**2).mean((1,2));t['knn_score']=score
                details.append(t)
            methods.append(row);print('Evaluated Ottawa',model,method,flush=True)
    out=HERE/'results_ottawa';out.mkdir(exist_ok=True)
    pd.DataFrame(methods).to_csv(out/'summary.csv',index=False)
    pd.concat(details,ignore_index=True).to_csv(out/'decisions.csv',index=False)
    print(pd.DataFrame(methods)[['model','method','mean_mse','guide_clean_balanced_accuracy',
          'guide_clean_fault_recall','guide_clean_false_alarms','unseen_noisy_cnn_balanced_accuracy','knn_mixture_auroc']].to_string(index=False))
if __name__=='__main__':main()
