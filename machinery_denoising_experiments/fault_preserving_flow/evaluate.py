"""Paired reconstruction, frozen CNNs and independent 1-NN anomaly scoring."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'single_scale_flow_comparison'))
from experiment_common import MelPairs
spec=importlib.util.spec_from_file_location('fault_eval_classifier',BASE/'2d_cnn_classifier/model.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
CLASSES=('good','broken','heavyload')
CHECKPOINTS={'guide_clean':BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt',
             'unseen_noisy_cnn':BASE/'2d_cnn_classifier/runs/noisy_seed42_job_49995/best.pt'}


def read(split,smoke=False):
    data=MelPairs(split)
    if smoke:data=torch.utils.data.Subset(data,range(min(3,len(data))))
    items=list(data)
    return items,torch.stack([i['noisy'] for i in items]).numpy(),torch.stack([i['clean'] for i in items]).numpy()


def outputs(items,split,smoke=False,model='flowse',seed=42):
    suffix='_pf' if model=='single_scale_pf' else ''
    run_name=('smoke' if smoke else 'runs')+suffix
    if not smoke and seed!=42:run_name+=f'_seed_{seed}'
    root=HERE/run_name; arr={}
    for method in ('flow_only','fault_guided'):
        dest=root/method/'outputs'/split
        arr[method]=np.stack([np.load(dest/f"{item['pair_id']:04d}.npy") for item in items])
    # Existing 8-step export uses identical per-mixture initial random seed.
    dest=BASE/'adaptive_flow_compute/results'/model/split/'steps_8'
    arr['starting_'+model]=np.stack([np.load(dest/f"{item['pair_id']:04d}.npy") for item in items])
    return arr


def predict(net,x):
    result=[]
    with torch.inference_mode():
        for batch in np.array_split(x,max(1,(len(x)+15)//16)):
            result.append(net(torch.from_numpy(batch).float()[:,None]).argmax(1).numpy())
    return np.concatenate(result)


def knn_score(ref,x):
    # Cosine 1-NN in normalized log-Mel pixels: deliberately simple and distinct
    # from the gradient-guiding CNN, not the authors' ASDKit raw_spec method.
    x=x.reshape(len(x),-1).astype(np.float32)
    ref=ref.reshape(len(ref),-1).astype(np.float32)
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    ref=ref/np.maximum(np.linalg.norm(ref,axis=1,keepdims=True),1e-12)
    return 1-(x@ref.T).max(axis=1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--model',choices=('flowse','single_scale_pf'),default='flowse')
    ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    torch.set_num_threads(4)
    train,_,train_clean=read('train')
    val,vnoisy,vclean=read('validation',args.smoke);test,tnoisy,tclean=read('test',args.smoke)
    for a,b in ((train,val),(train,test),(val,test)):
        if {i['pair_id']//3 for i in a}&{i['pair_id']//3 for i in b}:raise ValueError('Source overlap')
    seen=set();indices=[]
    for i,item in enumerate(train):
        group=item['pair_id']//3
        if item['state']!='broken' and group not in seen:seen.add(group);indices.append(i)
    ref=train_clean[indices]
    vout=outputs(val,'validation',args.smoke,args.model,args.seed);tout=outputs(test,'test',args.smoke,args.model,args.seed)
    vout.update(noisy=vnoisy,clean=vclean);tout.update(noisy=tnoisy,clean=tclean)
    y=np.array([CLASSES.index(i['state']) for i in test]); vy=np.array([CLASSES.index(i['state']) for i in val])
    binary=(y==1).astype(int);vnormal=vy!=1
    rows=[];details=[]
    for method,x in tout.items():
        mse=((x-tclean)**2).mean(axis=(1,2))
        summary=dict(method=method,n=len(x),mean_normalized_logmel_mse=float(mse.mean()),
                     improved_count=int((mse<((tnoisy-tclean)**2).mean((1,2))).sum()))
        for name,path in CHECKPOINTS.items():
            ck=torch.load(path,map_location='cpu');net=mod.StateCNN().eval();net.load_state_dict(ck['model'],strict=True)
            pred=predict(net,x)
            summary[name+'_accuracy']=float(accuracy_score(y,pred))
            summary[name+'_macro_f1']=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0))
            summary[name+'_broken_recall']=float((pred[y==1]==1).mean()) if (y==1).any() else None
            summary[name+'_confusion']=json.dumps(confusion_matrix(y,pred,labels=[0,1,2]).tolist())
            for j,item in enumerate(test):details.append(dict(method=method,detector=name,pair_id=item['pair_id'],
                source_id=item['pair_id']//3,state=item['state'],snr_db=item['snr_db'],prediction=CLASSES[pred[j]],mse=mse[j]))
        va=knn_score(ref,vout[method]);ts=knn_score(ref,x)
        if not vnormal.any(): raise ValueError('No normal validation samples for score calibration')
        threshold=float(np.percentile(va[vnormal],95))
        result=ts>threshold
        source_scores=pd.DataFrame({'source':[item['pair_id']//3 for item in test],
                                    'label':binary,'score':ts}).groupby('source').agg(
                                        label=('label','first'),score=('score','mean'))
        summary.update(knn_reference_sources=len(ref),knn_threshold=threshold,
            knn_mixture_auroc=float(roc_auc_score(binary,ts)) if len(set(binary))==2 else None,
            knn_source_auroc=float(roc_auc_score(source_scores.label,source_scores.score))
                if source_scores.label.nunique()==2 else None,
            knn_accuracy=float(accuracy_score(binary,result)),
            knn_fault_recall=float(result[binary==1].mean()) if (binary==1).any() else None,
            knn_false_alarms=int(result[binary==0].sum()),knn_normals=int((binary==0).sum()))
        for j,item in enumerate(test):details.append(dict(method=method,detector='clean_normal_1nn',pair_id=item['pair_id'],
            source_id=item['pair_id']//3,state=item['state'],snr_db=item['snr_db'],prediction='broken' if result[j] else 'normal',mse=mse[j],score=ts[j]))
        rows.append(summary); print('Evaluated',method,flush=True)
    dest_name=('smoke' if args.smoke else 'results')+('_pf' if args.model=='single_scale_pf' else '')
    if not args.smoke and args.seed!=42:dest_name+=f'_seed_{args.seed}'
    dest=HERE/dest_name;dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(details).to_csv(dest/'decisions.csv',index=False)
    print(pd.DataFrame(rows)[['method','mean_normalized_logmel_mse','guide_clean_accuracy','unseen_noisy_cnn_accuracy','knn_mixture_auroc']].to_string(index=False),flush=True)

if __name__=='__main__':main()
