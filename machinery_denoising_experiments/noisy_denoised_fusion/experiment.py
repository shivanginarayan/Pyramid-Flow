"""Exploratory source-separated fusion of frozen noisy and denoised views.

The fusion head is fit only on some validation source clips. The validation
split previously selected the frozen upstream checkpoints; all test sets were
already examined in earlier studies and are exploratory, not confirmatory.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'single_scale_flow_comparison'))
from experiment_common import MelPairs
spec=importlib.util.spec_from_file_location('fusion_state_cnn',BASE/'2d_cnn_classifier/model.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
CLASSES=('good','broken','heavyload')
GUIDE=BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt'
NOISY_CK=BASE/'2d_cnn_classifier/runs/noisy_seed42_job_49995/best.pt'
SEEDS=(7,42,123)


def classifier(path):
    ck=torch.load(path,map_location='cpu')
    if tuple(ck['config']['classes'])!=CLASSES:raise ValueError('Unexpected CNN class order')
    net=mod.StateCNN().eval();net.load_state_dict(ck['model'],strict=True)
    return net


def probabilities(net, data):
    out=[]
    with torch.inference_mode():
        for batch in data.split(16):out.append(torch.softmax(net(batch[:,None].float()),dim=1).numpy())
    return np.concatenate(out)


def data_idmt(split,model):
    items=list(MelPairs(split));ids=np.array([r['pair_id'] for r in items],dtype=int)
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate IDs')
    noisy=torch.stack([r['noisy'] for r in items])
    path=BASE/'adaptive_flow_compute/results'/model/split/'steps_8'
    den=np.stack([np.load(path/f'{int(i):04d}.npy') for i in ids])
    if den.shape!=tuple(noisy.shape) or not np.isfinite(den).all():raise ValueError('Invalid denoised inputs')
    return dict(ids=ids,source=ids//3,labels=np.array([CLASSES.index(r['state']) for r in items]),
                snr=np.array([r['snr_db'] for r in items]),noisy=noisy,den=torch.from_numpy(den).float())


def data_ottawa(model):
    root=BASE/'selective_denoising/ottawa_frozen_test';m=pd.read_csv(root/'manifest.csv')
    if len(m)!=192 or m.pair_id.duplicated().any():raise ValueError('Unexpected Ottawa manifest')
    noisy=torch.stack([torch.load(p,map_location='cpu')['noisy'] for p in m.tensor_path])
    den=np.stack([np.load(root/'predictions'/model/f'{int(i):04d}.npy') for i in m.pair_id])
    if den.shape!=tuple(noisy.shape) or not np.isfinite(den).all():raise ValueError('Invalid Ottawa inputs')
    return dict(ids=m.pair_id.to_numpy(),source=m.source_id.to_numpy(),labels=m.fault.to_numpy(),
                condition=m.condition.to_numpy(),snr=m.snr_db.to_numpy(),noisy=noisy,den=torch.from_numpy(den).float())


def features(noisy,den,prob_noisy,prob_den):
    # Difference is a mixture of residual machine signal, noise, and artifacts;
    # it is never interpreted as a ground-truth fault or noise estimate.
    d=(noisy-den).numpy().reshape(len(noisy),-1)
    change=np.column_stack((d.mean(1),d.std(1),np.abs(d).mean(1),np.percentile(np.abs(d),90,axis=1)))
    head=np.column_stack((prob_noisy,prob_den))
    result=np.column_stack((head,change))
    if not np.isfinite(result).all():raise ValueError('Nonfinite features')
    return head,result


def measures(y,pred):
    cm=confusion_matrix(y,pred,labels=[0,1,2]);n=cm.sum()
    return dict(n=int(n),accuracy=float(accuracy_score(y,pred)),
       macro_f1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
       broken_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else None,
       broken_correct=int(cm[1,1]),broken_total=int(cm[1].sum()),
       false_alarms=int(cm[:,1].sum()-cm[1,1]),nonbroken_total=int(n-cm[1].sum()),
       confusion_matrix=json.dumps(cm.tolist()))


def split_sources(data,seed):
    groups=pd.DataFrame({'source':data['source'],'label':data['labels']}).drop_duplicates()
    if groups.source.duplicated().any():raise ValueError('A source has inconsistent labels')
    split=StratifiedShuffleSplit(n_splits=1,test_size=1/3,random_state=seed)
    train,hold=next(split.split(groups.source,groups.label))
    a=set(groups.iloc[train].source);b=set(groups.iloc[hold].source)
    if a&b:raise ValueError('Source overlap')
    return np.array([g in a for g in data['source']]),np.array([g in b for g in data['source']])


def head():
    # Hyperparameters fixed before evaluating the test set. Each source may
    # contribute multiple SNR variants, so samples are weighted per source.
    return make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000,random_state=42))


def sample_weights(groups):
    _, inv, counts=np.unique(groups,return_inverse=True,return_counts=True)
    return 1/counts[inv]


def fit_head(x,y,groups):
    weights=sample_weights(groups);weights*=len(weights)/weights.sum()
    net=head();net.fit(x,y,logisticregression__sample_weight=weights)
    if tuple(net.classes_)!=(0,1,2):raise ValueError('Missing class in fusion fit')
    return net


def make_predictions(pn,pd,p_noise_model,h0,h1,x0,x1):
    return {'noisy_clean_cnn':pn.argmax(1),'denoised_clean_cnn':pd.argmax(1),
            'equal_probability_average':((pn+pd)/2).argmax(1),
            'fusion_probabilities_only':h0.predict(x0),
            'fusion_with_difference':h1.predict(x1),
            'noisy_noise_trained_cnn':p_noise_model.argmax(1)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('single_scale_pf','flowse'),required=True)
    ap.add_argument('--threads',type=int,default=4);args=ap.parse_args();torch.set_num_threads(args.threads)
    out=HERE/'results'/args.model;out.mkdir(parents=True,exist_ok=True)
    val=data_idmt('validation',args.model);test=data_idmt('test',args.model)
    if set(val['source'])&set(test['source']):raise ValueError('Validation/test source overlap')
    ext=data_ottawa(args.model)
    net=classifier(GUIDE);noise_net=classifier(NOISY_CK)
    inputs={}
    for name,d in (('validation',val),('test',test),('ottawa',ext)):
        pn=probabilities(net,d['noisy']);pdn=probabilities(net,d['den']);pnn=probabilities(noise_net,d['noisy'])
        x0,x1=features(d['noisy'],d['den'],pn,pdn)
        inputs[name]=(pn,pdn,pnn,x0,x1)
        print('Computed frozen features:',args.model,name,flush=True)
    rows=[];details=[];policies=[]
    for seed in SEEDS:
        fit,hold=split_sources(val,seed)
        h0=fit_head(inputs['validation'][3][fit],val['labels'][fit],val['source'][fit])
        h1=fit_head(inputs['validation'][4][fit],val['labels'][fit],val['source'][fit])
        joblib.dump(h0,out/f'probability_head_seed_{seed}.joblib')
        joblib.dump(h1,out/f'fusion_head_seed_{seed}.joblib')
        policies.append(dict(seed=seed,fit_sources=sorted(map(int,set(val['source'][fit]))),
                             holdout_sources=sorted(map(int,set(val['source'][hold]))),
                             val_fit_pairs=int(fit.sum()),val_hold_pairs=int(hold.sum())))
        for split,d in (('validation_holdout',val),('test',test),('ottawa_proxy',ext)):
            pn,pden,pnn,x0,x1=inputs['validation' if split=='validation_holdout' else 'ottawa' if split=='ottawa_proxy' else 'test']
            mask=hold if split=='validation_holdout' else np.ones(len(d['ids']),dtype=bool)
            predset=make_predictions(pn,pden,pnn,h0,h1,x0,x1)
            for name,pred in predset.items():
                if split=='ottawa_proxy':
                    # This is a proxy: the source datasets' fault labels are not equivalent.
                    p=(pred==1).astype(int);y=d['labels'];cm=confusion_matrix(y[mask],p[mask],labels=[0,1])
                    row=dict(n=int(mask.sum()),accuracy=float(accuracy_score(y[mask],p[mask])),
                        balanced_accuracy=float(balanced_accuracy_score(y[mask],p[mask])),
                        macro_f1=float(f1_score(y[mask],p[mask],labels=[0,1],average='macro',zero_division=0)),
                        broken_recall=float(cm[1,1]/cm[1].sum()),broken_correct=int(cm[1,1]),
                        broken_total=int(cm[1].sum()),false_alarms=int(cm[0,1]),nonbroken_total=int(cm[0].sum()),
                        confusion_matrix=json.dumps(cm.tolist()))
                    true_label=np.where(y==1,'fault','healthy');pred_label=np.where(p==1,'fault','normal')
                else:
                    row=measures(d['labels'][mask],pred[mask]);row['balanced_accuracy']=None
                    true_label=np.array(CLASSES)[d['labels']];pred_label=np.array(CLASSES)[pred]
                rows.append(dict(model=args.model,seed=seed,split=split,method=name,
                                 source_clips=len(set(d['source'][mask])),**row))
                for i in np.flatnonzero(mask):
                    details.append(dict(model=args.model,seed=seed,split=split,method=name,pair_id=int(d['ids'][i]),
                        source_id=int(d['source'][i]),snr_db=float(d['snr'][i]),true_label=true_label[i],
                        prediction=pred_label[i],correct=bool(true_label[i]==pred_label[i]),
                        condition=d['condition'][i] if split=='ottawa_proxy' else true_label[i]))
        print('Evaluated fusion seed',seed,flush=True)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(details).to_csv(out/'decisions.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(model=args.model,seeds=policies,guide=str(GUIDE),
        noise_classifier=str(NOISY_CK),fit='stratified validation-source split, weighted by source',
        caveat='Upstream models used validation for checkpoint selection; both test datasets were previously inspected.'),indent=2)+'\n')
    f=pd.DataFrame(rows);print(f[(f.split=='test') & (f.seed==42)][['method','accuracy','macro_f1','broken_recall','false_alarms']].to_string(index=False),flush=True)

if __name__=='__main__':main()
