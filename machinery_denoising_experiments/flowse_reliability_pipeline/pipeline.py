"""IDMT reliability pilot: matched FlowSE/noisy alarm, with normal-only calibration.

The previously inspected test split is used for reporting only.  All model
outputs are normalized log-Mels, not waveforms.  `review` is not counted as
correct detection; a disagreement flag cannot guarantee fault preservation.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'single_scale_flow_comparison'))
from experiment_common import MelPairs

spec=importlib.util.spec_from_file_location('reliability_cnn',BASE/'2d_cnn_classifier/model.py')
cnn_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(cnn_module)
CNN_CHECKPOINT=BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt'
CLASSES=('good','broken','heavyload')
BUDGETS=(0.10,0.20,0.30,0.50)


def load_items(split):
    items=list(MelPairs(split))
    ids=np.array([r['pair_id'] for r in items],dtype=int)
    if len(set(ids))!=len(ids):raise ValueError('Duplicated pair IDs')
    return {'ids':ids,'groups':ids//3,'state':np.array([r['state'] for r in items]),
            'snr':np.array([r['snr_db'] for r in items]),
            'noisy':torch.stack([r['noisy'] for r in items]).numpy(),
            'clean':torch.stack([r['clean'] for r in items]).numpy()}


def denoised(d,split,steps):
    folder=BASE/'adaptive_flow_compute/results/flowse'/split/f'steps_{steps}'
    x=np.stack([np.load(folder/f'{i:04d}.npy') for i in d['ids']])
    if x.shape!=d['noisy'].shape or not np.isfinite(x).all():raise ValueError('Invalid FlowSE cache')
    return x.astype(np.float32)


def group_normal_split(d,seed):
    normals=pd.DataFrame({'group':d['groups'],'state':d['state']})
    normals=normals[normals.state!='broken'].drop_duplicates()
    if normals.group.duplicated().any():raise ValueError('A source group has inconsistent labels')
    a,b=train_test_split(normals,test_size=.5,random_state=seed,stratify=normals.state)
    cal=set(a.group);review=set(b.group)
    if cal&review:raise ValueError('Calibration and review groups overlap')
    return np.isin(d['groups'],list(cal)),np.isin(d['groups'],list(review)),sorted(cal),sorted(review)


def build_reference(train):
    # One clean normal reference per training source clip. The first available
    # mixture's common gain may slightly change amplitude across references.
    seen=set();indices=[]
    for i,(group,state) in enumerate(zip(train['groups'],train['state'])):
        if state!='broken' and group not in seen:seen.add(group);indices.append(i)
    x=train['clean'][indices].reshape(len(indices),-1).astype(np.float32)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    return x,np.array(sorted(seen))


def cosine_scores(x,ref):
    x=x.reshape(len(x),-1).astype(np.float32)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    return 1-(x@ref.T).max(axis=1)


def cnn_scores(x,net):
    out=[]
    with torch.inference_mode():
        for block in np.array_split(x,max(1,(len(x)+15)//16)):
            out.append(torch.softmax(net(torch.from_numpy(block).float()[:,None]),dim=1)[:,1].numpy())
    return np.concatenate(out)


def score(detector,x,ref,net):
    return cosine_scores(x,ref) if detector=='mel_cosine_1nn' else cnn_scores(x,net)


def qhigher(x,q):
    if not len(x):raise ValueError('Empty calibration sample')
    # numpy 1.23+ uses method; old deployed versions use interpolation.
    try:return float(np.quantile(x,q,method='higher'))
    except TypeError:return float(np.quantile(x,q,interpolation='higher'))


def percentile(scores,cal):
    # Separate score scales; empirical percentile in the normal calibration set.
    return np.searchsorted(np.sort(cal),scores,side='right')/len(cal)


def budget_threshold(values,budget):
    # Choose solely on normal validation-policy samples. Strict comparison
    # conservatively handles tied scores; actual test workload is reported.
    return qhigher(values,1-budget)


def random_values(ids,seed):
    # Deterministic independent per-mixture scores; no label or clean input.
    import hashlib
    return np.array([int.from_bytes(hashlib.sha256(f'{seed}:{i}'.encode()).digest()[:8],'big')/2**64 for i in ids])


def outcome(y,alarm,review):
    normal=~y;auto=~review;positive=y
    missed=positive&auto&~alarm
    fa=normal&auto&alarm
    automatic=auto.sum();auto_errors=((alarm!=y)&auto).sum()
    return dict(n=len(y),review=int(review.sum()),review_fraction=float(review.mean()),
       review_faults=int((review&y).sum()),faults=int(y.sum()),review_normals=int((review&normal).sum()),
       normals=int(normal.sum()),auto_faults=int((auto&y).sum()),auto_normals=int((auto&normal).sum()),
       missed_faults=int(missed.sum()),missed_fraction_all_faults=float(missed.sum()/positive.sum()),
       missed_fraction_auto_faults=float(missed.sum()/(auto&positive).sum()) if (auto&positive).any() else None,
       false_alarms=int(fa.sum()),false_alarm_fraction_all_normals=float(fa.sum()/normal.sum()),
       auto_errors=int(auto_errors),auto_error_fraction=float(auto_errors/automatic) if automatic else None,
       coverage=float(auto.mean()),detected_faults=int((positive&auto&alarm).sum()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,choices=(8,24),default=24)
    ap.add_argument('--split-seed',type=int,default=42);ap.add_argument('--random-seed',type=int,default=1729)
    ap.add_argument('--threads',type=int,default=4);args=ap.parse_args();torch.set_num_threads(args.threads)
    train,val,test=(load_items(s) for s in ('train','validation','test'))
    for a,b in ((train,val),(train,test),(val,test)):
        if set(a['groups'])&set(b['groups']):raise ValueError('Source-clip overlap across split')
    valden=denoised(val,'validation',args.steps);testden=denoised(test,'test',args.steps)
    cal,pol,cal_groups,policy_groups=group_normal_split(val,args.split_seed)
    if not (val['state'][cal]!='broken').all() or not (val['state'][pol]!='broken').all():raise ValueError('Faults in calibration')
    ref,refgroups=build_reference(train)
    ck=torch.load(CNN_CHECKPOINT,map_location='cpu')
    if tuple(ck['config']['classes'])!=CLASSES:raise ValueError('CNN label order mismatch')
    net=cnn_module.StateCNN().eval();net.load_state_dict(ck['model'],strict=True)
    torch.set_num_threads(args.threads)
    out=HERE/'results'/f'flowse_{args.steps}_seed_{args.split_seed}';out.mkdir(parents=True,exist_ok=True)
    joblib.dump(ref,out/'normal_reference.joblib')
    all_summary=[];all_details=[];meta=[]
    for detector in ('mel_cosine_1nn','supervised_clean_cnn'):
        vr=score(detector,val['noisy'],ref,net);vd=score(detector,valden,ref,net)
        tr=score(detector,test['noisy'],ref,net);td=score(detector,testden,ref,net)
        raw_cut=qhigher(vr[cal],.95);den_cut=qhigher(vd[cal],.95)
        # Calibrators and fused cutoff use only calibration-normal sources.
        vpr,vpd=percentile(vr,vr[cal]),percentile(vd,vd[cal])
        tpr,tpd=percentile(tr,vr[cal]),percentile(td,vd[cal])
        fused_cut=qhigher((vpr[cal]+vpd[cal])/2,.95)
        val_dis=(vr>raw_cut)!=(vd>den_cut)
        test_dis=(tr>raw_cut)!=(td>den_cut)
        # Rank disagreements first; then prioritize values close to a cutoff.
        # Bounds on percentile rank make the 2-point priority unambiguous.
        v_conf=-np.abs(vpd-.95);t_conf=-np.abs(tpd-.95)
        v_raw_conf=-np.abs(vpr-.95);t_raw_conf=-np.abs(tpr-.95)
        v_dis_score=2*val_dis.astype(float)+v_conf
        t_dis_score=2*test_dis.astype(float)+t_conf
        scores_val={'den_score_uncertainty':v_conf,'raw_score_uncertainty':v_raw_conf,
                    'disagreement_priority':v_dis_score,'random_review':random_values(val['ids'],args.random_seed)}
        scores_test={'den_score_uncertainty':t_conf,'raw_score_uncertainty':t_raw_conf,
                     'disagreement_priority':t_dis_score,'random_review':random_values(test['ids'],args.random_seed)}
        y=test['state']=='broken';raw_alarm=tr>raw_cut;den_alarm=td>den_cut
        f_alarm=(tpr+tpd)/2>fused_cut
        cases=[('raw_only',None,raw_alarm,np.zeros(len(y),bool)),
               ('flowse_only',None,den_alarm,np.zeros(len(y),bool)),
               ('equal_score_fusion',None,f_alarm,np.zeros(len(y),bool)),
               ('agreement_review',None,den_alarm,test_dis)]
        thresholds={}
        for method in scores_val:
            for budget in BUDGETS:
                threshold=budget_threshold(scores_val[method][pol],budget)
                thresholds[f'{method}:{budget}']=threshold
                cases.append((method,budget,den_alarm,scores_test[method]>threshold))
                # Offline batch-only control: use the test batch's *unlabeled*
                # ranking to enforce an identical review count across policies.
                # This is transductive and is not the streaming deployment rule.
                k=int(round(budget*len(y)))
                order=np.lexsort((test['ids'],-scores_test[method]))
                selected=np.zeros(len(y),dtype=bool);selected[order[:k]]=True
                cases.append((method+'_offline_batch',budget,den_alarm,selected))
        for name,budget,alarm,review in cases:
            all_summary.append(dict(detector=detector,method=name,target_normal_review=budget,
                                    source_clips=len(set(test['groups'])),**outcome(y,alarm,review)))
            for i in range(len(y)):
                all_details.append(dict(detector=detector,method=name,target_normal_review=budget,
                    pair_id=int(test['ids'][i]),source_id=int(test['groups'][i]),state=test['state'][i],
                    snr_db=float(test['snr'][i]),noisy_score=float(tr[i]),denoised_score=float(td[i]),
                    noisy_alarm=bool(raw_alarm[i]),denoised_alarm=bool(den_alarm[i]),
                    output='review' if review[i] else ('anomaly' if alarm[i] else 'normal')))
        metadata=dict(detector=detector,raw_threshold=raw_cut,den_threshold=den_cut,fused_cut=fused_cut,
            normal_calibration_scores_raw=vr[cal].tolist(),normal_calibration_scores_denoised=vd[cal].tolist(),
            review_thresholds=thresholds,calibration_source_ids=cal_groups,review_source_ids=policy_groups,
            validation_calibration_mixtures=int(cal.sum()),validation_review_mixtures=int(pol.sum()),
            validation_normal_agreement_review_fraction=float(val_dis[pol].mean()),
            exploratory_test_raw_auroc=float(roc_auc_score(y,tr)),exploratory_test_denoised_auroc=float(roc_auc_score(y,td)))
        meta.append(metadata)
    pd.DataFrame(all_summary).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(all_details).to_csv(out/'decisions.csv',index=False)
    (out/'policy.json').write_text(json.dumps(dict(steps=args.steps,split_seed=args.split_seed,
       train_normal_sources=len(refgroups),train_source_ids=refgroups.tolist(),detectors=meta,
       warning='Test previously examined. Calibration does not establish false-alarm or safety guarantees.'),indent=2)+'\n')
    print(pd.DataFrame(all_summary)[['detector','method','target_normal_review','review_fraction',
          'missed_faults','faults','false_alarms','normals','auto_error_fraction']].to_string(index=False),flush=True)

if __name__=='__main__':main()
