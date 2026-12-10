"""Evaluate previously frozen IDMT policies; Ottawa labels are reporting only."""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
HERE=Path(__file__).resolve().parent
SELECT=HERE.parent
BASE=SELECT.parent
sys.path.insert(0,str(SELECT))
from learned_selector import feature_matrix, infer
from experiment import IDMT_CLASSES
from model import StateCNN

def stats(frame):
    y=frame.fault.to_numpy(); pred=frame.predicted_fault.to_numpy()
    f=y==1; n=y==0
    return dict(n=len(y),source_recordings=frame.source_id.nunique(),accuracy=accuracy_score(y,pred),
      balanced_accuracy=balanced_accuracy_score(y,pred) if len(set(y))==2 else np.nan,
      macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),
      faults=int(f.sum()),faults_detected=int(pred[f].sum()),fault_recall=float(pred[f].mean()) if f.any() else np.nan,
      normals=int(n.sum()),false_alarms=int(pred[n].sum()),false_alarm_rate=float(pred[n].mean()) if n.any() else np.nan,
      mean_mse=frame.mse.mean(),denoiser_fraction=frame.used_denoiser.mean())

def main():
    torch.set_num_threads(4)
    frame=pd.read_csv(HERE/'manifest.csv')
    if len(frame)!=192 or frame.source_id.nunique()!=64 or frame.pair_id.duplicated().any():raise ValueError('Bad manifest')
    ck=torch.load(BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt',map_location='cpu')
    if tuple(ck['config']['classes'])!=IDMT_CLASSES: raise ValueError('Class mismatch')
    cnn=StateCNN().eval();cnn.load_state_dict(ck['model'],strict=True)
    pairs=[torch.load(p,map_location='cpu') for p in frame.tensor_path]
    noisy=torch.stack([p['noisy'] for p in pairs]);target=torch.stack([p['clean'] for p in pairs])
    pn=infer(cnn,noisy); x=feature_matrix(noisy,pn)
    noisy_mse=(noisy-target).square().mean((1,2)).numpy()
    all_details=[]
    for model in ('single_scale_pf','flowse'):
        folder=SELECT/'results'/f'idmt_learned_{model}'
        policy=json.loads((folder/f'{model}_clean_seed42_policy.json').read_text())['selected_policy']
        router=joblib.load(folder/f'{model}_clean_seed42_router.joblib')
        den=np.stack([np.load(HERE/'predictions'/model/f'{i:04d}.npy') for i in frame.pair_id])
        if den.shape!=tuple(noisy.shape) or not np.isfinite(den).all():raise ValueError('Invalid denoised output')
        den=torch.from_numpy(den).float();pdn=infer(cnn,den)
        den_mse=(den-target).square().mean((1,2)).numpy()
        estimated=router.predict(x)
        route=estimated[:,1]>estimated[:,0] if policy=='learned' else np.full(len(frame),policy=='fixed_denoised')
        for method,use in [('noisy',np.zeros(len(frame),bool)),('fixed_denoiser',np.ones(len(frame),bool)),('frozen_selector',route)]:
            predictions=np.where(use,pdn.argmax(1),pn.argmax(1))
            table=frame[['pair_id','source_id','condition','fault','load','speed_code','snr_db']].copy()
            table['model']=model;table['method']=method;table['predicted_idmt_class']=[IDMT_CLASSES[i] for i in predictions]
            table['predicted_fault']=(predictions==1).astype(int);table['used_denoiser']=use
            table['mse']=np.where(use,den_mse,noisy_mse)
            all_details.append(table)
    details=pd.concat(all_details,ignore_index=True)
    out=HERE/'results';out.mkdir(exist_ok=True)
    details.to_csv(out/'decisions.csv',index=False)
    rows=[]
    for (model,method), part in details.groupby(['model','method']):
        rows.append(dict(model=model,method=method,group='all',value='all',**stats(part)))
        for col in ('condition','snr_db','load','speed_code'):
            for value,g in part.groupby(col):rows.append(dict(model=model,method=method,group=col,value=value,**stats(g)))
    summary=pd.DataFrame(rows);summary.to_csv(out/'summary.csv',index=False)
    print(summary[summary.group=='all'][['model','method','accuracy','balanced_accuracy','fault_recall','false_alarm_rate','mean_mse','denoiser_fraction']].to_string(index=False))
if __name__=='__main__':main()
