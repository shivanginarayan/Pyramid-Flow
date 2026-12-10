"""Frozen BEATs raw-waveform baseline; not an enhanced-audio evaluator."""
import hashlib
import importlib
import types
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parents[1]
BASE=HERE.parents[1]
MODEL=BASE/'annomaly_detection_dcase_asd_toolkit/dcase-asd-toolkit/asdkit/models/pretrained_models/beats'
CHECKPOINT=HERE/'data/BEATs_iter3.pt'
EXPECTED='8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34'

def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()

def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if filehash(CHECKPOINT)!=EXPECTED: raise ValueError('Unexpected BEATs checkpoint hash')
    module=types.ModuleType('local_beats');module.__path__=[str(MODEL)]
    sys.modules['local_beats']=module
    beats=importlib.import_module('local_beats.BEATs')
    checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    cfg=beats.BEATsConfig(checkpoint['cfg']);model=beats.BEATs(cfg)
    model.load_state_dict(checkpoint['model'],strict=True);model.cuda().eval()
    m=pd.read_csv(HERE/'data/manifest.csv')
    if len(m)!=1200:raise ValueError('Bad manifest')
    embeds=[]
    with torch.inference_mode():
        for i in range(0,len(m),8):
            rows=m.iloc[i:i+8];audio=[]
            for path in rows.wav_path:
                x,sr=torchaudio.load(path)
                if x.shape[0]!=1 or sr!=16000 or x.shape[1]<48000:raise ValueError('Unexpected WAV')
                audio.append(x[0,:48000])
            features,_=model.extract_features(torch.stack(audio).cuda())
            if features.ndim!=3:raise ValueError('Expected pretrained temporal representations')
            x=features.mean(dim=1).cpu().numpy()
            if not np.isfinite(x).all():raise ValueError('Non-finite BEATs features')
            embeds.append(x)
            if (i+len(rows))%100==0 or i+len(rows)==len(m):print(f'BEATs: {i+len(rows)}/{len(m)}',flush=True)
    e=np.concatenate(embeds);e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-12)
    predictions=[];metrics=[]
    for machine,g in m.groupby('machine'):
        ref=g[g.role=='reference'];test=g[g.role=='test']
        r=e[ref.index.to_numpy()];x=e[test.index.to_numpy()]
        s=1-np.max(x@r.T,axis=1);labels=(test.condition=='anomaly').astype(int).to_numpy()
        row=dict(machine=machine,detector='beats_1nn',method='raw_waveform',n=len(test),pauc=roc_auc_score(labels,s,max_fpr=.1))
        for domain in ('source','target'):
            mask=(test.domain==domain).to_numpy()
            if mask.sum()!=100 or labels[mask].sum()!=50:raise ValueError('Bad evaluation split')
            row[domain+'_auc']=roc_auc_score(labels[mask],s[mask])
        metrics.append(row)
        predictions.extend(dict(machine=machine,pair_id=int(v.pair_id),domain=v.domain,label=int(y),score=float(z)) for v,y,z in zip(test.itertuples(index=False),labels,s))
    out=HERE/'results/beats_waveform';out.mkdir(parents=True,exist_ok=True)
    np.save(out/'embeddings.npy',e)
    pd.DataFrame(predictions).to_csv(out/'test_scores.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'per_machine.csv',index=False)
    (out/'run.json').write_text(json.dumps({'checkpoint_sha256':EXPECTED,'manifest_sha256':filehash(HERE/'data/manifest.csv'),'crop_seconds':3,'pool':'mean'},indent=2)+'\n')
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
if __name__=='__main__':main()
