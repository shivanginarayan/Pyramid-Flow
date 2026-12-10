"""Run the three verified IDMT denoisers on a fixed DCASE manifest."""
import argparse
import contextlib
import io
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parents[1]
STUDY=HERE.parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(STUDY/'cross_domain'))
from export import load_pyramid, pyramid_predict, load_model, predict


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',choices=['three_stage_pf','single_scale_pf','flowse'],required=True)
    ap.add_argument('--max-samples',type=int,default=0)
    a=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    data=pd.read_csv(HERE/'data/manifest.csv')
    if len(data)!=1200 or data.pair_id.duplicated().any(): raise ValueError('Incomplete or duplicate manifest')
    if a.max_samples: data=data.head(a.max_samples)
    device=torch.device('cuda')
    model,aux=load_pyramid(device) if a.model=='three_stage_pf' else load_model(a.model,device)
    folder=HERE/'results'/('smoke' if a.max_samples else 'full')/a.model
    out=folder/'predictions';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,row in enumerate(data.itertuples(index=False)):
        x=torch.load(row.tensor_path,map_location='cpu')['noisy'][None].to(device)
        torch.cuda.synchronize();start=time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            estimate=pyramid_predict(model,aux,x,8,device) if a.model=='three_stage_pf' else predict(a.model,model,aux,x,int(row.pair_id),24,device)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
        if tuple(estimate.shape)!=(128,259) or not torch.isfinite(estimate).all(): raise ValueError(f'Invalid prediction {row.pair_id}')
        dest=out/f'{int(row.pair_id):04d}.npy';tmp=dest.with_suffix('.tmp.npy')
        np.save(tmp,estimate.cpu().numpy());os.replace(tmp,dest)
        rows.append(dict(pair_id=int(row.pair_id),inference_ms=elapsed))
        if (i+1)%50==0 or i+1==len(data): print(f'{a.model}: {i+1}/{len(data)}',flush=True)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    ckpt={'three_stage_pf':ROOT/'audio_checkpoints_idmt_directmel_full/best.pt',
          'single_scale_pf':ROOT/'machinery_denoising_experiments/single_scale_flow_comparison/single_scale_pf/checkpoints/best.pt',
          'flowse':ROOT/'machinery_denoising_experiments/single_scale_flow_comparison/flowse/checkpoints/best.pt'}[a.model]
    (folder/'run.json').write_text(json.dumps({'checkpoint_sha256':sha256(ckpt),'manifest_sha256':sha256(HERE/'data/manifest.csv'),
        'samples':len(data),'steps_per_stage':8 if a.model=='three_stage_pf' else None,'steps':24,'device':torch.cuda.get_device_name(device)},indent=2)+'\n')

if __name__=='__main__':main()
