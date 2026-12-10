"""Export both continuation arms on previously examined Ottawa mixtures."""
import argparse
import contextlib
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE/'adaptive_flow_compute'))
from evaluate_budgets import load_model,predict

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('flowse','single_scale_pf'),required=True)
    ap.add_argument('--arm',choices=('flow_only','fault_guided'),required=True);args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);device=torch.device('cuda')
    directory=HERE/('runs_pf' if args.model=='single_scale_pf' else 'runs')/args.arm
    ck=torch.load(directory/'best.pt',map_location='cpu')
    model,aux=load_model(args.model,device)
    if args.model=='single_scale_pf':model.dit.load_state_dict(ck['dit'],strict=True);model.dit.eval()
    else:model.load_state_dict(ck['model'],strict=True);model.eval()
    manifest=BASE/'selective_denoising/ottawa_frozen_test/manifest.csv';frame=pd.read_csv(manifest)
    if len(frame)!=192 or frame.pair_id.duplicated().any():raise ValueError('Unexpected Ottawa manifest')
    out=directory/'outputs/ottawa';out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(),open(os.devnull,'w') as quiet:
        for i,row in enumerate(frame.itertuples(index=False)):
            item=torch.load(row.tensor_path,map_location='cpu');noisy=item['noisy'][None].to(device)
            with contextlib.redirect_stdout(quiet):
                pred=predict(args.model,model,aux,noisy,int(row.pair_id)+100000,8,device)
            if pred.shape!=(128,259) or not torch.isfinite(pred).all():raise ValueError('Invalid output')
            np.save(out/f'{row.pair_id:04d}.npy',pred.cpu().numpy())
            if (i+1)%48==0 or i+1==len(frame):print(args.model,args.arm,i+1,'/',len(frame),flush=True)
if __name__=='__main__':main()
