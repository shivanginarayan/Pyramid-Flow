"""Export both frozen IDMT denoisers on Ottawa; no label-based selection."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'adaptive_flow_compute'))
from evaluate_budgets import load_model,predict

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=('flowse','single_scale_pf'),required=True)
    args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);device=torch.device('cuda')
    net,aux=load_model(args.model,device)
    frame=pd.read_csv(HERE/'manifest.csv')
    dest=HERE/'predictions'/args.model;dest.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for j,row in enumerate(frame.itertuples(index=False)):
            item=torch.load(row.tensor_path,map_location='cpu'); noisy=item['noisy'][None].to(device)
            result=predict(args.model,net,aux,noisy,int(row.pair_id)+100000,8,device)
            if result.shape!=(128,259) or not torch.isfinite(result).all():raise ValueError('Invalid output')
            np.save(dest/f'{row.pair_id:04d}.npy',result.cpu().numpy())
            if (j+1)%24==0 or j+1==len(frame):print(args.model,j+1,'/',len(frame),flush=True)
if __name__=='__main__':main()
