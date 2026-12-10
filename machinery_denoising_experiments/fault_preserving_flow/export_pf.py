"""Export matched PF continuations at eight steps."""
import argparse
import contextlib
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE/'adaptive_flow_compute'))
from evaluate_budgets import load_model,predict
from experiment_common import MelPairs


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=('flow_only','fault_guided'),required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);device=torch.device('cuda')
    run_name='smoke_pf' if args.smoke else ('runs_pf' if args.seed==42 else f'runs_pf_seed_{args.seed}')
    root=HERE/run_name/args.arm
    checkpoint=torch.load(root/'best.pt',map_location='cpu')
    model,aux=load_model('single_scale_pf',device)
    model.dit.load_state_dict(checkpoint['dit'],strict=True);model.dit.eval()
    with open(os.devnull,'w') as quiet,torch.inference_mode():
        for split in ('validation','test'):
            data=MelPairs(split)
            if args.smoke:data=torch.utils.data.Subset(data,range(3))
            dest=root/'outputs'/split;dest.mkdir(parents=True,exist_ok=True)
            for i,batch in enumerate(DataLoader(data,batch_size=1,shuffle=False)):
                pair_id=int(batch['pair_id'].item());noisy=batch['noisy'].to(device)
                with contextlib.redirect_stdout(quiet):
                    pred=predict('single_scale_pf',model,aux,noisy,pair_id,8,device)
                if pred.shape!=(128,259) or not torch.isfinite(pred).all():raise ValueError('Invalid output')
                np.save(dest/f'{pair_id:04d}.npy',pred.cpu().numpy())
                if (i+1)%30==0 or i+1==len(data):print(args.arm,split,i+1,'/',len(data),flush=True)
if __name__=='__main__':main()
