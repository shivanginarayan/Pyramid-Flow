"""Export each continuation's validation/test outputs with matched start noise."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'single_scale_flow_comparison/flowse'))
from flowse_idmt import MelPairs,as_flowse_input,build_model,no_transcript


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=('flow_only','fault_guided'),required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);device=torch.device('cuda')
    run_name='smoke' if args.smoke else ('runs' if args.seed==42 else f'runs_seed_{args.seed}')
    root=HERE/run_name/args.arm
    ck=torch.load(root/'best.pt',map_location='cpu');cfg=ck['architecture']
    net=build_model(cfg['dim'],cfg['depth'],cfg['heads'],checkpoint_activations=False)
    net.load_state_dict(ck['model'],strict=True);net.to(device).eval()
    with torch.inference_mode():
        for split in ('validation','test'):
            data=MelPairs(split)
            if args.smoke:data=torch.utils.data.Subset(data,range(3))
            dest=root/'outputs'/split;dest.mkdir(parents=True,exist_ok=True)
            for i,batch in enumerate(DataLoader(data,batch_size=1,shuffle=False)):
                pair_id=int(batch['pair_id'].item())
                torch.manual_seed(60000+pair_id);torch.cuda.manual_seed_all(60000+pair_id)
                noisy=as_flowse_input(batch['noisy'],device)
                pred,_=net.sample(cond=noisy,text=no_transcript(1,device),steps=8,cfg_strength=0.0,drop_text=False)
                pred=pred[0].float().transpose(0,1).contiguous()
                if pred.shape!=(128,259) or not torch.isfinite(pred).all():raise ValueError('Invalid output')
                np.save(dest/f'{pair_id:04d}.npy',pred.cpu().numpy())
                if (i+1)%30==0 or i+1==len(data):print(args.arm,split,i+1,'/',len(data),flush=True)
if __name__=='__main__':main()
