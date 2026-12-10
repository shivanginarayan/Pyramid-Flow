"""Matched continuation of single-scale PF, with optional fault-aware loss."""
import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.utils.data import DataLoader
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'single_scale_flow_comparison/single_scale_pf'))
spec=importlib.util.spec_from_file_location('original_pf_training',BASE/'single_scale_flow_comparison/single_scale_pf/train.py')
pt=importlib.util.module_from_spec(spec);spec.loader.exec_module(pt)
from experiment_common import MelPairs,pack,unpack,pack_mask
spec2=importlib.util.spec_from_file_location('pf_guide_classifier',BASE/'2d_cnn_classifier/model.py')
cm=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(cm)
CLASSES=('good','broken','heavyload')


def loss_fn(model,guide,batch,accelerator,weight,quiet):
    device=accelerator.device
    clean=pack(batch['clean'].to(device));noisy=pack(batch['noisy'].to(device))
    with contextlib.redirect_stdout(quiet):
        flow,_,out=model(packed_audio=clean,noisy_packed_audio=noisy,text=['machinery audio'],
                         packed_audio_mask=pack_mask(clean.shape[0],device),use_temporal_pyramid=False,
                         accelerator=accelerator,return_outputs=True)
    velocity=out['model_preds_list'][0]
    # PF uses target=noisy-clean and x_t=sigma*noisy+(1-sigma)*clean.
    # The corresponding one-step endpoint estimate is x_t - sigma*velocity.
    current=out['noisy_latents_list'][0][0]
    estimate=unpack(current-out['ratios_list'][0]*velocity).float()[:,None]
    y=torch.tensor([CLASSES.index(s) for s in batch['state']],device=device)
    with torch.autocast(device_type='cuda',enabled=False): ce=F.cross_entropy(guide(estimate),y)
    return flow+weight*ce,flow,ce,velocity


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=('flow_only','fault_guided'),required=True)
    ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--lr',type=float,default=1e-6)
    ap.add_argument('--weight',type=float,default=.02);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--max-runtime-seconds',type=int,default=19800);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);np.random.seed(args.seed);torch.set_num_threads(4)
    accelerator=Accelerator(mixed_precision='bf16');device=accelerator.device
    train,val=MelPairs('train'),MelPairs('validation')
    if args.smoke:train=torch.utils.data.Subset(train,range(3));val=torch.utils.data.Subset(val,range(3));args.epochs=1
    loader=DataLoader(train,batch_size=1,shuffle=True,num_workers=0,pin_memory=True)
    validation=DataLoader(val,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
    model=pt.make_model(gradient_checkpointing=True)
    source=BASE/'single_scale_flow_comparison/single_scale_pf/checkpoints/best.pt'
    ck=torch.load(source,map_location='cpu')
    if ck.get('stages')!=[1]:raise ValueError('Expected single-scale PF')
    model.dit.load_state_dict(ck['dit'],strict=True);model.dit.to(device);model.text_encoder.to(device).eval()
    for p in model.text_encoder.parameters():p.requires_grad_(False)
    guide_ck=BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt'
    gc=torch.load(guide_ck,map_location='cpu')
    if tuple(gc['config']['classes'])!=CLASSES:raise ValueError('Unexpected class order')
    guide=cm.StateCNN().to(device).eval();guide.load_state_dict(gc['model'],strict=True)
    for p in guide.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.dit.parameters(),lr=args.lr,weight_decay=.01)
    weight=args.weight if args.arm=='fault_guided' else 0.
    run_name='smoke_pf' if args.smoke else ('runs_pf' if args.seed==42 else f'runs_pf_seed_{args.seed}')
    dest=HERE/run_name/args.arm;dest.mkdir(parents=True,exist_ok=True)
    history=[];best=float('inf');started=time.monotonic()
    with open(os.devnull,'w') as quiet:
        for epoch in range(1,args.epochs+1):
            model.dit.train();optimizer.zero_grad(set_to_none=True);losses=[];stopped=False
            for i,batch in enumerate(loader):
                loss,flow,ce,velocity=loss_fn(model,guide,batch,accelerator,weight,quiet)
                if not torch.isfinite(loss):raise ValueError('Nonfinite PF loss')
                if epoch==1 and i==0:
                    gradient=torch.autograd.grad(ce,velocity,retain_graph=True)[0]
                    if not torch.isfinite(gradient).all() or float(gradient.abs().sum())==0:raise RuntimeError('No fault gradient')
                    print('Verified classifier loss reaches PF velocity',flush=True)
                accelerator.backward(loss/3);losses.append((float(flow.detach()),float(ce.detach())))
                if (i+1)%3==0 or i+1==len(loader):
                    torch.nn.utils.clip_grad_norm_(model.dit.parameters(),1.0);optimizer.step();optimizer.zero_grad(set_to_none=True)
                if (i+1)%60==0:print(args.arm,'epoch',epoch,i+1,'/',len(loader),'flow',losses[-1][0],'ce',losses[-1][1],flush=True)
                if args.max_runtime_seconds and (i+1)%3==0 and time.monotonic()-started>=args.max_runtime_seconds:
                    stopped=True;break
            model.dit.eval();vals=[];ces=[]
            with torch.no_grad():
                for i,batch in enumerate(validation):
                    torch.manual_seed(50000+i);torch.cuda.manual_seed_all(50000+i)
                    _,flow,ce,_=loss_fn(model,guide,batch,accelerator,weight,quiet);vals.append(float(flow));ces.append(float(ce))
            score=float(np.mean(vals));row=dict(epoch=epoch,train_pairs=len(losses),train_flow=float(np.mean([x[0] for x in losses])),
                train_ce=float(np.mean([x[1] for x in losses])),val_flow=score,val_ce=float(np.mean(ces)),
                elapsed_seconds=time.monotonic()-started,partial_epoch=stopped)
            history.append(row);(dest/'history.json').write_text(json.dumps(history,indent=2)+'\n');print(args.arm,row,flush=True)
            if score<best:
                best=score;torch.save(dict(dit=model.dit.state_dict(),stages=[1],stage_range=[0,1],epoch=epoch,
                    val_flow=score,arm=args.arm,classifier_weight=weight,seed=args.seed,base_checkpoint=str(source),
                    guide_checkpoint=str(guide_ck),train_count=len(train),val_count=len(val),partial_epoch=stopped),dest/'best.pt')
            if stopped:break
    print('Finished:',dest,flush=True)
if __name__=='__main__':main()
