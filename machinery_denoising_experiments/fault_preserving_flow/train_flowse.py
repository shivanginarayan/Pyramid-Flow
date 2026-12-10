"""Matched continuation of IDMT FlowSE with optional frozen classifier loss.

Both arms start from the same existing adapted FlowSE checkpoint. The endpoint
used by the auxiliary classifier is a single-step estimate from a sampled
training interpolation; inference later uses the normal eight-step sampler.
"""
import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'single_scale_flow_comparison/flowse'))
from flowse_idmt import MelPairs, as_flowse_input, build_model, no_transcript

spec=importlib.util.spec_from_file_location('guidance_classifier', BASE/'2d_cnn_classifier/model.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
StateCNN=module.StateCNN
CLASSES=('good','broken','heavyload')


def batch_loss(model, classifier, batch, device, weight):
    noisy=as_flowse_input(batch['noisy'],device)
    clean=as_flowse_input(batch['clean'],device)
    x0=torch.randn_like(clean)
    t=torch.rand((clean.shape[0],),device=device,dtype=clean.dtype)
    tt=t[:,None,None]
    xt=(1-tt)*x0+tt*clean
    text=no_transcript(clean.shape[0],device)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        v=model.transformer(x=xt,cond=noisy,text=text,time=t,drop_audio_cond=False,drop_text=False)
        flow_loss=F.mse_loss(v.float(),(clean-x0).float())
    # Same classifier forward in both arms, so matching RNG and compute paths.
    # No torch.no_grad(): gradients must pass through the frozen classifier to v.
    estimate=(xt+(1-tt)*v).transpose(1,2).unsqueeze(1).float()
    labels=torch.tensor([CLASSES.index(x) for x in batch['state']],device=device,dtype=torch.long)
    with torch.autocast(device_type='cuda',enabled=False):
        ce=F.cross_entropy(classifier(estimate),labels)
    return flow_loss+weight*ce, flow_loss, ce


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=('flow_only','fault_guided'),required=True)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--max-train',type=int,default=0)
    ap.add_argument('--max-val',type=int,default=0)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--lr',type=float,default=1e-5)
    ap.add_argument('--weight',type=float,default=.02)
    ap.add_argument('--max-runtime-seconds',type=int,default=19800)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if args.smoke: args.max_train,args.max_val,args.epochs=3,3,1
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4);device=torch.device('cuda')
    train,val=MelPairs('train'),MelPairs('validation')
    if args.max_train: train=torch.utils.data.Subset(train,range(min(args.max_train,len(train))))
    if args.max_val: val=torch.utils.data.Subset(val,range(min(args.max_val,len(val))))
    loader=DataLoader(train,batch_size=1,shuffle=True,num_workers=0,pin_memory=True)
    validation=DataLoader(val,batch_size=1,shuffle=False,num_workers=0,pin_memory=True)
    source=BASE/'single_scale_flow_comparison/flowse/checkpoints/best.pt'
    ck=torch.load(source,map_location='cpu');cfg=ck['architecture']
    model=build_model(cfg['dim'],cfg['depth'],cfg['heads'],checkpoint_activations=True)
    model.load_state_dict(ck['model'],strict=True);model.to(device)
    guide_ck=BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt'
    guide_data=torch.load(guide_ck,map_location='cpu')
    if tuple(guide_data['config']['classes'])!=CLASSES:raise ValueError('Classifier labels differ')
    guide=StateCNN().to(device).eval();guide.load_state_dict(guide_data['model'],strict=True)
    for p in guide.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    weight=args.weight if args.arm=='fault_guided' else 0.0
    run_name='smoke' if args.smoke else ('runs' if args.seed==42 else f'runs_seed_{args.seed}')
    dest=HERE/run_name/args.arm;dest.mkdir(parents=True,exist_ok=True)
    best=float('inf');start=time.monotonic();history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(set_to_none=True); losses=[]; stopped=False
        for i,batch in enumerate(loader):
            loss,flow,ce=batch_loss(model,guide,batch,device,weight)
            if not torch.isfinite(loss):raise ValueError('Non-finite loss')
            if epoch==1 and i==0:
                gradient=torch.autograd.grad(ce, model.transformer.proj_out.weight, retain_graph=True)[0]
                if not torch.isfinite(gradient).all() or float(gradient.abs().sum())==0:
                    raise RuntimeError('Classifier loss does not reach the flow model')
                print('Verified classifier loss reaches the flow model',flush=True)
            (loss/3).backward();losses.append((float(flow.detach()),float(ce.detach())))
            if (i+1)%3==0 or i+1==len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();optimizer.zero_grad(set_to_none=True)
            if (i+1)%60==0:print(f'{args.arm} epoch {epoch}: {i+1}/{len(loader)} flow={losses[-1][0]:.4f} ce={losses[-1][1]:.4f}',flush=True)
            if args.max_runtime_seconds and (i+1)%3==0 and time.monotonic()-start>=args.max_runtime_seconds:
                stopped=True;break
        model.eval();vals=[]; valce=[]
        with torch.no_grad():
            for i,batch in enumerate(validation):
                torch.manual_seed(50000+i);torch.cuda.manual_seed_all(50000+i)
                _,fl,ce=batch_loss(model,guide,batch,device,weight)
                vals.append(float(fl));valce.append(float(ce))
        flowval=float(np.mean(vals))
        row=dict(epoch=epoch,train_pairs=len(losses),train_flow=float(np.mean([v[0] for v in losses])),
            train_ce=float(np.mean([v[1] for v in losses])),val_flow=flowval,val_ce=float(np.mean(valce)),
            elapsed_seconds=time.monotonic()-start,partial_epoch=stopped)
        history.append(row);(dest/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(args.arm,row,flush=True)
        if flowval<best:
            best=flowval
            torch.save(dict(model=model.state_dict(),architecture=cfg,epoch=epoch,val_flow=flowval,
                arm=args.arm,classifier_weight=weight,seed=args.seed,base_checkpoint=str(source),
                guide_checkpoint=str(guide_ck),train_count=len(train),val_count=len(val),partial_epoch=stopped,
                method='flow velocity MSE plus classifier CE on one-step estimated endpoint'),dest/'best.pt')
        if stopped:break
    print('Finished:',dest,flush=True)
if __name__=='__main__':main()
