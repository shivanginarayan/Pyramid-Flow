"""Repeat original full-size three-stage PF fine-tuning from pretrained weights."""
import argparse
import contextlib
import os
import time
import pandas as pd
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from shared import HERE, ROOT, pack, pack_mask
from experiment_common import MelPairs
from pyramid_dit import PyramidDiTForAudioGeneration


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    accelerator=Accelerator(mixed_precision='bf16')
    model=PyramidDiTForAudioGeneration(model_path=str(ROOT/'pyramid_flow_model'),model_dtype='bf16',
        model_name='pyramid_flux',use_gradient_checkpointing=True,load_text_encoder=True,
        use_video_encoder=False,use_temporal_causal=True,sample_ratios=[1,1,1],stages=[1,2,4])
    model.dit.cuda(); model.text_encoder.cuda().eval()
    for parameter in model.text_encoder.parameters(): parameter.requires_grad_(False)
    train=DataLoader(MelPairs('train'),batch_size=3,shuffle=True,drop_last=True,
                     generator=torch.Generator().manual_seed(args.seed))
    val=DataLoader(MelPairs('validation'),batch_size=3,shuffle=False,drop_last=True)
    optimizer=torch.optim.AdamW(model.dit.parameters(),lr=1e-5,weight_decay=0.01)
    out=HERE/'denoiser_seeds'/f'pf_seed{args.seed}'
    if (out/'best.pt').exists(): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    best=float('inf'); history=[]; started=time.monotonic()
    def loss_for(batch):
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            loss,_=model(packed_audio=pack(batch['clean'].cuda()),noisy_packed_audio=pack(batch['noisy'].cuda()),
                packed_audio_mask=pack_mask(len(batch['clean']),torch.device('cuda')),
                text=['machinery audio']*len(batch['clean']),accelerator=accelerator)
        return loss
    for epoch in range(1,11):
        model.dit.train(); losses=[]
        for i,batch in enumerate(train):
            optimizer.zero_grad(set_to_none=True); loss=loss_for(batch)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            accelerator.backward(loss); torch.nn.utils.clip_grad_norm_(model.dit.parameters(),1.)
            optimizer.step(); losses.append(loss.item())
            if (i+1)%40==0: print(f'PF seed {args.seed} epoch {epoch}: {i+1}/{len(train)}',flush=True)
        model.dit.eval(); vals=[]
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for i,batch in enumerate(val):
                torch.manual_seed(50000+i); torch.cuda.manual_seed_all(50000+i)
                value=loss_for(batch).item()
                if not torch.isfinite(torch.tensor(value)): raise ValueError('Nonfinite validation loss')
                vals.append(value)
        value=sum(vals)/len(vals)
        history.append(dict(epoch=epoch,train_loss=sum(losses)/len(losses),val_loss=value,seconds=time.monotonic()-started))
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if value<best:
            best=value
            torch.save(dict(dit=model.dit.state_dict(),epoch=epoch,seed=args.seed,val_loss=value,
                            representation='direct_normalized_logmel_pixel_unshuffle4',initialization='original pretrained PF',
                            train_count=711,validation_count_used=156),out/'best.pt')
        print(f'PF seed {args.seed} epoch {epoch}: validation={value:.6f}',flush=True)


if __name__=='__main__': main()
