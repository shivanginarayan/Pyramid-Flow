"""Predict a condition from one noisy/denoised normalized Mel pair.

The caller must use the stated IDMT frontend and the selected frozen denoiser.
The model accepts no labels or clean target at inference.
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import torch
from experiment import HERE, BASE, GUIDE, CLASSES, classifier, probabilities, features


def predict(noisy_mel,denoised_mel,model,seed=42,probabilities_only=False):
    if model not in ('flowse','single_scale_pf'):raise ValueError('Unknown denoiser')
    noisy=np.asarray(noisy_mel,dtype=np.float32);den=np.asarray(denoised_mel,dtype=np.float32)
    if noisy.shape!=(128,259) or den.shape!=noisy.shape or not (np.isfinite(noisy).all() and np.isfinite(den).all()):
        raise ValueError('Both inputs must be finite normalized log-Mels of shape (128,259)')
    torch.set_num_threads(4)
    noisy=torch.from_numpy(noisy)[None];den=torch.from_numpy(den)[None]
    net=classifier(GUIDE)
    pn=probabilities(net,noisy);pd=probabilities(net,den)
    x0,x1=features(noisy,den,pn,pd)
    head_name='probability_head' if probabilities_only else 'fusion_head'
    head=joblib.load(HERE/'results'/model/f'{head_name}_seed_{seed}.joblib')
    probs=head.predict_proba(x0 if probabilities_only else x1)[0]
    if tuple(head.classes_)!=(0,1,2):raise ValueError('Unexpected head classes')
    return dict(prediction=CLASSES[int(probs.argmax())],probabilities={label:float(p) for label,p in zip(CLASSES,probs)},
                model=model,split_seed=seed,head=head_name)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('flowse','single_scale_pf'),required=True)
    ap.add_argument('--seed',type=int,choices=(7,42,123),default=42)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--noisy-mel',type=Path);source.add_argument('--waveform',type=Path)
    ap.add_argument('--denoised-mel',type=Path)
    ap.add_argument('--pair-id',type=int,default=0,help='Reproducible FlowSE initialization: seed=60000+pair-id')
    ap.add_argument('--probabilities-only',action='store_true');args=ap.parse_args()
    if args.waveform:
        if args.denoised_mel:ap.error('--denoised-mel is only used with --noisy-mel')
        if not torch.cuda.is_available():raise RuntimeError('Waveform-to-prediction mode requires a CUDA GPU')
        import torchaudio
        sys.path.insert(0,str(BASE/'adaptive_flow_compute'))
        from evaluate_budgets import load_model, predict as denoise
        wav,sr=torchaudio.load(str(args.waveform));wav=wav.float().mean(0,keepdim=True)
        if sr!=44100:wav=torchaudio.functional.resample(wav,sr,44100)
        wav=torch.nn.functional.pad(wav,(0,max(0,132300-wav.shape[-1])))[...,:132300]
        transform=torchaudio.transforms.MelSpectrogram(sample_rate=44100,n_fft=2048,hop_length=512,n_mels=128,power=2)
        stats=json.loads((BASE.parent/'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json').read_text())
        noisy=((torch.log(transform(wav)+1e-6)-stats['global_mean'])/stats['global_std']).squeeze(0)
        device=torch.device('cuda')
        with contextlib.redirect_stdout(sys.stderr),torch.inference_mode():
            net,aux=load_model(args.model,device)
            result=denoise(args.model,net,aux,noisy[None].to(device),args.pair_id,8,device)
        noisy_mel=noisy.numpy();denoised_mel=result.cpu().float().numpy()
    else:
        if not args.denoised_mel:ap.error('--noisy-mel requires --denoised-mel')
        noisy_mel=np.load(args.noisy_mel);denoised_mel=np.load(args.denoised_mel)
    print(json.dumps(predict(noisy_mel,denoised_mel,args.model,args.seed,args.probabilities_only),indent=2))
if __name__=='__main__':main()
