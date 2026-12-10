"""Run the saved raw/FlowSE agreement pipeline without a clean reference."""
import argparse
import contextlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import torch
from pipeline import HERE,BASE,CLASSES,CNN_CHECKPOINT,cnn_module,score


def decide(noisy,den,detector,steps=24,split_seed=42):
    if detector not in ('mel_cosine_1nn','supervised_clean_cnn'):raise ValueError('Unknown detector')
    raw=np.asarray(noisy,dtype=np.float32);enh=np.asarray(den,dtype=np.float32)
    if raw.shape!=(128,259) or enh.shape!=raw.shape or not (np.isfinite(raw).all() and np.isfinite(enh).all()):
        raise ValueError('Expected finite normalized log-Mel arrays [128,259]')
    root=HERE/'results'/f'flowse_{steps}_seed_{split_seed}'
    doc=json.loads((root/'policy.json').read_text())
    settings=next(x for x in doc['detectors'] if x['detector']==detector)
    reference=joblib.load(root/'normal_reference.joblib')
    ck=torch.load(CNN_CHECKPOINT,map_location='cpu')
    if tuple(ck['config']['classes'])!=CLASSES:raise ValueError('Classifier label order differs')
    net=cnn_module.StateCNN().eval();net.load_state_dict(ck['model'],strict=True)
    raw_score=float(score(detector,raw[None],reference,net)[0]);den_score=float(score(detector,enh[None],reference,net)[0])
    raw_alarm=raw_score>settings['raw_threshold'];den_alarm=den_score>settings['den_threshold']
    decision='review' if raw_alarm!=den_alarm else ('anomaly' if den_alarm else 'normal')
    return dict(decision=decision,detector=detector,noisy_score=raw_score,denoised_score=den_score,
        noisy_alarm=raw_alarm,denoised_alarm=den_alarm,raw_threshold=settings['raw_threshold'],
        denoised_threshold=settings['den_threshold'],notice='Research pilot: agreement can be wrong; no safety guarantee.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--detector',choices=('mel_cosine_1nn','supervised_clean_cnn'),default='mel_cosine_1nn')
    ap.add_argument('--steps',type=int,choices=(8,24),default=24);ap.add_argument('--split-seed',type=int,default=42)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--waveform',type=Path);group.add_argument('--noisy-mel',type=Path)
    ap.add_argument('--denoised-mel',type=Path);ap.add_argument('--pair-id',type=int,default=0,
                    help='FlowSE initial Gaussian seed is 60000 plus this ID')
    args=ap.parse_args();torch.set_num_threads(4)
    if args.waveform:
        if args.denoised_mel:ap.error('--denoised-mel requires --noisy-mel')
        if not torch.cuda.is_available():raise RuntimeError('Waveform inference requires a CUDA GPU')
        import torchaudio
        sys.path.insert(0,str(BASE/'adaptive_flow_compute'))
        from evaluate_budgets import load_model,predict
        audio,sr=torchaudio.load(str(args.waveform));audio=audio.float().mean(0,keepdim=True)
        if sr!=44100:audio=torchaudio.functional.resample(audio,sr,44100)
        audio=torch.nn.functional.pad(audio,(0,max(0,132300-audio.shape[-1])))[...,:132300]
        transform=torchaudio.transforms.MelSpectrogram(sample_rate=44100,n_fft=2048,hop_length=512,n_mels=128,power=2)
        stats=json.loads((BASE.parent/'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json').read_text())
        mel=((torch.log(transform(audio)+1e-6)-stats['global_mean'])/stats['global_std']).squeeze(0)
        device=torch.device('cuda')
        with contextlib.redirect_stdout(sys.stderr),torch.inference_mode():
            model,aux=load_model('flowse',device)
            output=predict('flowse',model,aux,mel[None].to(device),args.pair_id,args.steps,device)
        noisy=mel.numpy();denoised=output.cpu().numpy()
    else:
        if not args.denoised_mel:ap.error('--noisy-mel requires --denoised-mel')
        noisy=np.load(args.noisy_mel);denoised=np.load(args.denoised_mel)
    print(json.dumps(decide(noisy,denoised,args.detector,args.steps,args.split_seed),indent=2))
if __name__=='__main__':main()
