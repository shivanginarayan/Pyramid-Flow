"""Wall-clock benchmark from saved noisy WAV file to predicted condition.

Excludes model/checkpoint initialization, queue time, and output file writing.
These are classification timings, not waveform restoration timings.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'adaptive_flow_compute'))
sys.path.insert(0, str(BASE / 'single_scale_flow_comparison'))
sys.path.insert(0, str(BASE / '2d_cnn_classifier'))
from evaluate_budgets import load_model, predict
from experiment_common import MelPairs
from select_budget import features

spec = importlib.util.spec_from_file_location('selector_state_cnn', BASE / '2d_cnn_classifier/model.py')
classifier_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(classifier_module)
StateCNN = classifier_module.StateCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['single_scale_pf','flowse'], required=True)
    parser.add_argument('--count', type=int, default=30)
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    device=torch.device('cuda')
    data=MelPairs('test')
    lookup=pd.read_csv(BASE.parent / 'finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv').set_index('pair_id')
    selected=np.random.RandomState(42).choice(len(data), size=min(args.count,len(data)), replace=False)
    ids=[int(data.rows.iloc[i].pair_id) for i in selected]
    ck=torch.load(BASE/'2d_cnn_classifier/runs/original_clean_seed42_job_49988/best.pt',map_location='cpu')
    net=StateCNN().eval().to(device); net.load_state_dict(ck['model'],strict=True)
    source=HERE/'results'/f'idmt_learned_{args.model}'
    policy=json.loads((source/f'{args.model}_clean_seed42_policy.json').read_text())['selected_policy']
    router=joblib.load(source/f'{args.model}_clean_seed42_router.joblib')
    denoiser,aux=load_model(args.model,device)
    stats=json.loads((BASE.parent/'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json').read_text())
    mel_fn=torchaudio.transforms.MelSpectrogram(sample_rate=44100,n_fft=2048,hop_length=512,n_mels=128,power=2)
    results=[]
    null_output = open(os.devnull, 'w')
    # Selected examples are deterministic but have already been used in prior exploratory work.
    def execute(pair_id, mode):
        torch.cuda.synchronize(); start=time.perf_counter()
        wav,sr=torchaudio.load(str(lookup.loc[pair_id,'noisy_output_path']))
        if sr!=44100: wav=torchaudio.functional.resample(wav,sr,44100)
        wav=wav.float().mean(0,keepdim=True)
        wav=torch.nn.functional.pad(wav,(0,max(0,132300-wav.shape[-1])))[...,:132300]
        mel=((torch.log(mel_fn(wav)+1e-6)-stats['global_mean'])/stats['global_std']).squeeze(0)
        noisy=mel[None].to(device)
        use=(mode=='fixed_denoised')
        if mode in ('noisy','selector'):
            prob=torch.softmax(net(noisy[:,None]),dim=1)[0].cpu().numpy()
            if mode=='selector':
                if policy=='fixed_denoised': use=True
                elif policy=='fixed_noisy': use=False
                elif policy=='learned':
                    entropy=-(prob*np.log(prob+1e-12)).sum()
                    sorted_p=np.sort(prob); margin=sorted_p[-1]-sorted_p[-2]
                    x=np.r_[features(mel),prob,entropy,margin][None]
                    values=router.predict(x)[0]; use=bool(values[1]>values[0])
                else: raise ValueError(f'Unknown policy {policy}')
            pred=int(prob.argmax())
        if use:
            # Local PF model has verbose per-step debug prints; suppress the
            # logging for both models so log-file I/O does not dominate timing.
            with contextlib.redirect_stdout(null_output):
                estimate=predict(args.model,denoiser,aux,noisy,pair_id,8,device)
            pred=int(net(estimate[None,None]).argmax(1).item())
        torch.cuda.synchronize()
        elapsed=1000*(time.perf_counter()-start)
        return pred,use,elapsed,mel
    with torch.inference_mode():
        for mode in ('noisy','fixed_denoised','selector'):
            execute(ids[0],mode)
        for index,pair_id in enumerate(ids):
            modes=('noisy','fixed_denoised','selector')
            modes=modes[index%3:]+modes[:index%3]
            saved=torch.load(data.rows[data.rows.pair_id==pair_id].iloc[0].tensor_path,map_location='cpu')['noisy']
            for mode in modes:
                torch.cuda.reset_peak_memory_stats()
                pred,use,elapsed,mel=execute(pair_id,mode)
                difference=float((mel-saved).abs().max())
                if difference>1e-3: raise ValueError(f'WAV frontend differs for {pair_id}: {difference}')
                results.append(dict(pair_id=pair_id,method=mode,prediction=pred,denoised=use,
                    elapsed_ms=elapsed,frontend_max_abs_difference=difference,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3))
            if (index+1)%10==0 or index+1==len(ids): print(f'{args.model} {index+1}/{len(ids)}',flush=True)
    out=HERE/'results/end_to_end_benchmark'/args.model; out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(results); frame.to_csv(out/'per_sample.csv',index=False)
    summary=frame.groupby('method').agg(n=('pair_id','size'),mean_ms=('elapsed_ms','mean'),
        median_ms=('elapsed_ms','median'),p95_ms=('elapsed_ms',lambda x: x.quantile(.95)),
        denoised_fraction=('denoised','mean'),peak_allocated_gib=('peak_allocated_gib','max')).reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(model=args.model, policy=policy, seed=42, ids=ids,
        input='on-disk noisy WAV',includes=['file reading','resample if needed','CPU mel','normalization',
            'CPU-GPU transfers','classifier','selector CPU features and forest where applicable','denoiser if selected'],
        excludes=['model loading','job queue','output file writing','waveform reconstruction'],
        caveats=['3 second IDMT clips, previously inspected test set','one warm-up per route',
            'mean based on 30 sampled mixtures; on-disk reads may use operating-system cache',
            'all models remain loaded in GPU memory; not deployment-optimized',
            'per-step model stdout suppressed for both models']),indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__': main()
