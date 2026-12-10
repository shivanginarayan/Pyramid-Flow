"""Export IDMT-trained models on common external pairs; never fit on test data."""
import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'machinery_denoising_experiments'
STUDY = BASE / 'publication_study'
sys.path.insert(0, str(BASE / 'adaptive_flow_compute'))
sys.path.insert(0, str(BASE / 'single_scale_flow_comparison'))
from evaluate_budgets import load_model, predict
from experiment_common import pack, unpack


def load_pyramid(device):
    from pyramid_dit import PyramidDiTForAudioGeneration
    model = PyramidDiTForAudioGeneration(model_path=str(ROOT / 'pyramid_flow_model'),
        model_dtype='bf16', model_name='pyramid_flux', use_gradient_checkpointing=False,
        load_text_encoder=True, use_video_encoder=False, use_temporal_causal=True,
        sample_ratios=[1, 1, 1], stages=[1, 2, 4])
    ckpt = torch.load(ROOT / 'audio_checkpoints_idmt_directmel_full/best.pt', map_location='cpu')
    model.dit.load_state_dict(ckpt['dit'], strict=True)
    model.dit.to(device).eval()
    model.text_encoder.to(device).eval()
    with torch.inference_mode():
        prompt = model.get_text_embeddings(['machinery audio'], torch.zeros(1, dtype=torch.bool, device=device), device)
    return model, prompt


@torch.inference_mode()
def pyramid_predict(model, prompt, noisy, steps, device):
    pyramid = model.get_pyramid_latent(pack(noisy).to(dtype=model.dtype), 2)
    schedulers = []
    for stage in range(3):
        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(steps, stage_index=stage, device=device)
        schedulers.append(scheduler)
    current = None
    for stage, (source, scheduler) in enumerate(zip(pyramid, schedulers)):
        if stage == 0:
            current = source.clone()
        else:
            b, c, t, h, w = current.shape
            current = F.interpolate(current.permute(0, 2, 1, 3, 4).reshape(b*t, c, h, w),
                                    size=source.shape[-2:], mode='nearest')
            current = current.reshape(b, t, c, *source.shape[-2:]).permute(0, 2, 1, 3, 4)
            sigma = float(model.scheduler.start_sigmas[stage])
            current = sigma * source + (1 - sigma) * current
        for timestep in scheduler.timesteps:
            velocity = model.dit(sample=[[current]], timestep_ratio=timestep.reshape(1).to(device=device, dtype=model.dtype),
                encoder_hidden_states=prompt[0], encoder_attention_mask=prompt[1], pooled_projections=prompt[2])[0]
            current = scheduler.step(velocity, timestep, current).prev_sample
        if stage < 2:
            sigma = float(model.scheduler.end_sigmas[stage])
            current = (current - sigma * source) / (1 - sigma)
    return unpack(current.float())[0].float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['bldc', 'mafaulda', 'idmt_check'], required=True)
    p.add_argument('--model', choices=['three_stage_pf', 'single_scale_pf', 'flowse'], required=True)
    p.add_argument('--steps', type=int, default=8, help='Per stage for pyramid; total steps for single-scale models')
    p.add_argument('--max-samples', type=int, default=0)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    if args.steps < 1:
        raise ValueError('steps must be positive')
    torch.set_num_threads(4)
    if args.dataset == 'bldc':
        frame = pd.read_csv(BASE / 'second_dataset_bldc_external/manifest.csv')
        frame = frame[(frame.motor == 'M2') & frame.condition.isin(['Healthy', 'Propeller'])]
    elif args.dataset == 'mafaulda':
        frame = pd.read_csv(BASE / 'third_dataset_mafaulda/manifest.csv')
        frame = frame[frame.role.isin(['validation', 'test'])]
    else:
        frame = pd.read_csv(ROOT / 'finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv')
        frame = frame[frame.split == 'test'].head(10)
    if args.max_samples:
        frame = frame.head(args.max_samples)
    if frame.empty or frame.pair_id.duplicated().any():
        raise ValueError('Missing or duplicate selected pair IDs')
    device = torch.device('cuda')
    model, aux = load_pyramid(device) if args.model == 'three_stage_pf' else load_model(args.model, device)
    suffix = f'{args.model}_steps_{args.steps}' + ('_smoke' if args.max_samples else '')
    dest = STUDY / 'results' / args.dataset / suffix
    (dest / 'predictions').mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(frame.itertuples(index=False)):
        obj = torch.load(row.tensor_path, map_location='cpu')
        noisy = obj['noisy'].float()[None].to(device)
        clean = obj['clean'].float().to(device)
        torch.cuda.synchronize(); start = time.perf_counter()
        output = pyramid_predict(model, aux, noisy, args.steps, device) if args.model == 'three_stage_pf' else predict(args.model, model, aux, noisy, int(row.pair_id), args.steps, device)
        torch.cuda.synchronize(); elapsed = 1000 * (time.perf_counter() - start)
        if output.shape != clean.shape or not torch.isfinite(output).all():
            raise ValueError(f'Invalid prediction for {row.pair_id}')
        path = dest / 'predictions' / f'{int(row.pair_id):04d}.npy'
        tmp = path.with_suffix('.tmp.npy'); np.save(tmp, output.cpu().numpy()); os.replace(tmp, path)
        records.append(dict(pair_id=int(row.pair_id), noisy_mse=float((noisy[0]-clean).square().mean()),
                            denoised_mse=float((output-clean).square().mean()), inference_ms=elapsed))
        if (i + 1) % 10 == 0 or i + 1 == len(frame):
            print(f'{args.dataset} {args.model}: {i+1}/{len(frame)}', flush=True)
    tmp = dest / 'metrics.tmp.csv'
    pd.DataFrame(records).to_csv(tmp, index=False); os.replace(tmp, dest / 'metrics.csv')

if __name__ == '__main__':
    main()
