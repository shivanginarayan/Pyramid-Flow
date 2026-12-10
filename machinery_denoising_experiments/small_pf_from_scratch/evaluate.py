"""Evaluate saved small PF models on the existing held-out mixtures."""
import argparse
import contextlib
import copy
import json
import os
import statistics
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from model import ARCH, make_model
from experiment_common import MelPairs, pack, unpack, save_test_results
from benchmark_resources import pf_step, upsample_to

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['single', 'pyramid'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-test', type=int, default=0)
    args = p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('Evaluation requires CUDA')
    path = HERE / 'runs' / f'{args.variant}_seed{args.seed}' / 'best.pt'
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['variant'] != args.variant or ckpt['architecture'] != ARCH:
        raise ValueError('Checkpoint architecture or variant mismatch')
    model = make_model(args.variant)
    model.dit.load_state_dict(ckpt['dit'], strict=True)
    device = torch.device('cuda')
    model.dit.to(device).eval()
    model.text_encoder.to(device).eval()
    schedulers = []
    for stage in range(len(model.stages)):
        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(24 if args.variant == 'single' else 8, stage_index=stage, device=device)
        schedulers.append(scheduler)
    dataset = MelPairs('test')
    if args.max_test: dataset = Subset(dataset, range(min(args.max_test, len(dataset))))
    out = HERE / 'results' / f'{args.variant}_seed{args.seed}'
    mel_dir = out / 'norm_mel'
    mel_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    times = []
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16), open(os.devnull, 'w') as sink:
        prompt, mask, pooled = model.get_text_embeddings(['machinery audio'], torch.zeros(1, dtype=torch.bool, device=device), device)
        for i, batch in enumerate(DataLoader(dataset, batch_size=1, shuffle=False)):
            noisy, clean = batch['noisy'].to(device), batch['clean'].to(device)
            if i == 3:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            with contextlib.redirect_stdout(sink):
                packed = pack(noisy).to(dtype=model.dtype)
                if args.variant == 'single':
                    result = pf_step(model, schedulers[0], packed, prompt, mask, pooled)
                else:
                    pyramid = model.get_pyramid_latent(packed, 2)
                    first = pf_step(model, schedulers[0], pyramid[0], prompt, mask, pooled)
                    ends, starts = model.scheduler.end_sigmas, model.scheduler.start_sigmas
                    clean_low = (first - float(ends[0]) * pyramid[0]) / (1 - float(ends[0]))
                    current = float(starts[1]) * pyramid[1] + (1-float(starts[1])) * upsample_to(clean_low, pyramid[1])
                    second = pf_step(model, schedulers[1], current, prompt, mask, pooled)
                    clean_mid = (second - float(ends[1]) * pyramid[1]) / (1-float(ends[1]))
                    current = float(starts[2]) * pyramid[2] + (1-float(starts[2])) * upsample_to(clean_mid, pyramid[2])
                    result = pf_step(model, schedulers[2], current, prompt, mask, pooled)
                denoised = unpack(result).float()
            end.record()
            end.synchronize()
            if 3 <= i < 33: times.append(start.elapsed_time(end))
            if i == 32:
                resource = {'device': torch.cuda.get_device_name(), 'timed_clips': len(times),
                            'warmup_clips': 3, 'mean_ms': statistics.mean(times),
                            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                            'transformer_parameters': sum(p.numel() for p in model.dit.parameters()),
                            'precision': 'float32 weights, bfloat16 autocast',
                            'measurement': 'resident GPU input to output; excludes loading and file I/O'}
                (out / 'resources.json').write_text(json.dumps(resource, indent=2) + '\n')
            if not torch.isfinite(denoised).all(): raise RuntimeError('Nonfinite prediction')
            pair_id = int(batch['pair_id'].item())
            np.save(mel_dir / f'{pair_id:04d}.npy', denoised[0].cpu().numpy())
            rows.append(dict(pair_id=pair_id, state=batch['state'][0], noise_class=batch['noise_class'][0],
                             snr_db=float(batch['snr_db'].item()),
                             noisy_mse=float(((noisy-clean)**2).mean()),
                             denoised_mse=float(((denoised-clean)**2).mean())))
            if (i+1) % 20 == 0: print(f'{args.variant}: {i+1}/{len(dataset)}', flush=True)
    save_test_results(f'small_pf_{args.variant}', rows, out)


if __name__ == '__main__': main()
