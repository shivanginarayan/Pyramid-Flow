"""Cache frozen IDMT FlowSE on MaFaulDa validation and test mixtures."""
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'adaptive_flow_compute'))
from evaluate_budgets import load_model, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-samples', type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    torch.set_num_threads(4)
    manifest = pd.read_csv(BASE / 'third_dataset_mafaulda/manifest.csv')
    frame = manifest[manifest.role.isin(['validation', 'test'])].copy()
    if args.max_samples:
        frame = frame.iloc[:args.max_samples]
    device = torch.device('cuda')
    model, aux = load_model('flowse', device)
    out = HERE / 'results/mafaulda_flowse_export'
    if args.max_samples:
        out = HERE / 'results/mafaulda_flowse_smoke'
    predictions = out / 'steps_8'
    predictions.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(frame.itertuples(index=False)):
        pair = torch.load(row.tensor_path, map_location='cpu')
        noisy = pair['noisy'][None].to(device)
        clean = pair['clean'].to(device)
        torch.cuda.synchronize(); start = time.perf_counter()
        estimate = predict('flowse', model, aux, noisy, int(row.pair_id), 8, device)
        torch.cuda.synchronize(); elapsed = 1000 * (time.perf_counter() - start)
        if tuple(estimate.shape) != tuple(clean.shape) or not torch.isfinite(estimate).all():
            raise ValueError(f'Invalid output {row.pair_id}')
        dest = predictions / f'{row.pair_id:04d}.npy'
        tmp = dest.with_suffix('.tmp.npy')
        np.save(tmp, estimate.cpu().numpy()); os.replace(tmp, dest)
        rows.append(dict(pair_id=int(row.pair_id), source_id=int(row.source_id), role=row.role,
                         snr_db=float(row.snr_db), noisy_mse=float((noisy[0]-clean).square().mean().item()),
                         denoised_mse=float((estimate-clean).square().mean().item()), inference_ms=elapsed))
        if (index + 1) % 15 == 0 or index + 1 == len(frame):
            print(f'FlowSE: {index+1}/{len(frame)}', flush=True)
    pd.DataFrame(rows).to_csv(out / 'outputs.csv', index=False)
    print(f'Saved {len(rows)} outputs to {out}', flush=True)

if __name__ == '__main__':
    main()
