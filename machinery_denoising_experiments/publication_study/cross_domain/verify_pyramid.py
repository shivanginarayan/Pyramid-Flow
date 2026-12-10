"""Fail closed if the new pyramid sampler differs from saved IDMT outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / 'machinery_denoising_experiments/publication_study'
new = STUDY / 'results/idmt_check/three_stage_pf_steps_8'
metrics = pd.read_csv(new / 'metrics.csv')
reference = pd.read_csv(ROOT / 'eval_idmt_directmel/test_results.csv')
merged = metrics.merge(reference, on='pair_id', validate='one_to_one')
if len(merged) != 10:
    raise RuntimeError('Expected ten matched saved reference predictions')
errors = []
for row in merged.itertuples(index=False):
    old = torch.load(ROOT / f'eval_idmt_directmel/pair_{int(row.pair_id):06d}_prediction.pt', map_location='cpu')['predicted_mel'].float().numpy()
    pred = np.load(new / 'predictions' / f'{int(row.pair_id):04d}.npy')
    errors.append(float(np.max(np.abs(old - pred))))
if max(errors) > 0.02 or (merged.denoised_mse - merged.predicted_mse).abs().max() > 0.002:
    raise RuntimeError(f'Pyramid reproduction mismatch: max element error {max(errors)}, max MSE error {(merged.denoised_mse - merged.predicted_mse).abs().max()}')
print(f'Pyramid verified on 10 IDMT samples; max element error={max(errors):.6g}, max MSE error={(merged.denoised_mse-merged.predicted_mse).abs().max():.6g}')
