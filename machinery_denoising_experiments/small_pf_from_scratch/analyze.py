"""Compare both completed runs and evaluate the existing clean-trained CNN."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLASSIFIER = ROOT / 'machinery_denoising_experiments/2d_cnn_classifier'
sys.path.insert(0, str(CLASSIFIER))
from model import StateCNN
from data import CLASSES, metrics

BASE = ROOT / 'machinery_denoising_experiments/single_scale_flow_comparison/results'
CHECKPOINT = CLASSIFIER / 'runs/original_clean_seed42_job_49988/best.pt'


def main():
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if checkpoint['config']['classes'] != list(CLASSES): raise ValueError('Classifier class order mismatch')
    classifier = StateCNN().eval()
    classifier.load_state_dict(checkpoint['model'])
    previous = pd.read_csv(BASE / 'comparison_summary.csv').set_index('method')
    resources = pd.read_csv(BASE / 'resource_benchmark/comparison_summary.csv').set_index('model')
    rows = []
    for variant in ('single', 'pyramid'):
        out = HERE / 'results' / f'{variant}_seed42'
        per = pd.read_csv(out / 'per_sample.csv')
        manifest = pd.read_csv(ROOT / 'finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv')
        ids = set(manifest.loc[manifest['split'] == 'test', 'pair_id'].astype(int))
        if len(per) != 159 or per.pair_id.duplicated().any() or set(per.pair_id) != ids:
            raise ValueError(f'{variant} output does not cover the full held-out set exactly once')
        truth, predicted = [], []
        with torch.inference_mode():
            for item in per.itertuples():
                mel = np.load(out / 'norm_mel' / f'{item.pair_id:04d}.npy')
                if mel.shape != (128, 259) or not np.isfinite(mel).all(): raise ValueError('Invalid output Mel')
                logits = classifier(torch.from_numpy(mel).float()[None, None])
                truth.append(item.state)
                predicted.append(CLASSES[logits.argmax(dim=1).item()])
        score, _ = metrics(truth, predicted)
        resource = json.loads((out / 'resources.json').read_text())
        rows.append(dict(model=f'small_pf_{variant}', n=len(per),
                         denoised_logmel_mse=per.denoised_mse.mean(),
                         samples_improved=int((per.denoised_mse < per.noisy_mse).sum()),
                         clean_trained_cnn_accuracy=score['accuracy'], macro_f1=score['macro_f1'],
                         transformer_parameters=resource['transformer_parameters'],
                         inference_ms=resource['mean_ms'], peak_gpu_gib=resource['peak_allocated_gib']))
        pd.DataFrame({'pair_id': per.pair_id, 'truth': truth, 'prediction': predicted}).to_csv(out / 'cnn_predictions.csv', index=False)
    for method, resource_key in [('three_stage_pf', 'three_stage_pf'), ('single_scale_pf', 'single_scale_pf'), ('flowse_idmt_adapted', 'flowse')]:
        old, res = previous.loc[method], resources.loc[resource_key]
        rows.append(dict(model=method, n=int(old.n), denoised_logmel_mse=old.denoised_mse,
                         samples_improved=int(old.samples_improved), clean_trained_cnn_accuracy=res.clean_trained_cnn_accuracy,
                         macro_f1=None, transformer_parameters=int(res.parameters), inference_ms=res.benchmark_mean_ms_per_clip,
                         peak_gpu_gib=res.peak_cuda_allocated_gib))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / 'results/comparison.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__': main()
