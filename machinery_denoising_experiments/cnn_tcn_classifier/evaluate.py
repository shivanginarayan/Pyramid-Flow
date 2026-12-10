"""Evaluate the frozen CNN–TCN on clean, noisy and existing flow outputs."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(1, str(HERE.parent / '2d_cnn_classifier'))
from model import StateCNN
from data import CLASSES, load_records, metrics, manifest_signature, PAIR_MANIFEST, MEL_MANIFEST


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=HERE / 'runs/clean_seed42')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'results/clean_seed42')
    parser.add_argument('--methods', nargs='+', choices=['clean', 'noisy', 'flowse',
                        'original_pyramid_pf', 'original_single_pf', 'small_single_pf', 'small_pyramid_pf'])
    args = parser.parse_args()
    records = [r for r in load_records() if r['split'] == 'test']
    checkpoint = torch.load(args.run_dir / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['config']['classes'] != list(CLASSES) or checkpoint['config']['manifest_sha256'] != manifest_signature(PAIR_MANIFEST, MEL_MANIFEST):
        raise ValueError('Classifier checkpoint or dataset manifest mismatch')
    model = StateCNN().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    experiments = HERE.parent
    paths = {
        'small_single_pf': experiments / 'small_pf_from_scratch/results/single_seed42',
        'small_pyramid_pf': experiments / 'small_pf_from_scratch/results/pyramid_seed42',
        'flowse': experiments / 'single_scale_flow_comparison/results/flowse/steps_24',
        'original_single_pf': experiments / 'single_scale_flow_comparison/results/single_scale_pf/steps_24',
    }
    ids = {r['pair_id'] for r in records}
    methods = args.methods or ['clean', 'noisy', *paths, 'original_pyramid_pf']
    for name, path in paths.items():
        if name not in methods:
            continue
        frame = pd.read_csv(path / 'per_sample.csv')
        if frame.pair_id.duplicated().any() or set(frame.pair_id.astype(int)) != ids:
            raise ValueError(f'{name} does not match the held-out test IDs')
    predictions, summary = [], []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    torch.set_num_threads(2)
    with torch.inference_mode():
        for method in methods:
            features, labels = [], []
            for r in records:
                if method in ('clean', 'noisy'):
                    mel = torch.load(r['tensor_path'], map_location='cpu', weights_only=True)[method]
                elif method == 'original_pyramid_pf':
                    path = HERE.parent / '2d_cnn_classifier/pf_predictions' / f'pair_{r["pair_id"]:06d}_prediction.pt'
                    obj = torch.load(path, map_location='cpu', weights_only=True)
                    if int(obj['pair_id']) != r['pair_id'] or obj['state'] != r['state']:
                        raise ValueError(f'PF prediction metadata mismatch: {path}')
                    mel = obj['predicted_mel']
                else:
                    mel = np.load(paths[method] / 'norm_mel' / f'{r["pair_id"]:04d}.npy', allow_pickle=False)
                mel = torch.as_tensor(mel).float()
                if mel.shape != (128, 259) or not torch.isfinite(mel).all():
                    raise ValueError(f'Invalid input for {method}, pair {r["pair_id"]}')
                features.append(mel)
                labels.append(r['state'])
            yhat = []
            for offset in range(0, len(features), 32):
                logits = model(torch.stack(features[offset:offset+32]).unsqueeze(1).to(device))
                yhat.extend(CLASSES[i] for i in logits.argmax(1).cpu().tolist())
            score, confusion = metrics(labels, yhat)
            summary.append(dict(method=method, **score))
            for r, pred in zip(records, yhat):
                predictions.append(dict(method=method, pair_id=r['pair_id'], truth=r['state'],
                                        prediction=pred, correct=int(pred == r['state'])))
            print(f"{method}: accuracy={score['accuracy']:.4f}, macro-F1={score['macro_f1']:.4f}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(args.output_dir / 'summary.csv', index=False)
    pd.DataFrame(predictions).to_csv(args.output_dir / 'predictions.csv', index=False)
    (args.output_dir / 'provenance.json').write_text(json.dumps(dict(checkpoint=str(args.run_dir / 'best.pt'),
        checkpoint_epoch=checkpoint['epoch'], seed=checkpoint['config']['seed'], n=len(records),
        train_input=checkpoint['config']['train_input'], methods=methods,
        note='Same frozen classifier for all methods; mixture-level results contain repeated clean sources.'), indent=2))


if __name__ == '__main__': main()
