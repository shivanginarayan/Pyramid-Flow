"""Compare reconstruction and fixed-classifier decisions on the same external pairs."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'machinery_denoising_experiments'
STUDY = BASE / 'publication_study'
sys.path.insert(0, str(BASE / '2d_cnn_classifier'))
from model import StateCNN


def model_at(path):
    net = StateCNN()
    net.head = torch.nn.Linear(64, 2)
    net.load_state_dict(torch.load(path, map_location='cpu')['model'], strict=True)
    return net.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['bldc', 'mafaulda'], required=True)
    p.add_argument('--existing-mafaulda-eight-step', action='store_true', help='Analyze the existing cached exploratory 8-step outputs')
    args = p.parse_args()
    if args.existing_mafaulda_eight_step and args.dataset != 'mafaulda':
        p.error('Existing eight-step cache is available only for MaFaulDa')
    torch.set_num_threads(4)
    if args.dataset == 'bldc':
        folder = BASE / 'second_dataset_bldc_external'
        frame = pd.read_csv(folder / 'manifest.csv')
        frame = frame[(frame.motor == 'M2') & frame.condition.isin(['Healthy', 'Propeller'])].copy()
        positive = 'Propeller'
        checkpoints = [('clean', s, folder / f'classification/clean_seed_{s}.pt') for s in (7, 42, 123)]
    else:
        folder = BASE / 'third_dataset_mafaulda'
        frame = pd.read_csv(folder / 'manifest.csv')
        frame = frame[frame.role == 'test'].copy()
        positive = 'misalignment'
        checkpoints = [(m, s, folder / f'classifiers/{m}_seed_{s}.pt') for m in ('clean', 'noisy') for s in (7, 42, 123)]
    if frame.empty or frame.pair_id.duplicated().any():
        raise ValueError('Bad manifest')
    methods = (['single_scale_pf_steps_8', 'flowse_steps_8'] if args.existing_mafaulda_eight_step else
               ['three_stage_pf_steps_8', 'single_scale_pf_steps_24', 'flowse_steps_24'])
    data = {k: [] for k in ['clean', 'noisy'] + methods}
    reconstruction = []
    for row in frame.itertuples(index=False):
        pair = torch.load(row.tensor_path, map_location='cpu')
        clean = pair['clean'].float().numpy()
        noisy = pair['noisy'].float().numpy()
        inputs = {'clean': clean, 'noisy': noisy}
        for method in methods:
            if args.existing_mafaulda_eight_step:
                cached = (folder / 'predictions/steps_8' if method.startswith('single') else
                          BASE / 'selective_denoising/results/mafaulda_flowse_export/steps_8')
                path = cached / f'{int(row.pair_id):04d}.npy'
            else:
                path = STUDY / 'results' / args.dataset / method / 'predictions' / f'{int(row.pair_id):04d}.npy'
            inputs[method] = np.load(path)
        for key, value in inputs.items():
            if value.shape != (128, 259) or not np.isfinite(value).all():
                raise ValueError(f'Invalid input {key}, pair {row.pair_id}')
            data[key].append(torch.from_numpy(value.copy()).float())
            reconstruction.append(dict(pair_id=int(row.pair_id), source_id=int(row.source_id), condition=row.condition,
                snr_db=float(row.snr_db), method=key, mse=float(np.mean((value-clean)**2))))
    y = (frame.condition.to_numpy() == positive).astype(int)
    results, decisions = [], []
    for mode, seed, checkpoint in checkpoints:
        net = model_at(checkpoint)
        probs = {}
        with torch.inference_mode():
            for method, examples in data.items():
                x = torch.stack(examples)[:, None]
                probs[method] = torch.cat([net(chunk).softmax(1)[:, 1] for chunk in x.split(16)]).numpy()
        # Fixed 50/50 probability average, no choice or threshold fit on the test set.
        for method in methods:
            probs['average_noisy_' + method] = (probs['noisy'] + probs[method]) / 2
        for method, score in probs.items():
            pred = (score >= .5).astype(int)
            tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
            tp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
            results.append(dict(detector_training=mode, seed=seed, method=method, n=len(y),
                source_recordings=frame.source_id.nunique(), accuracy=accuracy_score(y,pred),
                balanced_accuracy=balanced_accuracy_score(y,pred), macro_f1=f1_score(y,pred,average='macro',zero_division=0),
                auroc=roc_auc_score(y,score) if len(np.unique(y)) == 2 else np.nan,
                fault_recall=tp/(tp+fn) if tp+fn else np.nan, false_alarm_rate=fp/(tn+fp) if tn+fp else np.nan,
                tn=tn,fp=fp,fn=fn,tp=tp))
            for row, truth, value, prediction in zip(frame.itertuples(index=False), y, score, pred):
                decisions.append(dict(detector_training=mode, seed=seed, method=method, pair_id=int(row.pair_id),
                    source_id=int(row.source_id), snr_db=float(row.snr_db), label=int(truth), score=float(value), prediction=int(prediction)))
    out = STUDY / 'results' / args.dataset / ('analysis_existing_eight_step' if args.existing_mafaulda_eight_step else 'analysis')
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reconstruction).to_csv(out / 'reconstruction_per_mixture.csv', index=False)
    pd.DataFrame(results).to_csv(out / 'classification_summary.csv', index=False)
    pd.DataFrame(decisions).to_csv(out / 'decisions.csv', index=False)
    print(pd.DataFrame(results).to_string(index=False))

if __name__ == '__main__':
    main()
