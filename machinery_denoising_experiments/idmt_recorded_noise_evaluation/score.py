"""Score all six frozen CNN–TCNs on recorded noisy and flow-denoised inputs."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CLASSIFIER = HERE.parent / 'cnn_tcn_classifier'
sys.path.insert(0, str(CLASSIFIER))
sys.path.insert(1, str(HERE.parent / '2d_cnn_classifier'))
from model import StateCNN
from data import CLASSES, metrics


def main():
    torch.set_num_threads(4)
    manifest = pd.read_csv(HERE / 'manifest.csv')
    if len(manifest) != 2021 or manifest.sample_id.duplicated().any(): raise ValueError('Invalid evaluation manifest')
    manifest_hash = hashlib.sha256((HERE / 'manifest.csv').read_bytes()).hexdigest()
    for method in ('pf', 'flowse'):
        provenance = json.loads((HERE / 'outputs' / method / 'provenance.json').read_text())
        if provenance['manifest_sha256'] != manifest_hash or provenance['n'] != len(manifest):
            raise ValueError(f'Output manifest mismatch: {method}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predictions, summaries, conditions, families, recordings, provenance_rows = [], [], [], [], [], []
    for method in ('noisy', 'pf', 'flowse'):
        features = []
        for row in manifest.itertuples():
            path = Path(row.input_path) if method == 'noisy' else HERE / 'outputs' / method / f'{row.sample_id:05d}.npy'
            mel = np.load(path, allow_pickle=False)
            if mel.shape != (128, 259) or not np.isfinite(mel).all(): raise ValueError(f'Invalid Mel: {path}')
            features.append(torch.from_numpy(mel).float())
        features = torch.stack(features).unsqueeze(1)
        for training in ('clean', 'noisy'):
            for seed in (7, 42, 123):
                checkpoint_path = CLASSIFIER / 'runs' / f'{training}_seed{seed}' / 'best.pt'
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                config = checkpoint['config']
                if config['classes'] != list(CLASSES) or config['seed'] != seed or config['train_input'] != training:
                    raise ValueError(f'Classifier provenance mismatch: {checkpoint_path}')
                model = StateCNN().to(device).eval()
                model.load_state_dict(checkpoint['model'], strict=True)
                probabilities = []
                with torch.inference_mode():
                    for start in range(0, len(features), 32):
                        probabilities.extend(model(features[start:start+32].to(device)).softmax(1).cpu().tolist())
                frame = manifest[['sample_id', 'recording', 'engine', 'state', 'noise_condition', 'noise_family']].copy()
                frame['prediction'] = [CLASSES[int(np.argmax(p))] for p in probabilities]
                frame['correct'] = (frame.state == frame.prediction).astype(int)
                for j, label in enumerate(CLASSES): frame[f'p_{label}'] = [p[j] for p in probabilities]
                frame['training'], frame['seed'], frame['method'] = training, seed, method
                predictions.append(frame)
                score, _ = metrics(frame.state.tolist(), frame.prediction.tolist())
                summaries.append(dict(training=training, seed=seed, method=method, **score))
                for key, destination in [('noise_condition', conditions), ('noise_family', families)]:
                    for value, group in frame.groupby(key):
                        group_score, _ = metrics(group.state.tolist(), group.prediction.tolist())
                        destination.append(dict(training=training, seed=seed, method=method, **{key: value}, **group_score))
                # Averaged probabilities summarize each parent recording; they
                # do not create independent motors or remove session confounding.
                for name, group in frame.groupby('recording'):
                    means = group[[f'p_{label}' for label in CLASSES]].mean().to_numpy()
                    label = group.state.iloc[0]
                    pred = CLASSES[int(np.argmax(means))]
                    recordings.append(dict(training=training, seed=seed, method=method,
                                           recording=name, truth=label, prediction=pred,
                                           correct=int(label == pred), clips=len(group),
                                           clip_accuracy=group.correct.mean()))
                provenance_rows.append(dict(method=method, training=training, seed=seed,
                                            checkpoint=str(checkpoint_path), checkpoint_epoch=checkpoint['epoch'],
                                            checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()))
                print(f"{training} seed {seed}, {method}: accuracy={score['accuracy']:.4f}, macro-F1={score['macro_f1']:.4f}", flush=True)
                del model
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    detail = pd.DataFrame(summaries)
    detail.to_csv(out / 'per_seed_summary.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(conditions).to_csv(out / 'by_noise_condition.csv', index=False)
    pd.DataFrame(families).to_csv(out / 'by_noise_family.csv', index=False)
    rec = pd.DataFrame(recordings)
    rec.to_csv(out / 'per_recording.csv', index=False)
    rec.groupby(['training', 'seed', 'method']).agg(recordings=('correct', 'size'),
                recording_accuracy=('correct', 'mean'), mean_recording_clip_accuracy=('clip_accuracy', 'mean')).reset_index().to_csv(out / 'recording_summary.csv', index=False)
    detail['accuracy_pct'] = 100 * detail.accuracy
    summary = detail.groupby(['training', 'method']).agg(seeds=('seed', 'size'),
        accuracy_mean_pct=('accuracy_pct', 'mean'), accuracy_sd_points=('accuracy_pct', 'std'),
        macro_f1_mean=('macro_f1', 'mean'), macro_f1_sd=('macro_f1', 'std')).reset_index()
    summary.to_csv(out / 'seed_summary.csv', index=False)
    gains = []
    for training in ('clean', 'noisy'):
        pivot = detail.loc[detail.training == training].pivot(index='seed', columns='method', values='accuracy_pct')
        for method in ('pf', 'flowse'):
            difference = pivot[method] - pivot['noisy']
            gains.append(dict(training=training, method=method, mean_gain_points=difference.mean(), sd_gain_points=difference.std()))
    pd.DataFrame(gains).to_csv(out / 'paired_gains.csv', index=False)
    (out / 'provenance.json').write_text(json.dumps(dict(manifest_sha256=manifest_hash, classifiers=provenance_rows,
        note='Frozen models; unpaired evaluation, no reconstruction MSE/SNR; correlated clips and same engines.'), indent=2))
    print(summary.to_string(index=False))


if __name__ == '__main__': main()
