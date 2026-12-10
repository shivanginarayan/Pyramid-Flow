"""Summarize the fixed CNN–TCN protocol over three classifier seeds."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = (7, 42, 123)
METHODS = ('clean', 'noisy', 'original_pyramid_pf', 'flowse')


def main():
    rows, histories = [], []
    expected_ids = None
    expected_manifests = None
    for training in ('clean', 'noisy'):
        for seed in SEEDS:
            folder = HERE / 'results' / f'{training}_seed{seed}'
            config = json.loads((HERE / 'runs' / f'{training}_seed{seed}' / 'config.json').read_text())
            if config['seed'] != seed or config['train_input'] != training:
                raise ValueError(f'Wrong training provenance in {folder}')
            if expected_manifests is None: expected_manifests = config['manifest_sha256']
            if config['manifest_sha256'] != expected_manifests:
                raise ValueError('Dataset manifests differ between runs')
            history = pd.read_csv(HERE / 'runs' / f'{training}_seed{seed}' / 'training_history.csv')
            histories.append(dict(training=training, seed=seed, completed_epochs=int(history.epoch.max()),
                                  train_count=config['train_count'], validation_count=config['validation_count']))
            frame = pd.read_csv(folder / 'summary.csv').set_index('method')
            preds = pd.read_csv(folder / 'predictions.csv')
            for method in METHODS:
                subset = preds.loc[preds.method == method]
                identities = subset.set_index('pair_id')['truth'].to_dict()
                if len(subset) != 159 or subset.pair_id.duplicated().any():
                    raise ValueError(f'Incomplete test set: {folder}, {method}')
                if expected_ids is None: expected_ids = identities
                if identities != expected_ids: raise ValueError('Test identities or labels differ')
                score = frame.loc[method]
                if int(score['n']) != 159: raise ValueError('Unexpected test count')
                rows.append(dict(training=training, seed=seed, method=method,
                                 accuracy_pct=100 * score['accuracy'], macro_f1=score['macro_f1'],
                                 balanced_accuracy_pct=100 * score['balanced_accuracy']))
    detail = pd.DataFrame(rows)
    grouped = detail.groupby(['training', 'method'], sort=False)
    summary = grouped.agg(seeds=('seed', 'count'), accuracy_mean_pct=('accuracy_pct', 'mean'),
                          accuracy_sd_points=('accuracy_pct', 'std'), macro_f1_mean=('macro_f1', 'mean'),
                          macro_f1_sd=('macro_f1', 'std')).reset_index()
    paired = []
    for training in ('clean', 'noisy'):
        pivot = detail.loc[detail.training == training].pivot(index='seed', columns='method', values='accuracy_pct')
        for method in ('original_pyramid_pf', 'flowse'):
            gain = pivot[method] - pivot['noisy']
            paired.append(dict(training=training, method=method, mean_gain_points=gain.mean(),
                               sd_gain_points=gain.std(ddof=1)))
    detail.to_csv(HERE / 'results/seed_results.csv', index=False)
    summary.to_csv(HERE / 'results/seed_summary.csv', index=False)
    pd.DataFrame(histories).to_csv(HERE / 'results/seed_training_metadata.csv', index=False)
    pd.DataFrame(paired).to_csv(HERE / 'results/seed_paired_gains.csv', index=False)
    print(summary.to_string(index=False))
    print('SD is sample SD across classifier seeds; denoiser checkpoints and test mixtures are fixed.')


if __name__ == '__main__': main()
