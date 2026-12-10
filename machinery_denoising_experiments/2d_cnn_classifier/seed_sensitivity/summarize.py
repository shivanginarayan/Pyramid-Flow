"""Summarize complete 7/42/123 one-variant runs against the 711-pair classifier."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
CLASSIFIER = HERE.parent
SEEDS = (7, 42, 123)
REFERENCE = CLASSIFIER / 'runs/noisy_seed42_job_49995/all_existing_methods'


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_identity(path):
    rows = read_csv(path)
    methods = {row['method'] for row in rows}
    result = {}
    for method in methods:
        selected = [row for row in rows if row['method'] == method]
        identity = {int(row['pair_id']): row['truth'] for row in selected}
        if len(selected) != 159 or len(identity) != 159:
            raise ValueError(f'Expected 159 unique test pairs for {method}: {path}')
        result[method] = identity
    return result


def main():
    reference = {row['method']: row for row in read_csv(REFERENCE / 'summary.csv')}
    reference_identity = test_identity(REFERENCE / 'predictions.csv')
    per_seed = []
    for seed in SEEDS:
        matches = list(HERE.glob(f'seed_{seed}_job_*/all_existing_methods/summary.csv'))
        if len(matches) != 1:
            raise ValueError(f'Expected one complete run for seed {seed}, found {len(matches)}')
        summary_path = matches[0]
        run = summary_path.parent.parent
        config = json.loads((run / 'config.json').read_text())
        selected = read_csv(run / 'dataset_manifest.csv')
        if config['seed'] != seed or config['train_input'] != 'noisy_one_per_source':
            raise ValueError(f'Wrong training protocol: {run}')
        if len(selected) != 302 or len({row['clean_source_path'] for row in selected}) != 302:
            raise ValueError(f'Expected one variant for each of 302 train/validation sources: {run}')
        if (sum(row['split'] == 'train' for row in selected),
                sum(row['split'] == 'val' for row in selected)) != (248, 54):
            raise ValueError(f'Wrong train/validation source counts: {run}')
        identity = test_identity(summary_path.parent / 'predictions.csv')
        if identity != reference_identity:
            raise ValueError(f'Test identities or method coverage differ from 711-pair reference: {run}')
        rows = read_csv(summary_path)
        if {row['method'] for row in rows} != set(reference):
            raise ValueError(f'Incomplete method set: {summary_path}')
        for row in rows:
            if int(row['n']) != 159:
                raise ValueError(f'Incomplete test set for {row["method"]}: {run}')
            per_seed.append(dict(seed=seed, run=str(run), method=row['method'],
                                 accuracy=float(row['accuracy']),
                                 macro_f1=float(row['macro_f1']),
                                 balanced_accuracy=float(row['balanced_accuracy'])))

    write_csv(HERE / 'per_seed.csv', per_seed)
    aggregate = []
    for method in reference:
        rows = [row for row in per_seed if row['method'] == method]
        accuracies = [row['accuracy'] for row in rows]
        f1s = [row['macro_f1'] for row in rows]
        reference_accuracy = float(reference[method]['accuracy'])
        aggregate.append(dict(method=method, seeds='7,42,123', test_pairs=159,
                              mean_accuracy=mean(accuracies), sd_accuracy=stdev(accuracies),
                              min_accuracy=min(accuracies), max_accuracy=max(accuracies),
                              mean_macro_f1=mean(f1s), sd_macro_f1=stdev(f1s),
                              reference_711_accuracy=reference_accuracy,
                              mean_minus_reference_accuracy=mean(accuracies) - reference_accuracy))
    write_csv(HERE / 'aggregate.csv', aggregate)
    for row in aggregate:
        print(f'{row["method"]}: accuracy {row["mean_accuracy"]:.4f} ± {row["sd_accuracy"]:.4f}; '
              f'711-pair reference {row["reference_711_accuracy"]:.4f}')
    print(f'Wrote {HERE / "per_seed.csv"} and {HERE / "aggregate.csv"}')


if __name__ == '__main__':
    main()
