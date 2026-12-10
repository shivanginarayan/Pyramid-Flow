"""Train a fixed condition classifier and evaluate existing denoising outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

from data import (HERE, REPO, PAIR_MANIFEST, FULL_PAIR_MANIFEST, MEL_MANIFEST, ORIGINAL_CLEAN_MANIFEST,
                  NORM_STATS, CLASSES, canon, load_records, load_original_clean_records,
                  select_one_noisy_per_source, file_sha256, manifest_signature, metrics, read_csv, indexed,
                  resolve, write_csv, dump_json)


def load_pair(record):
    import torch
    obj = torch.load(record['tensor_path'], map_location='cpu', weights_only=True)
    if int(obj['pair_id']) != record['pair_id'] or canon(obj['state']) != record['state']:
        raise ValueError(f'Tensor metadata mismatch: {record["tensor_path"]}')
    return obj


def checked_mel(value):
    import torch
    value = torch.as_tensor(value).detach().cpu().float()
    if tuple(value.shape) != (128, 259) or not torch.isfinite(value).all():
        raise ValueError(f'Expected finite normalized Mel [128,259], got {tuple(value.shape)}')
    return value


def device_for(name):
    import torch
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


def dataset(records, condition, split='data'):
    import torch
    from torch.utils.data import TensorDataset
    started = time.perf_counter()
    print(f'Loading {split}: {len(records)} existing {condition} Mel tensors...', flush=True)
    features = []
    for i, record in enumerate(records, 1):
        features.append(checked_mel(load_pair(record)[condition]))
        if i == 1 or i % 100 == 0 or i == len(records):
            print(f'  {split}: {i}/{len(records)} loaded ({time.perf_counter() - started:.1f}s)', flush=True)
    features = torch.stack(features).unsqueeze(1)
    labels = torch.tensor([CLASSES.index(r['state']) for r in records])
    return TensorDataset(features, labels)


def waveform_dataset(records, stats_path, path_key, split='data'):
    """Apply the exact TorchAudio log-Mel frontend used for the PF pair tensors."""
    import torch
    import torchaudio
    from torch.utils.data import TensorDataset
    stats = json.loads(Path(stats_path).read_text())
    if (stats['sample_rate'], stats['n_fft'], stats['hop_length'], stats['n_mels'],
            stats['power'], stats['log_epsilon']) != (44100, 2048, 512, 128, 2.0, 1e-6):
        raise ValueError('Unexpected PF Mel normalization/frontend settings')
    mean, std = float(stats['global_mean']), float(stats['global_std'])
    if std <= 0:
        raise ValueError('Invalid PF normalization standard deviation')
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=44100, n_fft=2048, hop_length=512, n_mels=128, power=2.0)
    started = time.perf_counter()
    print(f'Loading {split}: {len(records)} distinct source clips from existing {path_key} WAVs...', flush=True)
    features = []
    for i, record in enumerate(records, 1):
        waveform, sample_rate = torchaudio.load(record[path_key])
        if sample_rate != 44100 or tuple(waveform.shape) != (1, 132300):
            raise ValueError(f'Expected mono 3-second 44.1 kHz WAV: {record[path_key]}')
        mel = ((torch.log(transform(waveform) + 1e-6) - mean) / std).squeeze(0)
        features.append(checked_mel(mel))
        if i == 1 or i % 100 == 0 or i == len(records):
            print(f'  {split}: {i}/{len(records)} loaded ({time.perf_counter() - started:.1f}s)', flush=True)
    labels = torch.tensor([CLASSES.index(r['state']) for r in records])
    return TensorDataset(torch.stack(features).unsqueeze(1), labels)


def original_clean_dataset(records, stats_path, split='data'):
    return waveform_dataset(records, stats_path, 'path', split)


def train(args, records):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from model import StateCNN

    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'best.pt').exists() or (out / 'training_history.csv').exists():
        raise FileExistsError(f'Existing run in {out}; choose a new --run-dir')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = device_for(args.device)
    print(f'Training device: {device}; CPU threads: {torch.get_num_threads()}', flush=True)
    if device.type == 'cpu':
        print('Training on CPU. For GPU training, run inside a GPU allocation with --device cuda.', flush=True)
    if args.train_input == 'clean':
        original = load_original_clean_records(args.clean_manifest, records, args.pair_manifest)
        train_rows = [r for r in original if r['split'] == 'train']
        val_rows = [r for r in original if r['split'] == 'val']
        train_data = original_clean_dataset(train_rows, args.norm_stats, 'train')
        val_data = original_clean_dataset(val_rows, args.norm_stats, 'validation')
        training_source = 'one_original_idmt_clean_clip_per_recording'
    elif args.train_input == 'noisy_one_per_source':
        original = load_original_clean_records(args.clean_manifest, records, args.pair_manifest)
        selected = select_one_noisy_per_source(args.full_pair_manifest, original, args.seed)
        train_rows = [r for r in selected if r['split'] == 'train']
        val_rows = [r for r in selected if r['split'] == 'val']
        train_data = waveform_dataset(train_rows, args.norm_stats, 'noisy_path', 'train')
        val_data = waveform_dataset(val_rows, args.norm_stats, 'noisy_path', 'validation')
        training_source = 'one_existing_noisy_variant_per_original_idmt_clip'
    else:
        train_rows = [r for r in records if r['split'] == 'train']
        val_rows = [r for r in records if r['split'] == 'val']
        train_data = dataset(train_rows, 'noisy', 'train')
        val_data = dataset(val_rows, 'noisy', 'validation')
        training_source = 'existing_noisy_idmt_datasec_pairs'
    tr = DataLoader(train_data, batch_size=args.batch_size,
                    shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    va = DataLoader(val_data, batch_size=args.batch_size)
    model = StateCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(classes=list(CLASSES), manifest_sha256=manifest_signature(args.pair_manifest, args.mel_manifest),
                  torch_version=str(torch.__version__), resolved_device=str(device),
                  selection='validation macro-F1, then lower validation cross-entropy',
                  training_source=training_source,
                  train_count=len(train_rows), validation_count=len(val_rows))
    if args.train_input in ('clean', 'noisy_one_per_source'):
        config['original_clean_manifest_sha256'] = file_sha256(args.clean_manifest)
        config['normalization_stats_sha256'] = file_sha256(args.norm_stats)
    if args.train_input == 'noisy_one_per_source':
        config['full_pair_manifest_sha256'] = file_sha256(args.full_pair_manifest)
        config['selected_snr_counts'] = dict(Counter(r['snr_db'] for r in train_rows + val_rows))
    dump_json(out / 'config.json', config)
    write_csv(out / 'dataset_manifest.csv', train_rows + val_rows)
    best, bad, history = (-1.0, float('-inf')), 0, []
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        print(f'Epoch {epoch}/{args.epochs}: training {len(tr)} batches', flush=True)
        model.train()
        total = 0.0
        for batch_index, (x, y) in enumerate(tr, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            if batch_index == 1 or batch_index % 10 == 0 or batch_index == len(tr):
                print(f'  batch {batch_index}/{len(tr)}: loss={loss.item():.5f} '
                      f'elapsed={time.perf_counter() - started:.1f}s', flush=True)
        print(f'Epoch {epoch}: validating {len(va)} batches', flush=True)
        model.eval()
        truth, predictions, val_loss = [], [], 0.0
        with torch.inference_mode():
            for x, y in va:
                logits = model(x.to(device))
                loss = criterion(logits, y.to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite validation loss')
                val_loss += loss.item() * len(y)
                truth.extend(CLASSES[i] for i in y.tolist())
                predictions.extend(CLASSES[i] for i in logits.argmax(1).cpu().tolist())
        val_loss /= len(val_rows)
        score, _ = metrics(truth, predictions)
        history.append(dict(epoch=epoch, train_loss=total / len(train_rows), val_loss=val_loss,
                            val_macro_f1=score['macro_f1'], val_balanced_accuracy=score['balanced_accuracy'],
                            seconds=time.perf_counter() - started))
        write_csv(out / 'training_history.csv', history)
        candidate = (score['macro_f1'], -val_loss)
        if candidate > best:
            best, bad = candidate, 0
            torch.save(dict(model=model.state_dict(), epoch=epoch, config=config,
                            validation_metrics=score), out / 'best.pt')
        else:
            bad += 1
        print(f'Epoch {epoch}: train loss={total / len(train_rows):.5f}, '
              f'val macro-F1={score["macro_f1"]:.4f}, val loss={val_loss:.5f}, '
              f'elapsed={time.perf_counter() - started:.1f}s', flush=True)
        if bad >= args.patience:
            break
    print(f'Saved validation-selected classifier: {out / "best.pt"}')


def baseline_features(csv_path, test):
    """Resolve identity using pair_id or exact noisy path; legacy sample_id is checked."""
    import numpy as np
    rows = read_csv(csv_path)
    if not rows:
        raise ValueError(f'Empty baseline CSV: {csv_path}')
    by_id = {r['pair_id']: r for r in test}
    by_noisy = {str(Path(r['noisy_path']).resolve()): r['pair_id'] for r in test}
    matched = {}
    for row in rows:
        if row.get('pair_id'):
            pid = int(row['pair_id'])
        elif row.get('noisy_path'):
            pid = by_noisy[str(resolve(row['noisy_path'], csv_path.parent).resolve())]
        else:
            sid = int(row['sample_id'])
            if sid < 0 or sid >= len(test):
                raise ValueError(f'Invalid sample_id: {sid}')
            pid = test[sid]['pair_id']
        if pid not in by_id or pid in matched:
            raise ValueError(f'Unexpected or duplicate baseline pair_id: {pid}')
        record = by_id[pid]
        state = row.get('motor_state') or row.get('state')
        if not state or canon(state) != record['state'] or row['noise_class'] != record['noise_class']:
            raise ValueError(f'Baseline metadata mismatch for pair {pid}')
        if abs(float(row['snr_db']) - record['snr_db']) > 1e-6:
            raise ValueError(f'Baseline SNR mismatch for pair {pid}')
        # This also validates legacy row-order mapping against the actual stored pair.
        obj = load_pair(record)
        noisy_mse = ((checked_mel(obj['noisy']).double() - checked_mel(obj['clean']).double()) ** 2).mean().item()
        if abs(noisy_mse - float(row['noisy_mel_mse'])) > 1e-4:
            raise ValueError(f'Baseline noisy MSE mismatch for pair {pid}')
        if row.get('output_norm_mel'):
            mel = checked_mel(np.load(resolve(row['output_norm_mel'], csv_path.parent), allow_pickle=False))
        elif row.get('output_wav'):
            # Use the shared evaluation frontend for waveform-only baselines.
            sys.path.insert(0, str(HERE.parent))
            from common import load_audio, waveform_to_norm_logmel
            mel = checked_mel(waveform_to_norm_logmel(load_audio(resolve(row['output_wav'], csv_path.parent))))
        else:
            raise ValueError(f'No saved feature or waveform for pair {pid}')
        matched[pid] = mel
    if matched.keys() != by_id.keys():
        raise ValueError(f'Incomplete baseline: {len(matched)}/{len(test)} pairs in {csv_path}')
    return [matched[r['pair_id']] for r in test]


def evaluate(args, records):
    import torch
    from model import StateCNN
    test = [r for r in records if r['split'] == 'test']
    checkpoint = torch.load(args.run_dir / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['config']['manifest_sha256'] != manifest_signature(args.pair_manifest, args.mel_manifest):
        raise ValueError('Manifests differ from the classifier training run')
    if 'original_clean_manifest_sha256' in checkpoint['config']:
        if checkpoint['config']['original_clean_manifest_sha256'] != file_sha256(args.clean_manifest):
            raise ValueError('Original clean manifest differs from classifier training')
        if checkpoint['config']['normalization_stats_sha256'] != file_sha256(args.norm_stats):
            raise ValueError('PF normalization stats differ from classifier training')
    if 'full_pair_manifest_sha256' in checkpoint['config']:
        if checkpoint['config']['full_pair_manifest_sha256'] != file_sha256(args.full_pair_manifest):
            raise ValueError('Full pair manifest differs from classifier training')
    if checkpoint['config']['classes'] != list(CLASSES):
        raise ValueError('Checkpoint class order mismatch')
    methods = {}
    for condition in ('clean', 'noisy'):
        methods[condition] = [checked_mel(load_pair(r)[condition]) for r in test]
    if args.pf_dir is not None:
        missing = [r['pair_id'] for r in test if not (args.pf_dir / f'pair_{r["pair_id"]:06d}_prediction.pt').is_file()]
        if missing:
            raise ValueError(f'PF predictions missing for {len(missing)}/{len(test)} test pairs. '
                             'Run export_pf.py first; partial evaluation is not allowed.')
        values = []
        for r in test:
            obj = torch.load(args.pf_dir / f'pair_{r["pair_id"]:06d}_prediction.pt', map_location='cpu', weights_only=True)
            if int(obj['pair_id']) != r['pair_id'] or canon(obj['state']) != r['state']:
                raise ValueError(f'PF prediction identity mismatch: {r["pair_id"]}')
            original = load_pair(r)
            for key in ('clean', 'noisy'):
                if not torch.allclose(checked_mel(obj[key + '_mel']), checked_mel(original[key]), atol=1e-6, rtol=0):
                    raise ValueError(f'PF reference mismatch for pair {r["pair_id"]}')
            values.append(checked_mel(obj['predicted_mel']))
        methods['pf'] = values
    for spec in args.baseline:
        name, path = spec.split('=', 1)
        if not name or name in methods:
            raise ValueError(f'Duplicate/empty method name: {name}')
        methods[name] = baseline_features(Path(path).expanduser().resolve(), test)
    # All methods are validated before inference or writing any evaluation results.
    out = args.run_dir / args.evaluation_name
    if out.exists():
        raise FileExistsError(f'Evaluation already exists: {out}; choose --evaluation-name')
    device = device_for(args.device)
    model = StateCNN().to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    rows, summary, confusion = [], [], {}
    with torch.inference_mode():
        for name, features in methods.items():
            probabilities = []
            for start in range(0, len(test), args.batch_size):
                x = torch.stack(features[start:start + args.batch_size]).unsqueeze(1).to(device)
                probabilities.extend(model(x).softmax(1).cpu().tolist())
            predictions = [CLASSES[max(range(3), key=lambda i: p[i])] for p in probabilities]
            score, cm = metrics([r['state'] for r in test], predictions)
            summary.append(dict(method=name, **score))
            confusion[name] = cm
            for r, pred, probs in zip(test, predictions, probabilities):
                rows.append(dict(method=name, pair_id=r['pair_id'], truth=r['state'], prediction=pred,
                                 correct=int(pred == r['state']), snr_db=r['snr_db'], noise_class=r['noise_class'],
                                 **{f'p_{label}': probs[i] for i, label in enumerate(CLASSES)}))
            print(f'{name}: N={score["n"]}, macro-F1={score["macro_f1"]:.4f}, '
                  f'balanced accuracy={score["balanced_accuracy"]:.4f}')
    out.mkdir(parents=True)
    write_csv(out / 'predictions.csv', rows)
    write_csv(out / 'summary.csv', summary)
    dump_json(out / 'confusion_matrices.json', dict(classes=list(CLASSES), rows='true', columns='predicted', matrices=confusion))
    for group in ('snr_db', 'noise_class'):
        grouped = []
        for method in methods:
            for value in sorted({r[group] for r in rows}):
                selected = [r for r in rows if r['method'] == method and r[group] == value]
                score, _ = metrics([r['truth'] for r in selected], [r['prediction'] for r in selected])
                grouped.append(dict(method=method, **{group: value}, **score))
        write_csv(out / f'by_{group}.csv', grouped)
    dump_json(out / 'provenance.json', dict(checkpoint=str(args.run_dir / 'best.pt'), epoch=checkpoint['epoch'],
              manifest_sha256=manifest_signature(args.pair_manifest, args.mel_manifest),
              pf_dir=str(args.pf_dir) if args.pf_dir else None, baseline_csvs=args.baseline,
              train_input=checkpoint['config']['train_input'],
              training_source=checkpoint['config'].get('training_source', 'historical_pair_training'),
              train_count=checkpoint['config'].get('train_count'),
              validation_count=checkpoint['config'].get('validation_count'),
              test_pair_ids=[r['pair_id'] for r in test]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'train', 'evaluate'])
    parser.add_argument('--pair-manifest', type=Path, default=PAIR_MANIFEST)
    parser.add_argument('--full-pair-manifest', type=Path, default=FULL_PAIR_MANIFEST)
    parser.add_argument('--mel-manifest', type=Path, default=MEL_MANIFEST)
    parser.add_argument('--clean-manifest', type=Path, default=ORIGINAL_CLEAN_MANIFEST)
    parser.add_argument('--norm-stats', type=Path, default=NORM_STATS)
    parser.add_argument('--run-dir', type=Path, default=HERE / 'runs/original_clean_seed42')
    parser.add_argument('--train-input', choices=['clean', 'noisy', 'noisy_one_per_source'], default='clean')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--cpu-threads', type=int, default=2,
                        help='PyTorch CPU threads; small default avoids excessive threading on shared nodes')
    parser.add_argument('--pf-dir', type=Path, help='All pair_<ID>_prediction.pt files from export_pf.py')
    parser.add_argument('--baseline', action='append', default=[], metavar='NAME=RESULTS.csv')
    parser.add_argument('--evaluation-name', default='evaluation')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.lr, args.cpu_threads) <= 0:
        parser.error('Epochs, patience, batch size, learning rate, and CPU threads must be positive')
    if Path(args.evaluation_name).name != args.evaluation_name or args.evaluation_name in ('.', '..'):
        parser.error('--evaluation-name must be a simple folder name')
    if args.command != 'check':
        print('Initializing PyTorch...', flush=True)
        import torch
        torch.set_num_threads(args.cpu_threads)
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA is unavailable in this process. Run in a GPU allocation or use --device cpu.')
    print('Checking existing dataset manifests...', flush=True)
    records = load_records(args.pair_manifest, args.mel_manifest)
    if args.command == 'check':
        print(json.dumps({split: dict(Counter(r['state'] for r in records if r['split'] == split))
                          for split in ('train', 'val', 'test')}, indent=2))
        print('Existing mixtures/tensors only. No mixing or split changes.')
        original = load_original_clean_records(args.clean_manifest, records, args.pair_manifest)
        print('Distinct original clean IDMT clips:',
              {split: sum(r['split'] == split for r in original) for split in ('train', 'val', 'test')})
        print('Source paths are disjoint across splits; physical-machine/session independence is not established.')
    elif args.command == 'train':
        train(args, records)
    else:
        evaluate(args, records)


if __name__ == '__main__':
    main()
