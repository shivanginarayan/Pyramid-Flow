"""Read existing PF pairs; never mix noise or create a new split."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAIR_MANIFEST = REPO / 'finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv'
FULL_PAIR_MANIFEST = REPO / 'finetune_data/idmt_datasec_pairs/pairs_manifest.csv'
MEL_MANIFEST = REPO / 'finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv'
ORIGINAL_CLEAN_MANIFEST = REPO / 'datasets/idmt_isa_electric_engine/electric_engine_clean_split.csv'
NORM_STATS = REPO / 'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json'
CLASSES = ('good', 'broken', 'heavyload')


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def resolve(value, parent):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(parent) / path


def canon(value):
    value = value.lower().replace(' ', '').replace('_', '').replace('-', '')
    if value not in CLASSES:
        raise ValueError(f'Unknown condition: {value}')
    return value


def indexed(rows, key):
    result = {}
    for row in rows:
        identity = int(row[key])
        if identity in result:
            raise ValueError(f'Duplicate {key}: {identity}')
        result[identity] = row
    return result


def load_records(pair_manifest=PAIR_MANIFEST, mel_manifest=MEL_MANIFEST):
    pairs = indexed(read_csv(pair_manifest), 'pair_id')
    mels = indexed(read_csv(mel_manifest), 'pair_id')
    if pairs.keys() != mels.keys():
        raise ValueError('Pair and Mel manifests must have exactly the same pair IDs')
    records = []
    source_splits = {}
    for pid, pair in pairs.items():
        mel = mels[pid]
        split = pair['split'].replace('validation', 'val')
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Invalid split: {split}')
        if mel['split'].replace('validation', 'val') != split:
            raise ValueError(f'Split mismatch for pair {pid}')
        state = canon(pair['state'])
        if canon(mel['state']) != state or mel['noise_class'] != pair['noise_class']:
            raise ValueError(f'Metadata mismatch for pair {pid}')
        if abs(float(pair['snr_db_requested']) - float(mel['snr_db'])) > 1e-6:
            raise ValueError(f'SNR mismatch for pair {pid}')
        tensor = resolve(mel['tensor_path'], Path(mel_manifest).parent)
        if not tensor.is_file():
            raise FileNotFoundError(tensor)
        for key in ('clean_source_path', 'noise_source_path'):
            source = str(resolve(pair[key], Path(pair_manifest).parent).resolve())
            identity = (key, source)
            if identity in source_splits and source_splits[identity] != split:
                raise ValueError(f'Source recording shared across splits: {source}')
            source_splits[identity] = split
        records.append(dict(pair_id=pid, split=split, state=state,
                            noise_class=pair['noise_class'], snr_db=float(mel['snr_db']),
                            tensor_path=str(tensor), engine=pair['engine'],
                            clean_source_path=pair['clean_source_path'],
                            clean_path=str(resolve(pair['clean_output_path'], Path(pair_manifest).parent)),
                            noisy_path=str(resolve(pair['noisy_output_path'], Path(pair_manifest).parent))))
    for split in ('train', 'val', 'test'):
        labels = {r['state'] for r in records if r['split'] == split}
        if labels != set(CLASSES):
            raise ValueError(f'{split} must contain all three conditions; found {labels}')
    return records


def load_original_clean_records(manifest=ORIGINAL_CLEAN_MANIFEST, pair_records=None,
                                pair_manifest=PAIR_MANIFEST):
    """One IDMT source clip per row, independent of the SNR mixture variants."""
    rows = read_csv(manifest)
    records, seen = [], set()
    paired_sources = {}
    if pair_records is not None:
        for record in pair_records:
            source = str(resolve(record['clean_source_path'], Path(pair_manifest).parent).resolve())
            previous = paired_sources.setdefault(source, (record['split'], record['state']))
            if previous != (record['split'], record['state']):
                raise ValueError(f'Conflicting paired labels for {source}')
    for row in rows:
        split = row['split'].replace('validation', 'val')
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Invalid original-clean split: {split}')
        state = canon(row['state'])
        source = resolve(row['path'], Path(manifest).parent).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if str(source) in seen:
            raise ValueError(f'Duplicate original clean recording: {source}')
        seen.add(str(source))
        if str(source) in paired_sources and paired_sources[str(source)] != (split, state):
            raise ValueError(f'Original and paired split/label disagree: {source}')
        records.append(dict(split=split, state=state, engine=row['engine'],
                            clip_index=int(row['clip_index']), path=str(source)))
    for split in ('train', 'val', 'test'):
        if {r['state'] for r in records if r['split'] == split} != set(CLASSES):
            raise ValueError(f'{split} original clean split lacks a condition')
    return records


def select_one_noisy_per_source(full_manifest, original_records, seed):
    """Choose one existing SNR variant per original train/validation recording."""
    import random
    originals = {r['path']: r for r in original_records}
    variants = {source: {} for source in originals}
    seen_ids = set()
    for row in read_csv(full_manifest):
        pair_id = int(row['pair_id'])
        if pair_id in seen_ids:
            raise ValueError(f'Duplicate full-manifest pair ID: {pair_id}')
        seen_ids.add(pair_id)
        source = str(resolve(row['clean_source_path'], Path(full_manifest).parent).resolve())
        if source not in originals:
            raise ValueError(f'Unknown full-manifest source: {source}')
        original = originals[source]
        split = row['split'].replace('validation', 'val')
        if (split, canon(row['state'])) != (original['split'], original['state']):
            raise ValueError(f'Full-manifest split/label mismatch: {source}')
        snr = float(row['snr_db_requested'])
        if snr not in (-6.0, 0.0, 6.0) or snr in variants[source]:
            raise ValueError(f'Duplicate or unexpected SNR for source: {source}')
        noisy_path = resolve(row['noisy_output_path'], Path(full_manifest).parent).resolve()
        if not noisy_path.is_file():
            raise FileNotFoundError(noisy_path)
        variants[source][snr] = dict(pair_id=pair_id, split=split, state=original['state'],
                                     engine=original['engine'], clean_source_path=source,
                                     noisy_path=str(noisy_path), snr_db=snr,
                                     noise_class=row['noise_class'])
    rng = random.Random(seed)
    selected = []
    for source, original in originals.items():
        if set(variants[source]) != {-6.0, 0.0, 6.0}:
            raise ValueError(f'Expected exactly three SNR variants for {source}')
        if original['split'] != 'test':
            selected.append(variants[source][rng.choice((-6.0, 0.0, 6.0))])
    return selected


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_signature(pair_manifest, mel_manifest):
    return {name: file_sha256(path)
            for name, path in [('pairs', pair_manifest), ('mels', mel_manifest)]}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def metrics(truth, predictions):
    """Fixed class order; absent-class recall is undefined (None)."""
    if len(truth) != len(predictions) or not truth:
        raise ValueError('Nonempty, equally sized labels and predictions are required')
    cm = [[0] * len(CLASSES) for _ in CLASSES]
    for actual, predicted in zip(truth, predictions):
        cm[CLASSES.index(actual)][CLASSES.index(predicted)] += 1
    recalls, f1s = [], []
    result = {'n': len(truth), 'accuracy': sum(cm[i][i] for i in range(3)) / len(truth)}
    for i, label in enumerate(CLASSES):
        support, predicted = sum(cm[i]), sum(row[i] for row in cm)
        recall = cm[i][i] / support if support else None
        f1 = 2 * cm[i][i] / (support + predicted) if support + predicted else 0.0
        result[f'recall_{label}'] = recall
        result[f'support_{label}'] = support
        if recall is not None:
            recalls.append(recall)
        f1s.append(f1)
    result['balanced_accuracy'] = sum(recalls) / len(recalls)
    result['macro_f1'] = sum(f1s) / len(f1s)
    return result, cm
