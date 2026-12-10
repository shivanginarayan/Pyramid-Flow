"""Exploratory noisy-or-PF selector: validation labels choose a threshold.

Test labels and clean targets are used for reporting only. Both datasets have
previously inspected test sets, so neither is a final independent evaluation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'adaptive_flow_compute'))
sys.path.insert(0, str(BASE / 'single_scale_flow_comparison'))
sys.path.insert(0, str(BASE / '2d_cnn_classifier'))
from experiment_common import MelPairs
from model import StateCNN
from select_budget import read_grid, BUDGETS

IDMT_CLASSES = ('good', 'broken', 'heavyload')
CHECKPOINTS = {
    'clean_seed42': 'runs/original_clean_seed42_job_49988/best.pt',
    'noisy_all_seed42': 'runs/noisy_seed42_job_49995/best.pt',
    'noisy_one_seed7': 'seed_sensitivity/seed_7_job_49998/best.pt',
    'noisy_one_seed42': 'seed_sensitivity/seed_42_job_49999/best.pt',
    'noisy_one_seed123': 'seed_sensitivity/seed_123_job_49997/best.pt',
}


def infer(net, arrays):
    result = []
    with torch.inference_mode():
        for start in range(0, len(arrays), 16):
            result.append(torch.softmax(net(arrays[start:start+16, None].float()), dim=1).numpy())
    return np.concatenate(result)


def idmt_data(role, denoiser='single_scale_pf'):
    records = list(MelPairs(role))
    ids = np.array([r['pair_id'] for r in records])
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate IDs')
    noisy = torch.stack([r['noisy'] for r in records])
    pf = np.stack([np.load(BASE / 'adaptive_flow_compute/results' / denoiser / role /
                           'steps_8' / f'{i:04d}.npy') for i in ids])
    if pf.shape != tuple(noisy.shape) or not np.isfinite(pf).all():
        raise ValueError('Missing or invalid PF cache')
    grid = read_grid(denoiser, role, ids)
    j = BUDGETS.index(8)
    return dict(ids=ids, groups=ids // 3, labels=np.array([IDMT_CLASSES.index(r['state']) for r in records]),
                snr=np.array([r['snr_db'] for r in records]), noisy=noisy,
                pf=torch.from_numpy(pf), noisy_mse=grid['noisy_mse'][:, j],
                pf_mse=grid['denoised_mse'][:, j], pf_ms=grid['inference_ms'][:, j])


def scores(y, pred, nclasses, fault):
    cm = confusion_matrix(y, pred, labels=list(range(nclasses)))
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=list(range(nclasses)), average='macro', zero_division=0)),
            'fault_recall': float(cm[fault, fault] / cm[fault].sum()) if cm[fault].sum() else None,
            'n_fault': int(cm[fault].sum()), 'fault_correct': int(cm[fault, fault]),
            'false_alarms': int(cm[:, fault].sum() - cm[fault, fault]),
            'n_nonfault': int(cm.sum() - cm[fault].sum()),
            'confusion_matrix': cm.tolist()}


def select(y, p_noisy, p_pf, nclasses, fault):
    """Maximize compute saving subject to near-best fixed validation quality.

    Ties for fixed baseline favor noisy. Candidate thresholds are predeclared.
    Confidence < threshold means run 8-step PF. Always-noisy and always-PF
    are included. Labels serve policy selection, never inference.
    """
    fixed = [scores(y, p_noisy.argmax(1), nclasses, fault), scores(y, p_pf.argmax(1), nclasses, fault)]
    best = max(range(2), key=lambda i: (fixed[i]['macro_f1'], -i))
    ref = fixed[best]
    if ref['fault_recall'] is None:
        raise ValueError('Validation fold has no fault examples')
    conf = p_noisy.max(1)
    candidates = []
    for t in np.linspace(0, 1.000001, 102):
        use_pf = conf < t
        prediction = np.where(use_pf[:, None], p_pf, p_noisy).argmax(1)
        m = scores(y, prediction, nclasses, fault)
        feasible = (m['macro_f1'] >= ref['macro_f1'] - .01 - 1e-12 and
                    m['fault_recall'] >= ref['fault_recall'] - .02 - 1e-12)
        candidates.append({'threshold': float(t), 'fraction_pf': float(use_pf.mean()),
                           'macro_f1': m['macro_f1'], 'fault_recall': m['fault_recall'], 'feasible': bool(feasible)})
    eligible = [c for c in candidates if c['feasible']]
    if not eligible:
        raise ValueError('Fixed control must be feasible')
    chosen = min(eligible, key=lambda c: (c['fraction_pf'], -c['macro_f1'], c['threshold']))
    return chosen, candidates, ['noisy', 'denoised_8'][best]


def run_policy(name, val, test, pv, pt, labels, fault, out):
    nclasses = len(labels)
    if set(val['groups']) & set(test['groups']):
        raise ValueError('Source overlap between validation and test')
    vy = val['labels']
    chosen, candidates, baseline = select(vy, pv['noisy'], pv['pf'], nclasses, fault)
    # Source-group CV shows threshold-selection instability without fitting on test.
    folds = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=3).split(vy, vy, val['groups'])):
        # Guard class balance for small validation sets.
        if len(set(vy[tr])) != nclasses or len(set(vy[te])) != nclasses:
            folds.append({'fold': fold, 'status': 'skipped: missing class'})
            continue
        policy, _, ref = select(vy[tr], pv['noisy'][tr], pv['pf'][tr], nclasses, fault)
        use = pv['noisy'][te].max(1) < policy['threshold']
        prediction = np.where(use[:, None], pv['pf'][te], pv['noisy'][te]).argmax(1)
        folds.append({'fold': fold, 'status': 'ok', 'threshold': policy['threshold'], 'baseline': ref,
                      'fraction_pf': float(use.mean()), **scores(vy[te], prediction, nclasses, fault)})
    threshold = chosen['threshold']
    use_pf = pt['noisy'].max(1) < threshold
    y = test['labels']
    preds = {'noisy': pt['noisy'].argmax(1), 'denoised_8': pt['pf'].argmax(1),
             'selector': np.where(use_pf[:, None], pt['pf'], pt['noisy']).argmax(1)}
    all_rows, details = [], []
    for method, pred in preds.items():
        use = np.ones(len(y), dtype=bool) if method == 'denoised_8' else (use_pf if method == 'selector' else np.zeros(len(y), dtype=bool))
        for snr in ['all'] + sorted(set(test['snr'])):
            mask = np.ones(len(y), dtype=bool) if snr == 'all' else test['snr'] == snr
            if not mask.any():
                continue
            metric = scores(y[mask], pred[mask], nclasses, fault)
            all_rows.append(dict(detector=name, method=method, snr_db=snr, n=int(mask.sum()),
                                 n_sources=len(set(test['groups'][mask])), denoiser_fraction=float(use[mask].mean()),
                                 mean_denoiser_calls=float(8 * use[mask].mean()),
                                 cached_denoiser_model_ms=float((use[mask] * test['pf_ms'][mask]).mean()),
                                 mean_mse=float(np.where(use, test['pf_mse'], test['noisy_mse'])[mask].mean()),
                                 **{k: v for k, v in metric.items() if k != 'confusion_matrix'}))
        for i in range(len(y)):
            details.append(dict(detector=name, method=method, pair_id=int(test['ids'][i]),
                                source_id=int(test['groups'][i]), snr_db=float(test['snr'][i]),
                                true_label=labels[y[i]], prediction=labels[pred[i]], use_denoiser=bool(use[i]),
                                noisy_confidence=float(pt['noisy'][i].max())))
    (out / f'{name}_policy.json').write_text(json.dumps(dict(selected=chosen, validation_best_fixed=baseline,
        validation_pairs=len(vy), validation_sources=len(set(val['groups'])), validation_candidates=candidates,
        source_group_cv=folds, note='Previously inspected test; exploratory. Validation also selected CNN checkpoints.'), indent=2)+'\n')
    return all_rows, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('idmt', 'mafaulda'), default='idmt')
    parser.add_argument('--denoiser', choices=('single_scale_pf', 'flowse'), default='single_scale_pf')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = HERE / 'results' / (args.dataset if args.denoiser == 'single_scale_pf' else args.dataset + '_confidence_flowse')
    out.mkdir(parents=True, exist_ok=True)
    summaries, details = [], []
    if args.dataset == 'idmt':
        val, test = idmt_data('validation', args.denoiser), idmt_data('test', args.denoiser)
        for name, path in CHECKPOINTS.items():
            ck = torch.load(BASE / '2d_cnn_classifier' / path, map_location='cpu')
            if tuple(ck['config']['classes']) != IDMT_CLASSES:
                raise ValueError('Unexpected classifier labels')
            net = StateCNN().eval()
            net.load_state_dict(ck['model'], strict=True)
            pv = {k: infer(net, val[k]) for k in ('noisy', 'pf')}
            pt = {k: infer(net, test[k]) for k in ('noisy', 'pf')}
            a, b = run_policy(name, val, test, pv, pt, IDMT_CLASSES, 1, out)
            summaries += a; details += b
            print('Evaluated', name, flush=True)
    else:
        sys.path.insert(0, str(BASE / 'third_dataset_mafaulda'))
        from analyze_framework import load_role, predict_all
        from train_classifier import LABELS, SEEDS, model_factory
        data = {}
        if args.denoiser == 'flowse':
            export = HERE / 'results/mafaulda_flowse_export'
            pf_results = pd.read_csv(export / 'outputs.csv').assign(steps=8)
        else:
            pf_results = pd.read_csv(BASE / 'third_dataset_mafaulda/results/pf_full.csv')
        for role in ('validation', 'test'):
            m, x = load_role(role)
            if args.denoiser == 'flowse':
                arr = np.stack([np.load(export / 'steps_8' / f'{int(i):04d}.npy') for i in m.pair_id])
                if arr.shape != tuple(x['noisy'][:, 0].shape) or not np.isfinite(arr).all():
                    raise ValueError('Invalid FlowSE outputs')
                x['pf8'] = torch.from_numpy(arr)[:, None].float()
            grid = pf_results[pf_results.steps == 8].set_index('pair_id').loc[m.pair_id]
            data[role] = dict(ids=m.pair_id.to_numpy(), groups=m.source_id.to_numpy(),
                labels=np.array([LABELS.index(v) for v in m.condition]), snr=m.snr_db.to_numpy(),
                noisy_mse=grid.noisy_mse.to_numpy(), pf_mse=grid.denoised_mse.to_numpy(),
                pf_ms=grid.inference_ms.to_numpy(), x=x, manifest=m)
        val, test = data['validation'], data['test']
        for col in ('speed_bin', 'noise_source_path'):
            if set(val['manifest'][col]) & set(test['manifest'][col]):
                raise ValueError(f'{col} overlaps')
        for mode in ('clean', 'noisy'):
            for seed in SEEDS:
                name = f'{mode}_seed{seed}'
                ck = torch.load(BASE / f'third_dataset_mafaulda/classifiers/{mode}_seed_{seed}.pt', map_location='cpu')
                if (set(ck['train_source_ids']) | set(ck['validation_source_ids'])) & set(test['groups']):
                    raise ValueError('Classifier test overlap')
                net = model_factory().eval(); net.load_state_dict(ck['model'], strict=True)
                v = predict_all(net, val['x']); t = predict_all(net, test['x'])
                a, b = run_policy(name, val, test, {'noisy': v['noisy'], 'pf': v['pf8']},
                                  {'noisy': t['noisy'], 'pf': t['pf8']}, LABELS, 1, out)
                summaries += a; details += b
                print('Evaluated', name, flush=True)
    pd.DataFrame(summaries).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(details).to_csv(out / 'decisions.csv', index=False)
    print(pd.DataFrame(summaries).query("snr_db == 'all'")[['detector','method','accuracy','macro_f1','fault_recall','denoiser_fraction','mean_mse']].to_string(index=False))

if __name__ == '__main__':
    main()
