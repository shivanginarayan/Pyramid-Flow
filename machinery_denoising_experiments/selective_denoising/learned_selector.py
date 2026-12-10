"""Source-group CV selector using noisy features to estimate both paths' accuracy.

Test sets were previously inspected; all reported test outcomes are exploratory.
"""
import argparse
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from experiment import BASE, HERE, CHECKPOINTS, IDMT_CLASSES, idmt_data, infer, scores
from select_budget import features, read_grid, BUDGETS
from model import StateCNN


def attach_idmt(role, data, model):
    ids = data['ids']
    data = dict(data)
    path = BASE / 'adaptive_flow_compute/results' / model / role / 'steps_8'
    values = np.stack([np.load(path / f'{int(i):04d}.npy') for i in ids])
    if values.shape != tuple(data['noisy'].shape) or not np.isfinite(values).all():
        raise ValueError('Missing or invalid denoiser cache')
    data['denoised'] = torch.from_numpy(values)
    grid = read_grid(model, role, ids)
    j = BUDGETS.index(8)
    if not np.allclose(data['noisy_mse'], grid['noisy_mse'][:, j], rtol=1e-5, atol=1e-6):
        raise ValueError('Noisy targets differ across denoisers')
    data['denoised_mse'], data['model_ms'] = grid['denoised_mse'][:, j], grid['inference_ms'][:, j]
    return data


def feature_matrix(noisy, probs):
    base = np.stack([features(x) for x in noisy])
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    margin = np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2]
    result = np.column_stack((base, probs, entropy, margin))
    if not np.isfinite(result).all():
        raise ValueError('Invalid selector features')
    return result


def forest():
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.8,
                                 n_jobs=4, random_state=42)


def results(y, preds, nclass, fault):
    return scores(y, preds, nclass, fault)


def learn(y, groups, x, p_noisy, p_denoised, nclass, fault):
    """Group-held-out predictions decide between learned routing and fixed controls."""
    noisy_pred, den_pred = p_noisy.argmax(1), p_denoised.argmax(1)
    target = np.column_stack((noisy_pred == y, den_pred == y)).astype(float)
    oof = np.full((len(y), 2), np.nan)
    for train, hold in GroupKFold(n_splits=3).split(x, y, groups):
        if set(groups[train]) & set(groups[hold]):
            raise ValueError('CV groups overlap')
        oof[hold] = forest().fit(x[train], target[train]).predict(x[hold])
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete group-CV prediction')
    learned_use = oof[:, 1] > oof[:, 0]
    policy_use = {'fixed_noisy': np.zeros(len(y), bool), 'fixed_denoised': np.ones(len(y), bool),
                  'learned': learned_use}
    rows = []
    for name, use in policy_use.items():
        prediction = np.where(use, den_pred, noisy_pred)
        metrics = results(y, prediction, nclass, fault)
        rows.append(dict(policy=name, fraction_denoised=float(use.mean()), **metrics))
    fixed = [r for r in rows if r['policy'] != 'learned']
    best_fixed = max(fixed, key=lambda r: (r['macro_f1'], -r['fraction_denoised']))
    if best_fixed['fault_recall'] is None:
        raise ValueError('Validation has no fault examples')
    eligible = [r for r in rows if r['fault_recall'] is not None and
                r['fault_recall'] >= best_fixed['fault_recall'] - .02 - 1e-12]
    selected = max(eligible, key=lambda r: (r['macro_f1'], -r['fraction_denoised']))
    fitted = forest().fit(x, target)
    return selected['policy'], rows, fitted, oof


def run_one(name, model, val, test, val_probs, test_probs, labels, fault, out, checkpoint):
    if set(val['groups']) & set(test['groups']):
        raise ValueError('Validation/test source overlap')
    xval = feature_matrix(val['noisy'], val_probs['noisy'])
    xtest = feature_matrix(test['noisy'], test_probs['noisy'])
    y = val['labels']
    selected, cv, router, oof = learn(y, val['groups'], xval, val_probs['noisy'],
                                      val_probs['denoised'], len(labels), fault)
    estimate = router.predict(xtest)
    inferred_use = estimate[:, 1] > estimate[:, 0]
    learned_use = inferred_use if selected == 'learned' else np.full(len(xtest), selected == 'fixed_denoised')
    p_noisy, p_den = test_probs['noisy'].argmax(1), test_probs['denoised'].argmax(1)
    policies = {'noisy': np.zeros(len(xtest), bool), model: np.ones(len(xtest), bool),
                'candidate_learned': inferred_use, 'cv_selected': learned_use}
    records, choices = [], []
    for policy, use in policies.items():
        pred = np.where(use, p_den, p_noisy)
        for snr in ['all'] + sorted(set(test['snr'])):
            mask = np.ones(len(pred), bool) if snr == 'all' else (test['snr'] == snr)
            metric = results(test['labels'][mask], pred[mask], len(labels), fault)
            records.append(dict(detector=name, denoiser=model, method=policy, snr_db=snr, n=int(mask.sum()),
                n_sources=len(set(test['groups'][mask])), denoise_fraction=float(use[mask].mean()),
                mean_calls=float(8 * use[mask].mean()), cached_denoiser_ms=float((use[mask]*test['model_ms'][mask]).mean()),
                mean_mse=float(np.where(use, test['denoised_mse'], test['noisy_mse'])[mask].mean()),
                **{k: v for k, v in metric.items() if k != 'confusion_matrix'}))
        for i in range(len(pred)):
            choices.append(dict(detector=name, denoiser=model, method=policy, pair_id=int(test['ids'][i]),
                source_id=int(test['groups'][i]), snr_db=float(test['snr'][i]), label=labels[test['labels'][i]],
                prediction=labels[pred[i]], denoise=bool(use[i]),
                predicted_noisy_correct=float(estimate[i,0]), predicted_denoised_correct=float(estimate[i,1])))
    stem = f'{model}_{name}'
    joblib.dump(router, out / f'{stem}_router.joblib')
    (out / f'{stem}_policy.json').write_text(json.dumps(dict(selected_policy=selected, cv_results=cv,
        validation_pairs=len(y), validation_sources=len(set(val['groups'])), classifier_checkpoint=str(checkpoint),
        forest_seed=42, denoiser_steps=8, selection='highest group-CV macro-F1 with fault recall within 0.02 of best fixed; ties prefer less denoising',
        caveat='CV is grouped by source clip, but validation selected the existing model checkpoints; test was previously inspected'), indent=2)+'\n')
    return records, choices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['idmt','mafaulda'], required=True)
    parser.add_argument('--denoiser', choices=['single_scale_pf','flowse'], required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(); torch.set_num_threads(args.threads)
    out = HERE / 'results' / f'{args.dataset}_learned_{args.denoiser}'
    out.mkdir(parents=True, exist_ok=True)
    records, choices = [], []
    if args.dataset == 'idmt':
        val = attach_idmt('validation', idmt_data('validation'), args.denoiser)
        test = attach_idmt('test', idmt_data('test'), args.denoiser)
        for name, rel in CHECKPOINTS.items():
            checkpoint = BASE / '2d_cnn_classifier' / rel
            ck = torch.load(checkpoint, map_location='cpu')
            if tuple(ck['config']['classes']) != IDMT_CLASSES:
                raise ValueError('Classifier class order mismatch')
            net = StateCNN().eval(); net.load_state_dict(ck['model'], strict=True)
            pv = {k: infer(net, val[k]) for k in ('noisy', 'denoised')}
            pt = {k: infer(net, test[k]) for k in ('noisy', 'denoised')}
            a, b = run_one(name, args.denoiser, val, test, pv, pt, IDMT_CLASSES, 1, out, checkpoint)
            records += a; choices += b; print(name, flush=True)
    else:
        sys.path.insert(0, str(BASE / 'third_dataset_mafaulda'))
        from analyze_framework import load_role
        from train_classifier import LABELS, SEEDS, model_factory
        if args.denoiser == 'flowse':
            export = HERE / 'results/mafaulda_flowse_export'
            metrics = pd.read_csv(export / 'outputs.csv').set_index('pair_id')
        else:
            metrics = pd.read_csv(BASE / 'third_dataset_mafaulda/results/pf_full.csv')
            metrics = metrics[metrics.steps == 8].set_index('pair_id')
        if metrics.index.duplicated().any():
            raise ValueError('Duplicate model outputs')
        data = {}
        for role in ('validation','test'):
            manifest, x = load_role(role)
            grid = metrics.loc[manifest.pair_id]
            if args.denoiser == 'flowse':
                den = np.stack([np.load(export / 'steps_8' / f'{int(i):04d}.npy') for i in manifest.pair_id])
                if den.shape != tuple(x['noisy'][:,0].shape) or not np.isfinite(den).all():
                    raise ValueError('Invalid FlowSE cache')
                den = torch.from_numpy(den)
            else:
                den = x['pf8'][:,0]
            data[role] = dict(ids=manifest.pair_id.to_numpy(), groups=manifest.source_id.to_numpy(),
                labels=np.array([LABELS.index(v) for v in manifest.condition]), snr=manifest.snr_db.to_numpy(),
                noisy=x['noisy'][:,0], denoised=den, noisy_mse=grid.noisy_mse.to_numpy(),
                denoised_mse=grid.denoised_mse.to_numpy(), model_ms=grid.inference_ms.to_numpy(), manifest=manifest)
        val,test=data['validation'],data['test']
        for col in ('speed_bin','noise_source_path'):
            if set(val['manifest'][col]) & set(test['manifest'][col]): raise ValueError(f'{col} overlaps')
        for mode in ('clean','noisy'):
            for seed in SEEDS:
                name = f'{mode}_seed{seed}'
                checkpoint = BASE / f'third_dataset_mafaulda/classifiers/{mode}_seed_{seed}.pt'
                ck = torch.load(checkpoint,map_location='cpu')
                if (set(ck['train_source_ids']) | set(ck['validation_source_ids'])) & set(test['groups']):
                    raise ValueError('Classifier/test overlap')
                net = model_factory().eval(); net.load_state_dict(ck['model'],strict=True)
                pv={k:infer(net,val[k]) for k in ('noisy','denoised')}
                pt={k:infer(net,test[k]) for k in ('noisy','denoised')}
                a,b=run_one(name,args.denoiser,val,test,pv,pt,LABELS,1,out,checkpoint)
                records+=a; choices+=b; print(name,flush=True)
    pd.DataFrame(records).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(choices).to_csv(out/'decisions.csv',index=False)
    print(pd.DataFrame(records).query("snr_db == 'all'")[["detector","method","accuracy","macro_f1","fault_recall","false_alarms","denoise_fraction"]].to_string(index=False),flush=True)

if __name__ == '__main__':
    main()
