"""Secondary cosine 1-NN normal-reference anomaly detector, with no test fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[3] / 'machinery_denoising_experiments'
STUDY = BASE / 'publication_study'

def feature(x):
    # A deliberately simple independent detector; retain spectral time mean and SD.
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (128, 259) or not np.isfinite(x).all():
        raise ValueError('Bad input feature')
    v = np.concatenate([x.mean(axis=1), x.std(axis=1)]).astype(np.float64)
    return v / max(np.linalg.norm(v), 1e-12)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['bldc', 'mafaulda'], required=True)
    parser.add_argument('--existing-mafaulda-eight-step', action='store_true')
    a = parser.parse_args()
    if a.existing_mafaulda_eight_step and a.dataset != 'mafaulda':
        parser.error('Existing cache only available for MaFaulDa')
    if a.dataset == 'bldc':
        folder = BASE / 'second_dataset_bldc_external'
        m = pd.read_csv(folder / 'manifest.csv', dtype={'speed_label':str})
        train = m[(m.motor=='M1') & (m.condition=='Healthy') & ~m.speed_label.isin(['1450','1850'])].copy()
        test = m[(m.motor=='M2') & m.condition.isin(['Healthy','Propeller'])].copy()
        positive = 'Propeller'
    else:
        folder = BASE / 'third_dataset_mafaulda'
        m = pd.read_csv(folder / 'manifest.csv')
        train = m[(m.role=='train') & (m.condition=='normal')].copy()
        test = m[m.role=='test'].copy()
        positive = 'misalignment'
    if set(train.source_id) & set(test.source_id):
        raise ValueError('Reference and evaluation recording overlap')
    if train.empty or test.empty or test.pair_id.duplicated().any():
        raise ValueError('Unexpected train/test manifest')
    methods = (['single_scale_pf_steps_8','flowse_steps_8'] if a.existing_mafaulda_eight_step else
               ['three_stage_pf_steps_8','single_scale_pf_steps_24','flowse_steps_24'])
    refs = {}
    for reference in ('clean','noisy'):
        subset = train[train.snr_db == 6] if reference == 'clean' else train
        refs[reference] = np.stack([feature(torch.load(p, map_location='cpu')[reference]) for p in subset.tensor_path])
    rows = []
    for row in test.itertuples(index=False):
        pair = torch.load(row.tensor_path, map_location='cpu')
        inputs = {'clean': pair['clean'], 'noisy': pair['noisy']}
        for method in methods:
            if a.existing_mafaulda_eight_step:
                d = folder/'predictions/steps_8' if method.startswith('single') else BASE/'selective_denoising/results/mafaulda_flowse_export/steps_8'
            else:
                d = STUDY/'results'/a.dataset/method/'predictions'
            inputs[method] = np.load(d/f'{int(row.pair_id):04d}.npy')
        for method, data in inputs.items():
            f = feature(data)
            for ref, bank in refs.items():
                rows.append(dict(pair_id=int(row.pair_id), source_id=int(row.source_id), snr_db=float(row.snr_db),
                    label=int(row.condition==positive), method=method, reference=ref,
                    score=float(1 - np.max(bank @ f))))
    frame = pd.DataFrame(rows)
    summary=[]
    for (method,ref), g in frame.groupby(['method','reference']):
        source = g.groupby('source_id',as_index=False).agg(label=('label','first'), score=('score','mean'))
        summary.append(dict(method=method, reference=ref, mixtures=len(g), recordings=len(source),
            mixture_auroc=roc_auc_score(g.label,g.score), source_auroc=roc_auc_score(source.label,source.score),
            reference_recordings=train.source_id.nunique()))
    out = STUDY/'results'/a.dataset/('analysis_existing_eight_step' if a.existing_mafaulda_eight_step else 'analysis')
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/'normal_reference_decisions.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'normal_reference_summary.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))

if __name__ == '__main__':
    main()
