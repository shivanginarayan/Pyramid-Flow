"""Summarize paired reconstructions and diagnostic outcomes without fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[3] / 'machinery_denoising_experiments/publication_study'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['bldc', 'mafaulda'], required=True)
    p.add_argument('--existing-mafaulda-eight-step', action='store_true')
    args = p.parse_args()
    if args.existing_mafaulda_eight_step and args.dataset != 'mafaulda':
        p.error('The existing cache only applies to MaFaulDa')
    folder = ROOT / 'results' / args.dataset / ('analysis_existing_eight_step' if args.existing_mafaulda_eight_step else 'analysis')
    rec = pd.read_csv(folder / 'reconstruction_per_mixture.csv')
    rec.groupby(['method', 'snr_db'], as_index=False).agg(mixtures=('mse','size'), recordings=('source_id','nunique'), mse=('mse','mean')).to_csv(folder / 'reconstruction_by_snr.csv', index=False)
    pred = pd.read_csv(folder / 'decisions.csv')
    rows = []
    for key, g in pred.groupby(['detector_training','seed','method','snr_db']):
        y, z = g.label.to_numpy(), g.prediction.to_numpy()
        tp = int(((y==1)&(z==1)).sum()); fn = int(((y==1)&(z==0)).sum())
        fp = int(((y==0)&(z==1)).sum()); tn = int(((y==0)&(z==0)).sum())
        rows.append(dict(zip(['detector_training','seed','method','snr_db'], key), mixtures=len(g),
            recordings=g.source_id.nunique(), balanced_accuracy=balanced_accuracy_score(y,z),
            macro_f1=f1_score(y,z,labels=[0,1],average='macro',zero_division=0),
            fault_recall=tp/(tp+fn) if tp+fn else np.nan, false_alarm_rate=fp/(fp+tn) if fp+tn else np.nan,
            tn=tn,fp=fp,fn=fn,tp=tp))
    pd.DataFrame(rows).to_csv(folder / 'classification_by_snr.csv', index=False)
    print(f'Wrote SNR-grouped results to {folder}')

if __name__ == '__main__':
    main()
