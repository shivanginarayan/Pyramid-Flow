"""Summarize three continuation seeds; all start from one IDMT checkpoint."""
import argparse
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('flowse','single_scale_pf'),required=True);args=ap.parse_args()
    name='results_pf' if args.model=='single_scale_pf' else 'results'
    rows=[]
    for seed in (7,42,123):
        root=HERE/(name if seed==42 else name+f'_seed_{seed}')
        f=pd.read_csv(root/'summary.csv');f=f[f.method.isin(['flow_only','fault_guided'])].copy();f['continuation_seed']=seed;rows.append(f)
    data=pd.concat(rows,ignore_index=True)
    cols=['mean_normalized_logmel_mse','guide_clean_accuracy','guide_clean_broken_recall',
          'unseen_noisy_cnn_accuracy','unseen_noisy_cnn_broken_recall','knn_mixture_auroc','knn_source_auroc','knn_accuracy','knn_fault_recall','knn_false_alarms']
    out=HERE/(name+'_seed_summary');out.mkdir(exist_ok=True)
    data.to_csv(out/'per_seed.csv',index=False)
    agg=data.groupby('method')[cols].agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg.columns]
    agg.reset_index().to_csv(out/'mean_and_sample_sd.csv',index=False)
    print(agg.to_string(),flush=True)
if __name__=='__main__':main()
