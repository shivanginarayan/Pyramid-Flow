"""Describe held-out mixture results by target SNR and motor condition."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('flowse','single_scale_pf'),required=True);args=ap.parse_args()
    root=HERE/('results_pf' if args.model=='single_scale_pf' else 'results')
    frame=pd.read_csv(root/'decisions.csv');rows=[]
    for (method,detector),part in frame.groupby(['method','detector']):
        for column in ('snr_db','state'):
            for value,g in part.groupby(column):
                y=np.where(g.state=='broken','broken','normal') if detector=='clean_normal_1nn' else g.state.to_numpy()
                rows.append(dict(method=method,detector=detector,group=column,value=value,n=len(g),
                    sources=g.source_id.nunique(),accuracy=float((g.prediction.to_numpy()==y).mean()),
                    mean_mse=float(g.mse.mean())))
    pd.DataFrame(rows).to_csv(root/'subgroups.csv',index=False)
    print('Wrote subgroup results',root/'subgroups.csv')
if __name__=='__main__':main()
