"""Check the complete WAV-to-decision path against cached evaluation."""
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
BASE=HERE.parent

def main():
    manifest=pd.read_csv(BASE.parent/'finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv')
    row=manifest[manifest.split=='test'].iloc[0]
    expected=pd.read_csv(HERE/'results/flowse_24_seed_42/decisions.csv')
    for detector in ('mel_cosine_1nn','supervised_clean_cnn'):
        p=subprocess.run([sys.executable,str(HERE/'infer.py'),'--waveform',row.noisy_output_path,
            '--pair-id',str(int(row.pair_id)),'--detector',detector],capture_output=True,text=True,check=True)
        result=json.loads(p.stdout)
        match=expected[(expected.detector==detector)&(expected.method=='agreement_review')&
                       (expected.pair_id==int(row.pair_id))].output.iloc[0]
        if result['decision']!=match:raise ValueError(f'{detector}: {result} != {match}')
        print(detector,'WAV-to-decision agrees with cached evaluation:',match,flush=True)
if __name__=='__main__':main()
