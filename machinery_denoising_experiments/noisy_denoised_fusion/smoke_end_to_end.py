"""Check WAV-to-fusion prediction against the existing cached test decision."""
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
BASE=HERE.parent

def main():
    m=pd.read_csv(BASE.parent/'finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv')
    row=m[m.split=='test'].iloc[0]
    for model in ('single_scale_pf','flowse'):
        proc=subprocess.run([sys.executable,str(HERE/'inference.py'),'--model',model,'--seed','42',
              '--waveform',row.noisy_output_path,'--pair-id',str(int(row.pair_id))],
              capture_output=True,text=True,check=True)
        got=json.loads(proc.stdout)
        results=pd.read_csv(HERE/'results'/model/'decisions.csv')
        expected=results[(results.split=='test')&(results.seed==42)&(results.method=='fusion_with_difference')&
                         (results.pair_id==int(row.pair_id))].prediction.iloc[0]
        if got['prediction']!=expected:raise ValueError(f'{model}: expected {expected}, got {got}')
        print(model,'WAV-to-fusion prediction matches cached evaluation:',expected,flush=True)
if __name__=='__main__':main()
