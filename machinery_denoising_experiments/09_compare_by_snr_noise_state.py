"""Create apples-to-apples grouped tables from all completed baselines."""
import pandas as pd
from config import OUTPUT_ROOT
methods={
    'spectral_subtraction':OUTPUT_ROOT/'01_spectral_subtraction/results.csv',
    'iterative_wiener':OUTPUT_ROOT/'02_iterative_wiener/results.csv',
    'autoencoder':OUTPUT_ROOT/'04_denoising_autoencoder/results.csv',
}
frames=[]
for method,p in methods.items():
    if p.exists():
        d=pd.read_csv(p); d['method']=method; frames.append(d)
if not frames: raise SystemExit('No completed baseline result CSVs found.')
all_df=pd.concat(frames,ignore_index=True)
outdir=OUTPUT_ROOT/'09_grouped_comparison'; outdir.mkdir(exist_ok=True)
for g in ['snr_db','noise_class','motor_state']:
    if g not in all_df or all_df[g].isna().all(): continue
    tab=all_df.groupby(['method',g],dropna=False).agg(
        n=('sample_id','count'),noisy_mse=('noisy_mel_mse','mean'),
        denoised_mse=('denoised_mel_mse','mean'),
        mean_improvement=('mse_improvement','mean'),
    ).reset_index()
    tab['mse_reduction_pct']=(1-tab.denoised_mse/tab.noisy_mse)*100
    tab.to_csv(outdir/f'by_{g}.csv',index=False)
    print(f'\n=== by {g} ==='); print(tab.to_string(index=False))
