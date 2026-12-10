"""Aggregate available method-level quality and runtime results."""
import pandas as pd
from config import OUTPUT_ROOT

method_files={
    'spectral_subtraction':OUTPUT_ROOT/'01_spectral_subtraction/results.csv',
    'iterative_wiener':OUTPUT_ROOT/'02_iterative_wiener/results.csv',
    'autoencoder':OUTPUT_ROOT/'04_denoising_autoencoder/results.csv',
}
rows=[]
for method,p in method_files.items():
    if not p.exists(): print('missing:',p); continue
    d=pd.read_csv(p)
    r={
        'method':method,'n':len(d),
        'noisy_mse':d.noisy_mel_mse.mean(),
        'denoised_mse':d.denoised_mel_mse.mean(),
        'mse_reduction_pct':(1-d.denoised_mel_mse.mean()/d.noisy_mel_mse.mean())*100,
        'improved_n':int((d.denoised_mel_mse<d.noisy_mel_mse).sum()),
        'runtime_sec_per_sample':d.runtime_sec.mean() if 'runtime_sec' in d else None,
    }
    if 'snr_improvement_db' in d: r['mean_snr_gain_db']=d.snr_improvement_db.mean()
    rows.append(r)
out=pd.DataFrame(rows); out.to_csv(OUTPUT_ROOT/'method_summary.csv',index=False)
print(out.to_string(index=False))
