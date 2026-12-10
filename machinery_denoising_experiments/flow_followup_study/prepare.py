"""Keep original pairs; construct a fixed, complete held-out SNR grid."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchaudio
from shared import HERE, ROOT


def main():
    torch.set_num_threads(2)
    source = pd.read_csv(ROOT / 'finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv')
    source['sample_id'] = source.pair_id.astype(int)
    source.to_csv(HERE / 'existing_manifest.csv', index=False)
    pairs = pd.read_csv(ROOT / 'finetune_data/idmt_datasec_pairs/pairs_manifest.csv')
    test = pairs.loc[pairs.split == 'test'].sort_values('pair_id').drop_duplicates('clean_source_path')
    if len(test) != 55: raise ValueError('Expected all 55 held-out clean sources')
    training = pairs.loc[pairs.split != 'test']
    for key in ('clean_source_path', 'noise_source_path'):
        if set(test[key]) & set(training[key]): raise ValueError(f'Cross-split source overlap: {key}')
    stats = json.loads((ROOT / 'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json').read_text())
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=44100, n_fft=2048, hop_length=512, n_mels=128, power=2.)
    def convert(wave): return ((torch.log(mel(wave)+1e-6)-stats['global_mean'])/stats['global_std']).squeeze(0)
    output = HERE / 'severity_pairs'
    output.mkdir(exist_ok=True)
    rows = []
    for row in test.itertuples():
        clean, rate = torchaudio.load(row.clean_source_path)
        noise, noise_rate = torchaudio.load(row.noise_source_path, frame_offset=int(row.noise_crop_start_sample), num_frames=132300)
        if rate != 44100 or noise_rate != 44100 or clean.shape != (1,132300) or noise.shape != clean.shape:
            raise ValueError('Unexpected source audio format')
        clean_power, noise_power = clean.square().mean(), noise.square().mean()
        if min(clean_power, noise_power) <= 0: raise ValueError('Silent source')
        for snr in (-18, -12, -6, 0, 6):
            scaled = noise * torch.sqrt(clean_power / (noise_power * 10**(snr/10)))
            mixture = clean + scaled
            # Floating-point tensors support amplitudes above +/-1. No PCM
            # writing, clipping, per-level normalization, or gain filtering.
            sample_id = len(rows)
            path = output / f'{sample_id:05d}.pt'
            torch.save(dict(clean=convert(clean), noisy=convert(mixture)), path)
            achieved = float(10*torch.log10(clean_power/scaled.square().mean()))
            if abs(achieved-snr) > 1e-3: raise ValueError('Incorrect SNR')
            rows.append(dict(sample_id=sample_id, split='test', state=row.state,
                noise_class=row.noise_class, snr_db=snr, achieved_snr_db=achieved,
                clean_source_path=row.clean_source_path, noise_source_path=row.noise_source_path,
                noise_crop_start_sample=int(row.noise_crop_start_sample), mixture_peak=float(mixture.abs().max()),
                tensor_path=str(path)))
    pd.DataFrame(rows).to_csv(HERE / 'severity_manifest.csv', index=False)
    print(f'Existing pairs: {len(source)}. Severity pairs: {len(rows)} from {len(test)} source clips.', flush=True)


if __name__ == '__main__': main()
