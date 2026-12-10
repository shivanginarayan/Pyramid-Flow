"""Prepare all official noisy IDMT recordings without paired clean targets."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATES = {'engine1_good': 'good', 'engine2_broken': 'broken', 'engine3_heavyload': 'heavyload'}


def main():
    torch.set_num_threads(2)
    stats_path = ROOT / 'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json'
    stats = json.loads(stats_path.read_text())
    if (stats['sample_rate'], stats['n_fft'], stats['hop_length'], stats['n_mels'], stats['power'], stats['log_epsilon']) != (44100, 2048, 512, 128, 2.0, 1e-6):
        raise ValueError('Frontend differs from frozen model training')
    transform = torchaudio.transforms.MelSpectrogram(sample_rate=44100, n_fft=2048, hop_length=512, n_mels=128, power=2.0)
    folder = HERE / 'inputs'
    folder.mkdir(exist_ok=True)
    rows, audit = [], []
    sources = sorted((ROOT / 'datasets/idmt_isa_electric_engine/extracted/test').glob('*/*.wav'))
    if len(sources) != 27: raise ValueError(f'Expected 27 noisy test recordings, got {len(sources)}')
    for path in sources:
        waveform, rate = torchaudio.load(path)
        if rate != 44100 or waveform.shape[0] != 1: raise ValueError(f'Unexpected recording format: {path}')
        recording = path.parent.name + '/' + path.stem
        state = STATES[path.parent.name]
        frames = 3 * rate
        n = waveform.shape[-1] // frames
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        audit.append(dict(recording=recording, source_path=str(path), sha256=source_hash,
                          samples=waveform.shape[-1], full_clips=n, dropped_tail_samples=waveform.shape[-1] % frames))
        for index in range(n):
            sample_id = len(rows)
            clip = waveform[:, index*frames:(index+1)*frames]
            mel = ((torch.log(transform(clip) + 1e-6)-stats['global_mean']) / stats['global_std']).squeeze(0)
            if mel.shape != (128, 259) or not torch.isfinite(mel).all(): raise ValueError('Invalid Mel')
            target = folder / f'{sample_id:05d}.npy'
            np.save(target, mel.numpy())
            rows.append(dict(sample_id=sample_id, recording=recording, source_path=str(path),
                             engine=path.parent.name, state=state, noise_condition=path.stem,
                             noise_family=('talking' if path.stem.startswith('talking') else
                                           'atmo' if path.stem.startswith('atmo') else path.stem),
                             clip_index=index, start_sample=index*frames, frames=frames,
                             input_path=str(target)))
        print(f'{recording}: {n} clips', flush=True)
    if len(rows) != 2021: raise ValueError(f'Unexpected clip count: {len(rows)}')
    pd.DataFrame(rows).to_csv(HERE / 'manifest.csv', index=False)
    pd.DataFrame(audit).to_csv(HERE / 'recording_audit.csv', index=False)
    (HERE / 'frontend.json').write_text(json.dumps(dict(stats=stats, stats_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
        note='Existing training normalization; no new scaling, fitting, mixing, or paired clean targets.'), indent=2))
    print(f'Prepared {len(rows)} clips from {len(sources)} recordings', flush=True)


if __name__ == '__main__': main()
