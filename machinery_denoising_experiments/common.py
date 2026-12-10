import time
from pathlib import Path
import json
import torch
import torchaudio
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from config import (
    PAIR_MANIFEST, OUTPUT_ROOT, SAMPLE_RATE, NUM_SAMPLES, N_FFT, HOP_LENGTH,
    N_MELS, LOG_EPS, GLOBAL_LOGMEL_MEAN, GLOBAL_LOGMEL_STD, NORM_STATS,
)

CLEAN_COLS = [
    "clean_output_path", "clean_source_path", "clean_path", "clean_wav", "clean_wav_path", 
    "target_path", "target_wav", "clean_file", "clean_filepath", "target",
]
NOISY_COLS = [
    "noisy_output_path", "noisy_path", "noisy_wav", "noisy_wav_path",
    "input_path", "mixture_path", "mixed_path", "noisy_file", "noisy_filepath", "input",
]
SPLIT_COLS = ['split','dataset_split','set']
SNR_COLS = ['snr','snr_db','requested_snr_db','target_snr_db']
STATE_COLS = ['motor_state','state','condition','label','motor_condition']
NOISE_CLASS_COLS = ['noise_class','noise_type','noise_label','noise_category']


def find_col(df, candidates, required=True):
    lower_map = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    for col in df.columns:
        lc = str(col).lower()
        if any(c.lower() in lc for c in candidates):
            return col
    if required:
        raise KeyError(f'Could not find {candidates} in columns: {list(df.columns)}')
    return None


def load_pairs(split='test'):
    df = pd.read_csv(PAIR_MANIFEST)
    split_col = find_col(df, SPLIT_COLS, required=False)
    if split_col is not None and split is not None:
        aliases = {'validation': {'validation','val'}, 'val': {'validation','val'}}
        wanted = aliases.get(split.lower(), {split.lower()})
        df = df[df[split_col].astype(str).str.lower().isin(wanted)].copy()
    df = df.reset_index(drop=True)
    df['sample_id'] = np.arange(len(df), dtype=int)
    return df


def resolve_path(value, manifest_path=PAIR_MANIFEST):
    p = Path(str(value)).expanduser()
    if p.is_absolute():
        return p
    return manifest_path.parent / p


def load_audio(path):
    waveform, sr = torchaudio.load(
        str(path)
    )

    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE,
        )

    waveform = waveform.mean(
        dim=0
    )

    y = waveform.cpu().numpy().astype(
        np.float32
    )

    return match_length(y)


def match_length(y):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) < NUM_SAMPLES:
        y = np.pad(y, (0, NUM_SAMPLES-len(y)))
    elif len(y) > NUM_SAMPLES:
        y = y[:NUM_SAMPLES]
    return y


def waveform_to_logmel(y):
    mel = librosa.feature.melspectrogram(
        y=match_length(y), sr=SAMPLE_RATE,
        n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, power=2.0, center=True,
    )
    logmel = np.log(mel + LOG_EPS).astype(np.float32)
    if logmel.shape[1] > 259:
        logmel = logmel[:, :259]
    elif logmel.shape[1] < 259:
        logmel = np.pad(logmel, ((0,0),(0,259-logmel.shape[1])), mode='edge')
    return logmel


def normalize_logmel(logmel):
    return ((logmel - GLOBAL_LOGMEL_MEAN) / GLOBAL_LOGMEL_STD).astype(np.float32)


# def waveform_to_norm_logmel(y):
#     return normalize_logmel(waveform_to_logmel(y))

# ============================================================
# EXACT PF MEL FRONTEND
# ============================================================

with open(NORM_STATS, "r") as f:
    _pf_stats = json.load(f)

PF_NORM_MEAN = float(
    _pf_stats["global_mean"]
)

PF_NORM_STD = float(
    _pf_stats["global_std"]
)


_PF_MEL_TRANSFORM = (
    torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
)


def waveform_to_norm_logmel(waveform):
    """
    Convert waveform to the EXACT normalized log-mel
    representation used by the PF training pipeline.

    Input:
        waveform: numpy array or torch tensor, mono

    Output:
        numpy array [128, 259]
    """

    if isinstance(waveform, np.ndarray):
        waveform = torch.from_numpy(
            waveform
        )

    waveform = waveform.float()

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if waveform.ndim != 2:
        raise ValueError(
            f"Expected waveform [1,T] or [T], "
            f"got {tuple(waveform.shape)}"
        )

    # Convert stereo/multichannel to mono
    waveform = waveform.mean(
        dim=0,
        keepdim=True,
    )

    target_len = (
        SAMPLE_RATE * 3
    )

    if waveform.shape[-1] < target_len:
        waveform = torch.nn.functional.pad(
            waveform,
            (
                0,
                target_len
                - waveform.shape[-1],
            ),
        )

    elif waveform.shape[-1] > target_len:
        waveform = waveform[
            ...,
            :target_len,
        ]

    mel = _PF_MEL_TRANSFORM(
        waveform
    )

    logmel = torch.log(
        mel + LOG_EPS
    )

    norm = (
        logmel
        - PF_NORM_MEAN
    ) / PF_NORM_STD

    return (
        norm.squeeze(0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def mse(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean((a-b)**2))


def snr_db(clean, estimate):
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    n = min(len(clean), len(estimate))
    clean, estimate = clean[:n], estimate[:n]
    err = estimate-clean
    return float(10*np.log10((np.mean(clean**2)+1e-12)/(np.mean(err**2)+1e-12)))


def safe_audio(y):
    y = match_length(y)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y/peak if peak > 1 else y).astype(np.float32)


def output_dirs(method):
    base = OUTPUT_ROOT / method
    wav_dir = base / 'wav'
    mel_dir = base / 'norm_mel'
    wav_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)
    return base, wav_dir, mel_dir


def metadata_from_row(df, row):
    out = {}
    for name, candidates in [('snr_db',SNR_COLS),('motor_state',STATE_COLS),('noise_class',NOISE_CLASS_COLS)]:
        c = find_col(df, candidates, required=False)
        out[name] = row[c] if c is not None else None
    return out


def evaluate_waveform_method(df, method_name, denoise_fn):
    clean_col = find_col(df, CLEAN_COLS)
    noisy_col = find_col(df, NOISY_COLS)
    base, wav_dir, mel_dir = output_dirs(method_name)
    rows = []

    for i, row in df.iterrows():
        clean_path = resolve_path(row[clean_col])
        noisy_path = resolve_path(row[noisy_col])
        clean = load_audio(clean_path)
        noisy = load_audio(noisy_path)
        clean_mel = waveform_to_norm_logmel(clean)
        noisy_mel = waveform_to_norm_logmel(noisy)

        t0 = time.perf_counter()
        den = match_length(denoise_fn(noisy.copy()))
        elapsed = time.perf_counter() - t0
        den_mel = waveform_to_norm_logmel(den)

        sid = int(row['sample_id'])
        outwav = wav_dir / f'{sid:04d}.wav'
        outmel = mel_dir / f'{sid:04d}.npy'
        sf.write(outwav, safe_audio(den), SAMPLE_RATE)
        np.save(outmel, den_mel)

        noisy_mse = mse(noisy_mel, clean_mel)
        den_mse = mse(den_mel, clean_mel)
        noisy_snr = snr_db(clean, noisy)
        den_snr = snr_db(clean, den)
        rows.append({
            'sample_id': sid,
            'clean_path': str(clean_path),
            'noisy_path': str(noisy_path),
            **metadata_from_row(df, row),
            'noisy_mel_mse': noisy_mse,
            'denoised_mel_mse': den_mse,
            'mse_improvement': noisy_mse-den_mse,
            'noisy_snr_db': noisy_snr,
            'denoised_snr_db': den_snr,
            'snr_improvement_db': den_snr-noisy_snr,
            'runtime_sec': elapsed,
            'output_wav': str(outwav),
            'output_norm_mel': str(outmel),
        })
        if (i+1) % 20 == 0 or i+1 == len(df):
            print(f'[{method_name}] {i+1}/{len(df)}')

    res = pd.DataFrame(rows)
    res.to_csv(base/'results.csv', index=False)
    summarize_results(res, base/'summary.txt', method_name)
    return res


def summarize_results(res, out_path, method_name):
    lines = [
        f'Method: {method_name}',
        f'N: {len(res)}',
        f'Mean noisy normalized log-mel MSE: {res.noisy_mel_mse.mean():.6f}',
        f'Mean denoised normalized log-mel MSE: {res.denoised_mel_mse.mean():.6f}',
        f'Relative MSE reduction: {(1-res.denoised_mel_mse.mean()/res.noisy_mel_mse.mean())*100:.2f}%',
        f'Samples improved: {(res.denoised_mel_mse < res.noisy_mel_mse).sum()}/{len(res)}',
        f'Mean noisy waveform SNR: {res.noisy_snr_db.mean():.3f} dB',
        f'Mean denoised waveform SNR: {res.denoised_snr_db.mean():.3f} dB',
        f'Mean SNR improvement: {res.snr_improvement_db.mean():.3f} dB',
        f'Mean runtime/sample: {res.runtime_sec.mean():.6f} s',
    ]
    for group_col in ['snr_db','motor_state','noise_class']:
        if group_col in res.columns and res[group_col].notna().any():
            lines.append(f'\nBy {group_col}:')
            grp = res.groupby(group_col, dropna=False).agg(
                n=('sample_id','count'),
                noisy_mse=('noisy_mel_mse','mean'),
                denoised_mse=('denoised_mel_mse','mean'),
                snr_gain=('snr_improvement_db','mean'),
            )
            lines.append(grp.to_string())
    Path(out_path).write_text('\n'.join(lines))
    print('\n'.join(lines[:10]))
