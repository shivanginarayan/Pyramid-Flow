from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torchaudio

from config import (
    PROJECT_ROOT,
    PAIR_MANIFEST,
    MEL_MANIFEST,
    NORM_STATS,
    PF_TEST_RESULTS,
    SAMPLE_RATE,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
    LOG_EPS,
)

from common import (
    find_col,
    resolve_path,
    load_audio,
    waveform_to_norm_logmel,
    CLEAN_COLS,
    NOISY_COLS,
)


# ============================================================
# EXACT NORMALIZATION STATS USED BY PF
# ============================================================

with open(NORM_STATS, "r") as f:
    stats = json.load(f)

PF_MEAN = float(stats["global_mean"])
PF_STD = float(stats["global_std"])

print("Exact PF normalization:")
print("mean =", PF_MEAN)
print("std  =", PF_STD)


# ============================================================
# EXACT TORCHAUDIO MEL FRONTEND USED TO CREATE PF TENSORS
# ============================================================

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    power=2.0,
)


def torchaudio_norm_logmel(path):
    wav, sr = torchaudio.load(str(path))

    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(
            wav,
            sr,
            SAMPLE_RATE,
        )

    wav = wav.mean(dim=0, keepdim=True)

    target_len = SAMPLE_RATE * 3

    if wav.shape[-1] < target_len:
        wav = torch.nn.functional.pad(
            wav,
            (0, target_len - wav.shape[-1]),
        )

    elif wav.shape[-1] > target_len:
        wav = wav[..., :target_len]

    mel = mel_transform(wav)

    logmel = torch.log(
        mel + LOG_EPS
    )

    norm = (
        logmel - PF_MEAN
    ) / PF_STD

    return norm.squeeze(0).float()


def mse(a, b):
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()

    if torch.is_tensor(b):
        b = b.detach().cpu().numpy()

    return float(
        np.mean(
            (
                np.asarray(a, dtype=np.float64)
                - np.asarray(b, dtype=np.float64)
            ) ** 2
        )
    )


# ============================================================
# LOAD MANIFESTS
# ============================================================

pair_df = pd.read_csv(
    PAIR_MANIFEST
)

pair_df = pair_df[
    pair_df["split"].astype(str).str.lower()
    == "test"
].copy()

pair_df = pair_df.reset_index(drop=True)


mel_df = pd.read_csv(
    MEL_MANIFEST
)

mel_df = mel_df[
    mel_df["split"].astype(str).str.lower()
    == "test"
].copy()

mel_df = mel_df.reset_index(drop=True)


pf_df = pd.read_csv(
    PF_TEST_RESULTS
)


print()
print("Counts:")
print("pair manifest:", len(pair_df))
print("mel manifest :", len(mel_df))
print("PF results   :", len(pf_df))


# ============================================================
# REQUIRE PAIR IDS
# ============================================================

if "pair_id" not in pair_df.columns:
    raise RuntimeError(
        "pairs_manifest_pf.csv has no pair_id column"
    )

if "pair_id" not in mel_df.columns:
    raise RuntimeError(
        "mel_pairs_manifest.csv has no pair_id column"
    )

if "pair_id" not in pf_df.columns:
    raise RuntimeError(
        "PF test_results.csv has no pair_id column"
    )


clean_col = find_col(
    pair_df,
    CLEAN_COLS,
)

noisy_col = find_col(
    pair_df,
    NOISY_COLS,
)


pair_lookup = (
    pair_df.set_index("pair_id")
)

mel_lookup = (
    mel_df.set_index("pair_id")
)

pf_lookup = (
    pf_df.set_index("pair_id")
)


# ============================================================
# AUDIT EVERY TEST PAIR
# ============================================================

rows = []


common_ids = sorted(
    set(pair_lookup.index)
    & set(mel_lookup.index)
    & set(pf_lookup.index)
)

print()
print(
    "Common pair IDs:",
    len(common_ids),
)


for pair_id in common_ids:

    pair_row = pair_lookup.loc[
        pair_id
    ]

    mel_row = mel_lookup.loc[
        pair_id
    ]

    pf_row = pf_lookup.loc[
        pair_id
    ]


    # --------------------------------------------------------
    # A. STORED PF MEL TENSORS
    # --------------------------------------------------------

    obj = torch.load(
        mel_row["tensor_path"],
        map_location="cpu",
    )

    clean_stored = obj[
        "clean"
    ].float()

    noisy_stored = obj[
        "noisy"
    ].float()

    stored_mse = mse(
        noisy_stored,
        clean_stored,
    )


    # --------------------------------------------------------
    # B. RECOMPUTE FROM WAV WITH TORCHAUDIO
    #    This should match PF preprocessing.
    # --------------------------------------------------------

    clean_path = resolve_path(
        pair_row[clean_col]
    )

    noisy_path = resolve_path(
        pair_row[noisy_col]
    )

    clean_ta = torchaudio_norm_logmel(
        clean_path
    )

    noisy_ta = torchaudio_norm_logmel(
        noisy_path
    )

    torchaudio_mse = mse(
        noisy_ta,
        clean_ta,
    )


    # --------------------------------------------------------
    # C. CURRENT BASELINE LIBROSA FRONTEND
    # --------------------------------------------------------

    clean_librosa = (
        waveform_to_norm_logmel(
            load_audio(clean_path)
        )
    )

    noisy_librosa = (
        waveform_to_norm_logmel(
            load_audio(noisy_path)
        )
    )

    librosa_mse = mse(
        noisy_librosa,
        clean_librosa,
    )


    # --------------------------------------------------------
    # D. BASELINE MSE SAVED BY PF EVALUATOR
    # --------------------------------------------------------

    pf_baseline_mse = float(
        pf_row["baseline_mse"]
    )


    rows.append(
        {
            "pair_id": int(pair_id),
            "stored_tensor_mse": stored_mse,
            "torchaudio_wav_mse": torchaudio_mse,
            "librosa_wav_mse": librosa_mse,
            "pf_results_baseline_mse": (
                pf_baseline_mse
            ),
            "stored_vs_pf_diff": (
                stored_mse
                - pf_baseline_mse
            ),
            "torchaudio_vs_stored_diff": (
                torchaudio_mse
                - stored_mse
            ),
            "librosa_vs_stored_diff": (
                librosa_mse
                - stored_mse
            ),
        }
    )


audit = pd.DataFrame(rows)


# ============================================================
# REPORT
# ============================================================

print()
print("======================================")
print("MEAN BASELINE MSE")
print("======================================")

for col in [
    "stored_tensor_mse",
    "torchaudio_wav_mse",
    "librosa_wav_mse",
    "pf_results_baseline_mse",
]:
    print(
        f"{col:28s}",
        f"{audit[col].mean():.9f}",
    )


print()
print("======================================")
print("MEAN ABSOLUTE DIFFERENCES")
print("======================================")

for col in [
    "stored_vs_pf_diff",
    "torchaudio_vs_stored_diff",
    "librosa_vs_stored_diff",
]:
    print(
        f"{col:28s}",
        f"{audit[col].abs().mean():.9f}",
    )


print()
print("======================================")
print("MAX ABSOLUTE DIFFERENCES")
print("======================================")

for col in [
    "stored_vs_pf_diff",
    "torchaudio_vs_stored_diff",
    "librosa_vs_stored_diff",
]:
    print(
        f"{col:28s}",
        f"{audit[col].abs().max():.9f}",
    )


print()
print("First 10 rows:")
print(
    audit.head(10).to_string(
        index=False
    )
)


output = (
    PROJECT_ROOT
    / "machinery_denoising_experiments"
    / "baseline_mse_audit.csv"
)

audit.to_csv(
    output,
    index=False,
)

print()
print("Saved:", output)
