"""Prepare a fixed Data A Gaussian-noise benchmark for the existing 3 s PF frontend.

This is our experiment on the public 60 s recordings, not Liu et al.'s
undocumented 18.75 s excerpt selection. Original .mat files are untouched.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dataset_a_acoustic"
OUTPUT = HERE / "dataset_a_pf_44k"
ORIGINAL_RATE = 51200
TARGET_RATE = 44100
CLIP_SECONDS = 3
N_FFT = 2048
HOP = 512
N_MELS = 128
LOG_EPS = 1e-6
SEED = 42
SNR_LEVELS = tuple(range(-20, 21, 5))
STATES = {
    "0Nm_Normal.mat": "normal",
    "0Nm_BPFI_03.mat": "inner_0p3",
    "0Nm_BPFI_10.mat": "inner_1p0",
    "0Nm_BPFO_03.mat": "outer_0p3",
    "0Nm_BPFO_10.mat": "outer_1p0",
}


def assigned_split(clip_index):
    # Contiguous regions per source file with a 3 s gap at each boundary.
    if 0 <= clip_index <= 12:
        return "train"
    if clip_index == 13 or clip_index == 17:
        return "guard"
    if 14 <= clip_index <= 16:
        return "validation"
    if 18 <= clip_index <= 19:
        return "test"
    raise ValueError(clip_index)


def main():
    torch.set_num_threads(1)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Output directory is not empty; refusing to overwrite: {OUTPUT}")
    if set(p.name for p in SOURCE.glob("*.mat")) != set(STATES):
        raise ValueError("Expected exactly the five published no-load acoustic files")

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_RATE, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, power=2.0,
    )
    source_details = []
    clips = []
    for file_index, (filename, state) in enumerate(STATES.items()):
        source = SOURCE / filename
        item = loadmat(source, squeeze_me=True, struct_as_record=False)["Signal"]
        original = np.asarray(item.y_values.values, dtype=np.float32).reshape(-1)
        if len(original) != ORIGINAL_RATE * 60:
            raise ValueError(f"Expected a 60 s source: {source}")
        if not np.isclose(float(item.x_values.increment), 1 / ORIGINAL_RATE, atol=1e-12, rtol=0):
            raise ValueError(f"Unexpected source sampling interval: {source}")
        if not np.isfinite(original).all():
            raise ValueError(f"Source contains non-finite values: {source}")
        resampled = torchaudio.functional.resample(
            torch.from_numpy(original), ORIGINAL_RATE, TARGET_RATE,
            lowpass_filter_width=64, rolloff=0.99, resampling_method="sinc_interp_kaiser",
        ).numpy()
        if len(resampled) != TARGET_RATE * 60:
            raise ValueError(f"Resampled duration changed: {source}")
        source_details.append(dict(
            path=str(source.resolve()), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            state=state, sample_rate=ORIGINAL_RATE, original_samples=len(original),
            resampled_samples=len(resampled),
        ))
        for clip_index in range(20):
            split = assigned_split(clip_index)
            start = clip_index * TARGET_RATE * CLIP_SECONDS
            waveform = resampled[start:start + TARGET_RATE * CLIP_SECONDS].copy()
            if len(waveform) != TARGET_RATE * CLIP_SECONDS:
                raise ValueError("Incomplete clip")
            clip_id = f"{state}_{clip_index:02d}"
            clean_path = OUTPUT / "clean_wav" / f"{clip_id}.wav"
            clean_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(clean_path, waveform, TARGET_RATE, subtype="FLOAT")
            logmel = torch.log(mel_transform(torch.from_numpy(waveform)) + LOG_EPS)
            if tuple(logmel.shape) != (128, 259):
                raise ValueError(f"PF shape mismatch: {clip_id}, {tuple(logmel.shape)}")
            clips.append(dict(
                source_file=filename, source_sha256=source_details[-1]["sha256"],
                state=state, clip_index=clip_index, clip_id=clip_id,
                split=split, start_seconds=clip_index * CLIP_SECONDS,
                end_seconds=(clip_index + 1) * CLIP_SECONDS,
                clean_wav=str(clean_path.resolve()), waveform=waveform,
                clean_logmel=logmel,
            ))
        print(f"Resampled and clipped {filename}: 20 x 3 s", flush=True)

    train_mel = torch.stack([c["clean_logmel"] for c in clips if c["split"] == "train"])
    mean, std = float(train_mel.mean()), float(train_mel.std(unbiased=False))
    if not np.isfinite(mean + std) or std <= 0:
        raise ValueError("Invalid training-only log-Mel normalization")

    clip_rows = []
    pair_rows = []
    for c in clips:
        clip_rows.append({k: c[k] for k in (
            "source_file", "source_sha256", "state", "clip_index", "clip_id",
            "split", "start_seconds", "end_seconds", "clean_wav",
        )})
        if c["split"] == "guard":
            continue
        clean = c["waveform"]
        clean_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
        if clean_rms <= 0:
            raise ValueError(f"Silent clean clip: {c['clip_id']}")
        clean_norm = (c["clean_logmel"] - mean) / std
        for snr_index, snr in enumerate(SNR_LEVELS):
            rng = np.random.default_rng(np.random.SeedSequence([
                SEED, list(STATES).index(c["source_file"]), c["clip_index"], snr_index,
            ]))
            noise = rng.standard_normal(len(clean)).astype(np.float32)
            noise /= np.sqrt(np.mean(noise.astype(np.float64) ** 2))
            noise *= clean_rms / (10 ** (snr / 20))
            noisy = clean + noise
            achieved = 10 * np.log10(
                np.mean(clean.astype(np.float64) ** 2) /
                np.mean((noisy - clean).astype(np.float64) ** 2)
            )
            if abs(achieved - snr) > 0.001:
                raise ValueError(f"Noise mixing SNR mismatch: {c['clip_id']} at {snr} dB")
            pair_id = len(pair_rows)
            noisy_path = OUTPUT / "noisy_wav" / c["split"] / f"pair_{pair_id:06d}.wav"
            noisy_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(noisy_path, noisy, TARGET_RATE, subtype="FLOAT")
            noisy_logmel = torch.log(mel_transform(torch.from_numpy(noisy)) + LOG_EPS)
            tensor_path = OUTPUT / "mel_pairs" / c["split"] / f"pair_{pair_id:06d}.pt"
            tensor_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(
                pair_id=pair_id, split=c["split"], state=c["state"],
                noise_class="gaussian_white", snr_db=float(snr),
                clean=clean_norm, noisy=(noisy_logmel - mean) / std,
                clean_wav=c["clean_wav"], noisy_wav=str(noisy_path.resolve()),
                sample_rate=TARGET_RATE, n_fft=N_FFT, hop_length=HOP,
                n_mels=N_MELS, normalization_mean=mean, normalization_std=std,
            ), tensor_path)
            pair_rows.append(dict(
                pair_id=pair_id, split=c["split"], state=c["state"],
                noise_class="gaussian_white", snr_db=float(snr),
                achieved_snr_db=float(achieved), source_file=c["source_file"],
                clip_id=c["clip_id"], clip_index=c["clip_index"],
                start_seconds=c["start_seconds"], end_seconds=c["end_seconds"],
                clean_wav=c["clean_wav"], noisy_wav=str(noisy_path.resolve()),
                tensor_path=str(tensor_path.resolve()),
                mel_frequency_bins=N_MELS, mel_time_frames=259,
            ))
    pd.DataFrame(clip_rows).to_csv(OUTPUT / "clips.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUTPUT / "mel_pairs_manifest.csv", index=False)
    (OUTPUT / "mel_normalization_stats.json").write_text(json.dumps(dict(
        global_mean=mean, global_std=std, training_clips=len(train_mel),
        source="Clean training clips only; each unique clean clip counted once",
    ), indent=2) + "\n")
    (OUTPUT / "dataset_config.json").write_text(json.dumps(dict(
        experiment="Our Data A full-recording benchmark; not the paper's unknown 18.75 s excerpts",
        sources=source_details, seed=SEED, snr_levels_db=SNR_LEVELS,
        clip_seconds=CLIP_SECONDS, original_rate=ORIGINAL_RATE, target_rate=TARGET_RATE,
        resampling="torchaudio.functional.resample, sinc_interp_kaiser, lowpass_filter_width=64, rolloff=0.99; full 60 s resampled before clipping",
        split_rule="Per source: clips 0-12 train, 13 guard, 14-16 validation, 17 guard, 18-19 test",
        gaussian_noise="One independent standard-normal draw per clean clip and SNR, scaled to requested RMS SNR; no peak clipping; float WAV",
        logmel="TorchAudio MelSpectrogram, FFT 2048, hop 512, 128 bins, power 2, log(mel + 1e-6)",
        total_clean_clips=len(clips), total_pairs=len(pair_rows),
    ), indent=2) + "\n")
    print(pd.DataFrame(pair_rows).groupby("split").size().to_string())
    print(f"Saved {len(clips)} clean clips and {len(pair_rows)} pairs in {OUTPUT}")


if __name__ == "__main__":
    main()
