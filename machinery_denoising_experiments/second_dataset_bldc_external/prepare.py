"""Construct a fixed external denoising pilot without training on this dataset."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PAIR_MANIFEST = PROJECT / "finetune_data/idmt_datasec_pairs/pairs_manifest.csv"
STATS = PROJECT / "finetune_data/idmt_datasec_pairs/mel_normalization_stats.json"
CLASSES = ("air compressor", "drill", "grinder", "jackhammer", "saw")
SNR_LEVELS = (-6, 0, 6)
SEED = 2026


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_mono_16k(path):
    signal, rate = torchaudio.load(str(path))
    if signal.ndim != 2 or signal.shape[1] == 0:
        raise ValueError(f"Invalid waveform {path}")
    signal = signal.mean(0)
    if rate != 16000:
        signal = torchaudio.functional.resample(signal, rate, 16000)
    return signal


def main():
    torch.set_num_threads(4)
    source = sorted((HERE / "recordings").glob("*/*/*.wav"))
    if len(source) != 43:
        raise ValueError(f"Expected 43 recordings, found {len(source)}")
    manifest = pd.read_csv(PAIR_MANIFEST)
    test = manifest[manifest.split == "test"]
    other = manifest[manifest.split.isin(["train", "validation"])]
    if set(test.noise_source_path) & set(other.noise_source_path):
        raise ValueError("Noise recording files overlap previous training or validation")
    choices = {name: sorted(test.loc[test.noise_class == name, "noise_source_path"].unique()) for name in CLASSES}
    if any(not entries for entries in choices.values()):
        raise ValueError("Missing workshop noise class")
    norm = json.loads(STATS.read_text())
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=44100, n_fft=2048,
            hop_length=512, n_mels=128, power=2.0)
    rng = np.random.RandomState(SEED)
    cache = {}
    rows = []
    out = HERE / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    for source_index, path in enumerate(source):
        condition, motor = path.parent.parent.name, path.parent.name
        original_info = torchaudio.info(str(path))
        clean = load_mono_16k(path)[:48000]
        if clean.numel() != 48000 or not torch.isfinite(clean).all():
            raise ValueError(f"Invalid or short recording: {path}")
        noise_class = CLASSES[source_index % len(CLASSES)]
        path_options = choices[noise_class]
        noise_path = path_options[int(rng.randint(len(path_options)))]
        if noise_path not in cache:
            cache[noise_path] = load_mono_16k(noise_path)
        raw_noise = cache[noise_path]
        if raw_noise.numel() < clean.numel():
            raise ValueError(f"Noise is too short: {noise_path}")
        start = int(rng.randint(raw_noise.numel() - clean.numel() + 1))
        noise = raw_noise[start:start + clean.numel()]
        clean_rms = clean.square().mean().sqrt()
        noise_rms = noise.square().mean().sqrt()
        if min(float(clean_rms), float(noise_rms)) < 1e-8:
            raise ValueError(f"Silent source or noise for {path}")
        for snr in SNR_LEVELS:
            scaled = noise * (clean_rms / (noise_rms * (10 ** (snr / 20))))
            mixture = clean + scaled
            peak = max(float(clean.abs().max()), float(mixture.abs().max()))
            gain = min(1.0, 0.99 / max(peak, 1e-8))
            clean_44 = torchaudio.functional.resample(clean * gain, 16000, 44100)
            noisy_44 = torchaudio.functional.resample(mixture * gain, 16000, 44100)
            def encode(x):
                z = (torch.log(mel(x) + 1e-6) - norm["global_mean"]) / norm["global_std"]
                if z.shape != (128, 259) or not torch.isfinite(z).all():
                    raise ValueError("Unexpected normalized Mel output")
                return z
            pair_id = len(rows)
            tensor_path = out / f"pair_{pair_id:04d}.pt"
            torch.save(dict(clean=encode(clean_44), noisy=encode(noisy_44)), tensor_path)
            rows.append(dict(pair_id=pair_id, source_id=source_index, condition=condition, motor=motor,
                             speed_label=path.stem, original_path=str(path), original_sha256=sha256(path),
                             original_sample_rate=original_info.sample_rate, original_channels=original_info.num_channels,
                             noise_class=noise_class, noise_source_path=noise_path, noise_source_sha256=sha256(noise_path),
                             noise_start_16k=start, snr_db=snr, common_gain=gain, tensor_path=str(tensor_path)))
        print(f"Prepared {source_index + 1}/{len(source)} recordings", flush=True)
    with (HERE / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} mixtures from {len(source)} recordings", flush=True)


if __name__ == "__main__":
    main()
