import csv
from pathlib import Path

import torch
import torchaudio
import torch.nn.functional as F


clean_dir = Path("finetune_data/bark/decoded_direct24_reconstruction")
noisy_dir = Path("finetune_data/bark/noisy_bark_wavs")
denoised_dir = Path("outputs/denoised_bark_outputs")

out_csv = Path("outputs/bark_denoising_eval.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)


def load_wav(path):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0, keepdim=True)  # mono
    return wav, sr


def match_length(a, b, c):
    min_len = min(a.shape[-1], b.shape[-1], c.shape[-1])
    return a[..., :min_len], b[..., :min_len], c[..., :min_len]


def rms(x):
    return torch.sqrt(torch.mean(x ** 2) + 1e-8).item()


def mse(a, b):
    return torch.mean((a - b) ** 2).item()


def snr_like(clean, test):
    """
    Simple SNR-style score:
    higher is better.
    """
    signal_power = torch.mean(clean ** 2) + 1e-8
    noise_power = torch.mean((clean - test) ** 2) + 1e-8
    return (10 * torch.log10(signal_power / noise_power)).item()


def make_mel(wav, sr):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128,
    )
    mel = mel_transform(wav)
    mel = torch.log(mel + 1e-6)
    return mel


rows = []

clean_files = sorted(clean_dir.glob("*.wav"))

print(f"Clean files: {len(clean_files)}")

for clean_path in clean_files:
    base = clean_path.stem

    noisy_path = noisy_dir / clean_path.name
    denoised_path = denoised_dir / f"{base}_denoised.wav"

    if not noisy_path.exists():
        print(f"[SKIP] missing noisy: {noisy_path}")
        continue

    if not denoised_path.exists():
        print(f"[SKIP] missing denoised: {denoised_path}")
        continue

    clean_wav, clean_sr = load_wav(clean_path)
    noisy_wav, noisy_sr = load_wav(noisy_path)
    denoised_wav, denoised_sr = load_wav(denoised_path)

    if clean_sr != noisy_sr or clean_sr != denoised_sr:
        print(f"[WARN] sample rate mismatch for {base}: clean={clean_sr}, noisy={noisy_sr}, denoised={denoised_sr}")

    clean_wav, noisy_wav, denoised_wav = match_length(clean_wav, noisy_wav, denoised_wav)

    waveform_mse_noisy = mse(clean_wav, noisy_wav)
    waveform_mse_denoised = mse(clean_wav, denoised_wav)

    waveform_snr_noisy = snr_like(clean_wav, noisy_wav)
    waveform_snr_denoised = snr_like(clean_wav, denoised_wav)

    clean_mel = make_mel(clean_wav, clean_sr)
    noisy_mel = make_mel(noisy_wav, clean_sr)
    denoised_mel = make_mel(denoised_wav, clean_sr)

    # Match mel time length.
    min_t = min(clean_mel.shape[-1], noisy_mel.shape[-1], denoised_mel.shape[-1])
    clean_mel = clean_mel[..., :min_t]
    noisy_mel = noisy_mel[..., :min_t]
    denoised_mel = denoised_mel[..., :min_t]

    mel_mse_noisy = mse(clean_mel, noisy_mel)
    mel_mse_denoised = mse(clean_mel, denoised_mel)

    improved_waveform = waveform_mse_denoised < waveform_mse_noisy
    improved_mel = mel_mse_denoised < mel_mse_noisy

    rows.append({
        "sample_id": base,
        "waveform_mse_noisy_vs_clean": waveform_mse_noisy,
        "waveform_mse_denoised_vs_clean": waveform_mse_denoised,
        "waveform_snr_noisy": waveform_snr_noisy,
        "waveform_snr_denoised": waveform_snr_denoised,
        "mel_mse_noisy_vs_clean": mel_mse_noisy,
        "mel_mse_denoised_vs_clean": mel_mse_denoised,
        "clean_rms": rms(clean_wav),
        "noisy_rms": rms(noisy_wav),
        "denoised_rms": rms(denoised_wav),
        "waveform_mse_improved": improved_waveform,
        "mel_mse_improved": improved_mel,
    })


if len(rows) == 0:
    raise RuntimeError("No matching clean/noisy/denoised files found.")

with out_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

num_waveform_improved = sum(row["waveform_mse_improved"] for row in rows)
num_mel_improved = sum(row["mel_mse_improved"] for row in rows)

avg_noisy_mel = sum(row["mel_mse_noisy_vs_clean"] for row in rows) / len(rows)
avg_denoised_mel = sum(row["mel_mse_denoised_vs_clean"] for row in rows) / len(rows)

avg_noisy_wave = sum(row["waveform_mse_noisy_vs_clean"] for row in rows) / len(rows)
avg_denoised_wave = sum(row["waveform_mse_denoised_vs_clean"] for row in rows) / len(rows)

avg_clean_rms = sum(row["clean_rms"] for row in rows) / len(rows)
avg_noisy_rms = sum(row["noisy_rms"] for row in rows) / len(rows)
avg_denoised_rms = sum(row["denoised_rms"] for row in rows) / len(rows)

print(f"Wrote: {out_csv}")
print(f"Samples evaluated: {len(rows)}")
print()
print("Waveform MSE lower is better:")
print(f"  noisy vs clean avg:    {avg_noisy_wave:.6f}")
print(f"  denoised vs clean avg: {avg_denoised_wave:.6f}")
print(f"  improved samples:      {num_waveform_improved}/{len(rows)}")
print()
print("Mel MSE lower is better:")
print(f"  noisy vs clean avg:    {avg_noisy_mel:.6f}")
print(f"  denoised vs clean avg: {avg_denoised_mel:.6f}")
print(f"  improved samples:      {num_mel_improved}/{len(rows)}")
print()
print("RMS loudness:")
print(f"  clean avg RMS:    {avg_clean_rms:.6f}")
print(f"  noisy avg RMS:    {avg_noisy_rms:.6f}")
print(f"  denoised avg RMS: {avg_denoised_rms:.6f}")
