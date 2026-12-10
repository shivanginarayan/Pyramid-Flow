# training/pack_audio_mel_to_pf_direct24.py

import os
import json
import torch
import torchaudio
import torch.nn.functional as F
from pathlib import Path


TARGET_SHAPE = (1, 16, 16, 24, 40)  # [B, C, T, H, W]


def audio_to_mel(wav_path, sample_rate=48000, n_mels=384):
    waveform, sr = torchaudio.load(wav_path)

    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)

    # mono
    waveform = waveform.mean(dim=0, keepdim=True)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=2048,
        hop_length=512,
        n_mels=n_mels,
        power=2.0,
    )

    mel = mel_transform(waveform)  # [1, n_mels, time]
    mel = torch.log(mel + 1e-6)

    return mel, sample_rate, waveform.shape[-1]


def normalize_mel(mel):
    mean = mel.mean()
    std = mel.std().clamp(min=1e-6)
    mel_norm = (mel - mean) / std
    return mel_norm, mean, std


def mel_to_pf_tensor(mel_norm):
    """
    mel_norm: [1, n_mels, time]
    We convert it into a meaningful PF grid:
    frequency/time structure is preserved before PF downsampling.
    """

    # resize mel to [384, 640] because 16*24=384 and 16*40=640
    mel_grid = F.interpolate(
        mel_norm.unsqueeze(0),      # [1,1,n_mels,time]
        size=(384, 640),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)                    # [1,384,640]

    # reshape into [C,T,H,W] = [16,16,24,40]
    # frequency: 384 = 16 * 24
    # time:      640 = 16 * 40
    pf = mel_grid.reshape(1, 16, 24, 16, 40)
    pf = pf.permute(0, 1, 3, 2, 4)  # [1,16,16,24,40]

    mask = torch.ones_like(pf)

    return pf, mask


def pack_one(wav_path, out_dir):
    wav_path = Path(wav_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mel, sr, source_num_samples = audio_to_mel(wav_path)
    mel_norm, mean, std = normalize_mel(mel)
    packed_audio, packed_audio_mask = mel_to_pf_tensor(mel_norm)

    save_obj = {
        "version": "mel_pf_direct24_v1",
        "source_audio": str(wav_path),
        "sample_rate": sr,
        "source_num_samples": source_num_samples,
        "mel_shape": tuple(mel.shape),
        "packed_audio": packed_audio,
        "packed_audio_mask": packed_audio_mask,
        "mel_mean": mean,
        "mel_std": std,
        "pf_shape": tuple(packed_audio.shape),
        "notes": "Audio converted to mel spectrogram, resized to time-frequency grid, then reshaped into PF-compatible [1,16,16,24,40].",
    }

    out_path = out_dir / f"{wav_path.stem}_mel_pf_direct24.pt"
    torch.save(save_obj, out_path)
    print("saved:", out_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    wav_files = sorted(Path(args.wav_dir).glob("*.wav"))

    for wav_path in wav_files:
        pack_one(wav_path, args.out_dir)