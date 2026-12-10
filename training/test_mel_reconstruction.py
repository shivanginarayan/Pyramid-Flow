import argparse
from pathlib import Path

import torch
import torchaudio
import torchaudio.transforms as T


def load_audio(wav_path, target_sr=48000):
    wav, sr = torchaudio.load(wav_path)

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    wav = wav.mean(dim=0, keepdim=True)  # mono
    return wav, target_sr


def wav_to_mel(wav, sr, n_fft=2048, hop_length=512, n_mels=128):
    mel_transform = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )

    mel = mel_transform(wav)
    mel_db = torch.log(mel + 1e-6)
    return mel_db


def mel_to_wav_griffinlim(mel_db, sr, n_fft=2048, hop_length=512, n_iter=64):
    mel = torch.exp(mel_db) - 1e-6
    mel = torch.clamp(mel, min=0.0)

    inverse_mel = T.InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=mel.shape[1],
        sample_rate=sr,
    )

    spec = inverse_mel(mel)

    griffin_lim = T.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        n_iter=n_iter,
    )

    wav_recon = griffin_lim(spec)
    return wav_recon


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_wav", required=True)
    parser.add_argument("--output_wav", required=True)
    parser.add_argument("--sr", type=int, default=48000)
    args = parser.parse_args()

    wav, sr = load_audio(args.input_wav, args.sr)

    print("Original wav shape:", wav.shape)

    mel = wav_to_mel(wav, sr)

    print("Mel shape:", mel.shape)

    recon = mel_to_wav_griffinlim(mel, sr)

    print("Reconstructed wav shape:", recon.shape)

    output_path = Path(args.output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torchaudio.save(str(output_path), recon, sr)

    print("Saved reconstructed audio to:", output_path)


if __name__ == "__main__":
    main()