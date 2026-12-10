import argparse
from pathlib import Path

import torch
import torchaudio


def make_noisy_audio(waveform, noise_amount):
    """
    Add simple soft random background noise.

    noise_amount is easy to understand:
    - 0.02 = very light noise
    - 0.05 = moderate noise
    - 0.10 = strong noise

    We scale the noise based on the audio's own loudness.
    """
    audio_loudness = waveform.pow(2).mean().sqrt().clamp(min=1e-6)
    random_noise = torch.randn_like(waveform) * audio_loudness * noise_amount
    noisy_waveform = waveform + random_noise

    # Avoid clipping outside valid audio range.
    noisy_waveform = noisy_waveform.clamp(-1.0, 1.0)
    return noisy_waveform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_wav_dir", required=True)
    parser.add_argument("--noisy_wav_dir", required=True)
    parser.add_argument("--noise_amount", type=float, default=0.05)
    args = parser.parse_args()

    clean_wav_dir = Path(args.clean_wav_dir)
    noisy_wav_dir = Path(args.noisy_wav_dir)
    noisy_wav_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(clean_wav_dir.glob("*.wav"))

    print(f"Clean wav folder: {clean_wav_dir}")
    print(f"Noisy wav folder: {noisy_wav_dir}")
    print(f"Number of wav files: {len(wav_files)}")
    print(f"Noise amount: {args.noise_amount}")

    for wav_path in wav_files:
        waveform, sample_rate = torchaudio.load(wav_path)

        noisy_waveform = make_noisy_audio(
            waveform=waveform,
            noise_amount=args.noise_amount,
        )

        out_path = noisy_wav_dir / wav_path.name
        torchaudio.save(str(out_path), noisy_waveform.cpu(), sample_rate)

        print(f"saved: {out_path}")

    print("Done creating noisy bark wavs.")


if __name__ == "__main__":
    main()
