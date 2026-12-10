import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T


class SmallMelVAE(nn.Module):
    def __init__(self, latent_channels=16):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),   # 128xT -> 64xT/2
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),  # -> 32xT/4
            nn.ReLU(),
            nn.Conv2d(64, latent_channels, 3, 1, 1),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 3, 1, 1),
        )

    def encode(self, mel):
        return self.encoder(mel)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, mel):
        z = self.encode(mel)
        recon = self.decode(z)
        return recon, z


def load_audio(wav_path, target_sr=48000):
    wav, sr = torchaudio.load(wav_path)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav.mean(dim=0, keepdim=True)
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
    mel = torch.log(mel + 1e-6)
    return mel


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

    return griffin_lim(spec)


def pad_time_to_multiple(mel, multiple=4):
    # mel: [1, n_mels, time]
    time_len = mel.shape[-1]
    pad_len = (multiple - time_len % multiple) % multiple
    if pad_len > 0:
        mel = F.pad(mel, (0, pad_len))
    return mel, time_len


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_wav", required=True)
    parser.add_argument("--output_wav", required=True)
    parser.add_argument("--checkpoint_out", default="outputs/small_mel_vae.pt")
    parser.add_argument("--sr", type=int, default=48000)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    wav, sr = load_audio(args.input_wav, args.sr)
    mel = wav_to_mel(wav, sr)
    mel, original_time_len = pad_time_to_multiple(mel, multiple=4)

    # normalize for easier VAE training
    mel_mean = mel.mean()
    mel_std = mel.std().clamp(min=1e-6)
    mel_norm = (mel - mel_mean) / mel_std

    # [1, n_mels, time] -> [B, C, H, W]
    mel_input = mel_norm.unsqueeze(0).to(device)

    model = SmallMelVAE(latent_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("Input mel shape:", tuple(mel_input.shape))

    for step in range(args.steps):
        recon, z = model(mel_input)

        # match size if needed
        recon = recon[:, :, : mel_input.shape[2], : mel_input.shape[3]]

        loss = F.mse_loss(recon, mel_input)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"step={step}, loss={loss.item():.6f}, latent_shape={tuple(z.shape)}")

    with torch.no_grad():
        recon, z = model(mel_input)
        recon = recon[:, :, : mel_input.shape[2], : mel_input.shape[3]]

    recon_mel = recon.squeeze(0).cpu() * mel_std + mel_mean
    recon_mel = recon_mel[:, :, :original_time_len]

    recon_wav = mel_to_wav_griffinlim(recon_mel, sr)

    output_path = Path(args.output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), recon_wav, sr)

    checkpoint_path = Path(args.checkpoint_out)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mel_mean": mel_mean.cpu(),
            "mel_std": mel_std.cpu(),
            "latent_shape": tuple(z.shape),
            "sample_rate": sr,
        },
        checkpoint_path,
    )

    print("Saved reconstructed wav:", output_path)
    print("Saved VAE checkpoint:", checkpoint_path)
    print("Final latent shape:", tuple(z.shape))


if __name__ == "__main__":
    main()