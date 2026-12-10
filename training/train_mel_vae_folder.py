import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader

from mel_vae_model import SmallMelVAE


class MelFolderDataset(Dataset):
    def __init__(self, wav_dir, sr=48000, n_mels=128, n_fft=2048, hop_length=512, target_frames=1024):
        self.wav_files = sorted(Path(wav_dir).glob("*.wav"))
        self.sr = sr
        self.target_frames = target_frames

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )

        if len(self.wav_files) == 0:
            raise ValueError(f"No wav files found in {wav_dir}")

    def __len__(self):
        return len(self.wav_files)

    def load_audio(self, wav_path):
        wav, sr = torchaudio.load(wav_path)

        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)

        wav = wav.mean(dim=0, keepdim=True)
        return wav

    def pad_or_crop(self, mel):
        # mel: [1, 128, time]
        t = mel.shape[-1]

        if t < self.target_frames:
            mel = F.pad(mel, (0, self.target_frames - t))
        elif t > self.target_frames:
            mel = mel[:, :, :self.target_frames]

        return mel

    def __getitem__(self, idx):
        wav_path = self.wav_files[idx]
        wav = self.load_audio(wav_path)

        mel = self.mel_transform(wav)
        mel = torch.log(mel + 1e-6)
        mel = self.pad_or_crop(mel)

        return mel, str(wav_path)


def compute_dataset_stats(dataset):
    all_sum = 0.0
    all_sq_sum = 0.0
    all_count = 0

    for mel, _ in dataset:
        all_sum += mel.sum()
        all_sq_sum += (mel ** 2).sum()
        all_count += mel.numel()

    mean = all_sum / all_count
    var = all_sq_sum / all_count - mean ** 2
    std = torch.sqrt(var).clamp(min=1e-6)

    return mean, std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--checkpoint_out", default="outputs/small_mel_vae_folder.pt")
    parser.add_argument("--recon_dir", default="outputs/mel_vae_folder_recons")
    parser.add_argument("--sr", type=int, default=48000)
    parser.add_argument("--target_frames", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = MelFolderDataset(
        wav_dir=args.wav_dir,
        sr=args.sr,
        target_frames=args.target_frames,
    )

    print("Number of wav files:", len(dataset))
    print("Computing dataset mean/std...")
    mel_mean, mel_std = compute_dataset_stats(dataset)

    print("mel_mean:", mel_mean.item())
    print("mel_std:", mel_std.item())

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = SmallMelVAE(latent_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        epoch_loss = 0.0

        for mel, _ in loader:
            # mel: [B,1,128,target_frames]
            mel = mel.to(device)
            mel_norm = (mel - mel_mean.to(device)) / mel_std.to(device)

            recon, z = model(mel_norm)
            recon = recon[:, :, :mel_norm.shape[2], :mel_norm.shape[3]]

            loss = F.mse_loss(recon, mel_norm)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)

        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch}, loss={avg_loss:.6f}, latent_shape={tuple(z.shape)}")

    checkpoint_path = Path(args.checkpoint_out)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mel_mean": mel_mean.cpu(),
            "mel_std": mel_std.cpu(),
            "sample_rate": args.sr,
            "target_frames": args.target_frames,
            "latent_shape_example": tuple(z.shape),
            "notes": "SmallMelVAE trained on folder of mel spectrograms.",
        },
        checkpoint_path,
    )

    print("Saved checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()