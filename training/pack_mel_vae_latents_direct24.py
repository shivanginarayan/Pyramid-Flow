import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from mel_vae_model import SmallMelVAE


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


def pad_time_to_multiple(mel, multiple=4):
    time_len = mel.shape[-1]
    pad_len = (multiple - time_len % multiple) % multiple
    if pad_len > 0:
        mel = F.pad(mel, (0, pad_len))
    return mel, time_len


def latent_to_pf_direct24(z):
    """
    z: [1, 16, freq_latent, time_latent], e.g. [1,16,32,137]

    Convert to PF shape:
    [1, 16, 16, 24, 40]
    where:
    C = 16
    T = 16 PF temporal slots
    H = 24 compressed frequency-like axis
    W = 40 compressed time-like axis
    """

    # Resize meaningful freq/time latent grid to 24x40
    z_resized = F.interpolate(
        z,
        size=(24, 40),
        mode="bilinear",
        align_corners=False,
    )  # [1,16,24,40]

    # Repeat across PF temporal dimension.
    # This is still a simplification, but much better than random flatten-pack.
    packed = z_resized.unsqueeze(2).repeat(1, 1, 16, 1, 1)  # [1,16,16,24,40]

    mask = torch.ones_like(packed)
    return packed, mask


def pack_one(wav_path, out_dir, model, checkpoint, device):
    wav_path = Path(wav_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav, sr = load_audio(wav_path)
    mel = wav_to_mel(wav, sr)
    mel, original_mel_time = pad_time_to_multiple(mel, multiple=4)

    mel_mean = checkpoint["mel_mean"].to(device)
    mel_std = checkpoint["mel_std"].to(device)

    mel_norm = (mel.to(device) - mel_mean) / mel_std
    mel_input = mel_norm.unsqueeze(0)  # [1,1,128,time]

    with torch.no_grad():
        z = model.encode(mel_input)  # [1,16,32,time/4]

    packed_audio, packed_audio_mask = latent_to_pf_direct24(z.cpu())

    save_obj = {
        "version": "mel_vae_pf_direct24_v1",
        "source_audio": str(wav_path),
        "sample_rate": sr,
        "source_num_samples": wav.shape[-1],
        "mel_shape": tuple(mel.shape),
        "original_mel_time": original_mel_time,
        "mel_mean": checkpoint["mel_mean"].cpu(),
        "mel_std": checkpoint["mel_std"].cpu(),
        "mel_vae_latent_shape": tuple(z.shape),
        "packed_audio": packed_audio,
        "packed_audio_mask": packed_audio_mask,
        "pf_shape": tuple(packed_audio.shape),
        "notes": "waveform -> mel -> SmallMelVAE latent -> resize freq/time grid to 24x40 -> repeat over PF temporal axis",
    }

    out_path = out_dir / f"{wav_path.stem}_melvae_direct24.pt"
    torch.save(save_obj, out_path)
    print("saved:", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--mel_vae_ckpt", required=True)
    parser.add_argument("--sr", type=int, default=48000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.mel_vae_ckpt, map_location=device)

    model = SmallMelVAE(latent_channels=16).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    wav_files = sorted(Path(args.wav_dir).glob("*.wav"))

    for wav_path in wav_files:
        pack_one(wav_path, args.out_dir, model, checkpoint, device)


if __name__ == "__main__":
    main()