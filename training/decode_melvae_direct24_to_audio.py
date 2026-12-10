import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from mel_vae_model import SmallMelVAE


def pf_direct24_to_latent(packed_audio):
    """
    packed_audio: [1,16,16,24,40]
    Collapse PF temporal axis by averaging for reconstruction validation.
    Returns [1,16,24,40].
    """
    return packed_audio.mean(dim=2)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed_pt", required=True)
    parser.add_argument("--mel_vae_ckpt", required=True)
    parser.add_argument("--output_wav", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = torch.load(args.packed_pt, map_location="cpu")
    checkpoint = torch.load(args.mel_vae_ckpt, map_location=device)

    model = SmallMelVAE(latent_channels=16).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    packed_audio = data["packed_audio"].to(device)  # [1,16,16,24,40]
    z_24_40 = pf_direct24_to_latent(packed_audio)   # [1,16,24,40]

    # Decoder expects latent grid close to training latent shape.
    # Your first trained latent was [1,16,32,137], so resize back.
    original_latent_shape = data["mel_vae_latent_shape"]
    _, _, target_h, target_w = original_latent_shape

    z = F.interpolate(
        z_24_40,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )

    with torch.no_grad():
        recon_mel_norm = model.decode(z)

    mel_mean = data["mel_mean"].to(device)
    mel_std = data["mel_std"].to(device)

    recon_mel = recon_mel_norm.squeeze(0).cpu() * mel_std.cpu() + mel_mean.cpu()

    original_mel_time = data.get("original_mel_time", recon_mel.shape[-1])
    recon_mel = recon_mel[:, :, :original_mel_time]

    sr = data["sample_rate"]
    wav = mel_to_wav_griffinlim(recon_mel, sr)

    output_path = Path(args.output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torchaudio.save(str(output_path), wav, sr)
    print("saved:", output_path)


if __name__ == "__main__":
    main()