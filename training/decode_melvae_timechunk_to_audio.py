import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from mel_vae_model import SmallMelVAE


def pf_timechunk_to_latent(packed_audio, original_latent_time):
    """
    packed_audio: [1,16,16,F,chunk_w]
    returns: [1,16,F,T]
    """
    b, c, pf_t, f, chunk_w = packed_audio.shape

    z = packed_audio.permute(0, 1, 3, 2, 4).contiguous()
    z = z.reshape(b, c, f, pf_t * chunk_w)
    z = z[:, :, :, :original_latent_time]

    return z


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
        rand_init=False,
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

    if "packed_audio" in data:
        packed_audio = data["packed_audio"].to(device)
    elif "pred_packed_audio" in data:
        packed_audio = data["pred_packed_audio"].to(device)
    else:
        raise KeyError("No packed_audio or pred_packed_audio found.")

    original_latent_shape = data.get("mel_vae_latent_shape", (1, 16, 32, 256))
    # original_latent_shape = data.get("mel_vae_latent_shape", (1, 16, 32, 256))
    _, _, target_f, target_time = original_latent_shape

    z = pf_timechunk_to_latent(
        packed_audio,
        original_latent_time=target_time,
    )

    # Safety check
    if z.shape[-2] != target_f:
        z = F.interpolate(
            z,
            size=(target_f, target_time),
            mode="bilinear",
            align_corners=False,
        )

    z = z.float()
    model = model.float()

    with torch.no_grad():
        recon_mel_norm = model.decode(z)

    mel_mean = data.get("mel_mean", checkpoint["mel_mean"]).to(device)
    mel_std = data.get("mel_std", checkpoint["mel_std"]).to(device)

    recon_mel = recon_mel_norm.squeeze(0).cpu() * mel_std.cpu() + mel_mean.cpu()

    original_mel_time = data.get("original_mel_time", checkpoint.get("target_frames", recon_mel.shape[-1]))
    recon_mel = recon_mel[:, :, :original_mel_time]

    sr = data.get("sample_rate", checkpoint.get("sample_rate", 48000))
    wav = mel_to_wav_griffinlim(recon_mel, sr)

    output_path = Path(args.output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torchaudio.save(str(output_path), wav, sr)
    print("saved:", output_path)


if __name__ == "__main__":
    main()