import math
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


def latent_to_pf_timechunk(z, pf_t=16, chunk_w=16):
    """
    z: [1,16,F,T] e.g. [1,16,32,137]

    returns:
    packed: [1,16,16,F,16]

    Meaning:
    - PF temporal axis = 16 chunks
    - Each chunk stores 16 latent-time steps
    - Total preserved time capacity = 16 * 16 = 256
    """

    b, c, f, time = z.shape

    padded_time = pf_t * chunk_w
    if time > padded_time:
        raise ValueError(
            f"Latent time {time} is larger than capacity {padded_time}. "
            f"Increase chunk_w."
        )

    pad_len = padded_time - time

    if pad_len > 0:
        z = F.pad(z, (0, pad_len))

    # [B,C,F,T] -> [B,C,F,pf_t,chunk_w]
    z = z.reshape(b, c, f, pf_t, chunk_w)

    # [B,C,F,pf_t,chunk_w] -> [B,C,pf_t,F,chunk_w]
    packed = z.permute(0, 1, 3, 2, 4).contiguous()

    mask = torch.ones_like(packed)
    if pad_len > 0:
        # Mark padded latent-time positions as invalid
        flat_mask = torch.ones((b, c, f, padded_time), dtype=packed.dtype)
        flat_mask[:, :, :, time:] = 0
        flat_mask = flat_mask.reshape(b, c, f, pf_t, chunk_w)
        mask = flat_mask.permute(0, 1, 3, 2, 4).contiguous()

    return packed, mask, time, padded_time, chunk_w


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

    packed_audio, packed_audio_mask, latent_time, padded_latent_time, chunk_w = latent_to_pf_timechunk(z.cpu())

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
        "latent_time": latent_time,
        "padded_latent_time": padded_latent_time,
        "chunk_w": chunk_w,
        "packing_type": "melvae_timechunk_v1",
    }

    out_path = out_dir / f"{wav_path.stem}_melvae_timechunk.pt"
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