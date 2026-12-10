import json
from pathlib import Path
import torch
import soundfile as sf

from decode_predicted_text_audio_latents import DACVAEAudioTokenizer

repo_root = Path(__file__).resolve().parent.parent

pred_dir = repo_root / "finetune_data/bark/predicted_direct24_packed_qwen_ratio05"
metadata_path = repo_root / "finetune_data/bark/bark_audio_packed_direct_24x40/packed_audio_metadata.jsonl"
out_dir = repo_root / "finetune_data/bark/decoded_predicted_direct24_audio_qwen_ratio05"
out_dir.mkdir(parents=True, exist_ok=True)

AUDIO_CHANNELS = 128


def load_metadata():
    rows = {}
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sid = row["sample_id"]

            rows[sid] = row

            if sid.endswith("_dacvae_latent"):
                short_sid = sid.replace("_dacvae_latent", "")
                rows[short_sid] = row

    return rows


def get_pred_tensor(pkg):
    for key in ["pred_packed_audio", "pred", "pred_audio", "predicted", "predicted_latent", "packed"]:
        if key in pkg:
            return pkg[key]
    raise KeyError(f"Could not find predicted tensor. Keys: {list(pkg.keys())}")


def unpack_with_metadata(packed, row):
    audio_numel = int(row["audio_numel"])
    T = int(row["T"])
    latent_mean = float(row["latent_mean"])
    latent_std = float(row["latent_std"])

    flat = packed.reshape(-1)
    audio_flat = flat[:audio_numel]

    audio_latent = audio_flat.reshape(1, AUDIO_CHANNELS, T).float()

    # Undo normalization used during direct24 packing
    audio_latent = audio_latent * latent_std + latent_mean

    return audio_latent


def main():
    metadata = load_metadata()
    tokenizer = DACVAEAudioTokenizer()

    files = sorted(pred_dir.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No predicted files found in {pred_dir}")

    for pred_path in files:
        pkg = torch.load(pred_path, map_location="cpu")
        sample_id = pkg["sample_id"]

        if sample_id not in metadata:
            raise KeyError(
                f"No metadata found for sample_id={sample_id}. "
                f"Try checking metadata sample_id naming."
            )

        row = metadata[sample_id]
        packed = get_pred_tensor(pkg)

        audio_latent = unpack_with_metadata(packed, row)
        decoded_audio = tokenizer.decode_latent_tensor(audio_latent)

        out_wav = out_dir / f"{sample_id}_decoded_predicted_direct24.wav"
        sf.write(out_wav, decoded_audio.squeeze().numpy(), tokenizer.sample_rate)

        print(f"[OK] {sample_id}")
        print(f"     T={row['T']} audio_numel={row['audio_numel']}")
        print(f"     saved={out_wav}")

    print(f"\nDone. Output dir: {out_dir}")


if __name__ == "__main__":
    main()