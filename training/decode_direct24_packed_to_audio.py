from pathlib import Path
import torch
import soundfile as sf

try:
    from dacvae import DACVAE
except ImportError as e:
    raise ImportError(
        "dacvae is not installed. Install it with:\n"
        "pip install git+https://github.com/facebookresearch/dacvae\n"
    ) from e


class DACVAEAudioTokenizer:
    def __init__(self, model_name="facebook/dacvae-watermarked", device=None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DACVAE.load(model_name).to(self.device)
        self.model.eval()
        self.sample_rate = int(self.model.sample_rate)

    def decode_latent_tensor(self, latent: torch.Tensor) -> torch.Tensor:
        latent = latent.to(self.device)
        with torch.inference_mode():
            decoded = self.model.decode(latent)

        if torch.is_tensor(decoded):
            audio = decoded
        else:
            audio = decoded.audio_values if hasattr(decoded, "audio_values") else decoded[0]

        return audio.detach().cpu()


def main():
    repo_root = Path(__file__).resolve().parent.parent

    metadata_path = (
        repo_root
        / "finetune_data"
        / "bark"
        / "bark_audio_packed_direct_24x40"
        / "packed_audio_metadata.jsonl"
    )

    out_dir = (
        repo_root
        / "finetune_data"
        / "bark"
        / "decoded_direct24_reconstruction"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = DACVAEAudioTokenizer()

    rows = []
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                import json
                rows.append(json.loads(line))

    print(f"Loaded metadata rows: {len(rows)}")
    print(f"Output dir: {out_dir}")

    for row in rows:
        sample_id = row["sample_id"]
        packed_path = Path(row["packed_pf"])

        if not packed_path.exists():
            # Repair old absolute paths if needed
            marker = "finetune_data/"
            path_str = str(packed_path)
            if marker in path_str:
                relative_part = path_str.split(marker, 1)[1]
                packed_path = repo_root / marker / relative_part

        packed = torch.load(packed_path, map_location="cpu")  # [1,16,16,24,40]

        audio_numel = int(row["audio_numel"])
        T = int(row["T"])
        latent_mean = float(row["latent_mean"])
        latent_std = float(row["latent_std"])

        flat = packed.reshape(-1)
        audio_flat = flat[:audio_numel]

        audio_latent = audio_flat.reshape(1, 128, T)

        # Undo normalization done before direct24 packing
        audio_latent = audio_latent * latent_std + latent_mean

        decoded_audio = tokenizer.decode_latent_tensor(audio_latent)

        out_wav = out_dir / f"{sample_id}_decoded_from_direct24_packed.wav"
        sf.write(out_wav, decoded_audio.squeeze().numpy(), tokenizer.sample_rate)

        print(f"[OK] {sample_id}")
        print(f"     packed: {packed_path}")
        print(f"     latent: {tuple(audio_latent.shape)}")
        print(f"     wav:    {out_wav}")

    print("\nDone.")
    print(f"Decoded WAVs saved to: {out_dir}")


if __name__ == "__main__":
    main()