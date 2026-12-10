from pathlib import Path
import json
import torch

AUDIO_CHANNELS = 128
PF_SHAPE_DIRECT24 = (1, 16, 16, 24, 40)

bark_root = Path("~/Pyramid-Flow/finetune_data/bark").expanduser()
audio_latents_dir = bark_root / "audio_latents"

output_dir = bark_root / "bark_audio_packed_direct_24x40"
packed_root = output_dir / "packed_pf_latents"
mask_root = output_dir / "packed_pf_masks"
metadata_path = output_dir / "packed_audio_metadata.jsonl"

packed_root.mkdir(parents=True, exist_ok=True)
mask_root.mkdir(parents=True, exist_ok=True)


def extract_audio_tensor(obj, source_path):
    if isinstance(obj, torch.Tensor):
        return obj

    if isinstance(obj, dict):
        for key in ["audio_latent", "latent", "dacvae_latent", "z", "tokens"]:
            value = obj.get(key)
            if isinstance(value, torch.Tensor):
                return value

        tensor_values = [v for v in obj.values() if isinstance(v, torch.Tensor)]
        if len(tensor_values) == 1:
            return tensor_values[0]

        raise TypeError(f"Could not find tensor in {source_path}. Keys: {list(obj.keys())}")

    raise TypeError(f"Expected tensor or dict in {source_path}, got {type(obj)}")


def pack_audio_to_direct24(audio_latent):
    if audio_latent.ndim != 3:
        raise ValueError(f"Expected [1,128,T], got {tuple(audio_latent.shape)}")

    b, c, t = audio_latent.shape
    if b != 1 or c != AUDIO_CHANNELS:
        raise ValueError(f"Expected [1,{AUDIO_CHANNELS},T], got {tuple(audio_latent.shape)}")

    packed = torch.zeros(PF_SHAPE_DIRECT24, dtype=audio_latent.dtype)
    packed_flat = packed.view(-1)
    audio_flat = audio_latent.contiguous().view(-1)

    n = audio_flat.numel()
    if n > packed_flat.numel():
        raise ValueError(
            f"Audio latent too large for direct24: audio_numel={n}, capacity={packed_flat.numel()}"
        )

    packed_flat[:n] = audio_flat

    mask_flat = torch.zeros_like(packed_flat)
    mask_flat[:n] = 1.0

    recovered = packed_flat[:n].view(1, AUDIO_CHANNELS, t)
    if not torch.equal(audio_latent, recovered):
        maxdiff = (audio_latent - recovered).abs().max().item()
        raise RuntimeError(f"Roundtrip failed. maxdiff={maxdiff}")

    return packed_flat.view(PF_SHAPE_DIRECT24), mask_flat.view(PF_SHAPE_DIRECT24), {
        "T": int(t),
        "audio_numel": int(n),
        "pf_numel": int(packed_flat.numel()),
        "pf_shape": list(PF_SHAPE_DIRECT24),
    }


rows = []
audio_files = sorted(audio_latents_dir.glob("*.pt"))
if not audio_files:
    raise FileNotFoundError(f"No .pt files found in {audio_latents_dir}")

for audio_path in audio_files:
    obj = torch.load(audio_path, map_location="cpu")
    audio_latent = extract_audio_tensor(obj, audio_path).float()

    # Normalize DACVAE latent before packing so its distribution is closer to what
    # the PF transformer can handle during training. This is separate from packing:
    # packing controls shape, normalization controls value scale.
    latent_mean = audio_latent.mean()
    latent_std = audio_latent.std()

    audio_latent = (audio_latent - latent_mean) / (latent_std + 1e-6)

    packed, mask, meta = pack_audio_to_direct24(audio_latent)

    stem = audio_path.stem
    packed_path = packed_root / f"{stem}_packed_pf_direct24.pt"
    mask_path = mask_root / f"{stem}_mask_direct24.pt"

    torch.save(packed.cpu(), packed_path)
    torch.save(mask.cpu(), mask_path)

    rows.append({
        "sample_id": stem,
        "audio_latent": str(audio_path),
        "packed_pf": str(packed_path),
        "mask": str(mask_path),
        "latent_mean": float(latent_mean.item()),
        "latent_std": float(latent_std.item()),
        "normalization": "per_sample_standardization",
        **meta,
    })

    print(f"[OK] {audio_path.name} -> {packed_path.name}")

with metadata_path.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print(f"\nSaved metadata: {metadata_path}")
print(f"Total rows: {len(rows)}")
