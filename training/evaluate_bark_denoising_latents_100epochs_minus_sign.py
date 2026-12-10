import csv
from pathlib import Path

import torch


clean_dir = Path("finetune_data/bark/melvae_timechunk16_packed_v2")
noisy_dir = Path("finetune_data/bark/noisy_bark_latents")
# pred_dir = Path("finetune_data/bark/predicted_clean_bark_latents")
pred_dir = Path("finetune_data/bark/predicted_clean_bark_latents_100epochs_minus_sign")

out_csv = Path("outputs/bark_denoising_latent_eval.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)


def load_packed(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "packed_audio" in obj:
            return obj["packed_audio"].float()
        if "pred_packed_audio" in obj:
            return obj["pred_packed_audio"].float()
    return obj.float()


def mse(a, b):
    return torch.mean((a - b) ** 2).item()


def rms(x):
    return torch.sqrt(torch.mean(x ** 2) + 1e-8).item()


rows = []

clean_files = sorted(clean_dir.glob("*.pt"))

for clean_path in clean_files:
    name = clean_path.name
    sample_id = name.replace("_melvae_timechunk.pt", "")

    noisy_path = noisy_dir / name
    pred_path = pred_dir / f"{sample_id}_predicted_clean.pt"

    if not noisy_path.exists():
        print(f"[SKIP] missing noisy: {noisy_path}")
        continue

    if not pred_path.exists():
        print(f"[SKIP] missing predicted: {pred_path}")
        continue

    clean = load_packed(clean_path)
    noisy = load_packed(noisy_path)
    pred = load_packed(pred_path)

    if clean.shape != noisy.shape:
        raise ValueError(f"clean/noisy shape mismatch: {clean.shape} vs {noisy.shape}")

    if clean.shape != pred.shape:
        raise ValueError(f"clean/pred shape mismatch: {clean.shape} vs {pred.shape}")

    noisy_mse = mse(clean, noisy)
    pred_mse = mse(clean, pred)

    rows.append({
        "sample_id": sample_id,
        "latent_mse_noisy_vs_clean": noisy_mse,
        "latent_mse_predicted_vs_clean": pred_mse,
        "latent_improved": pred_mse < noisy_mse,
        "clean_latent_rms": rms(clean),
        "noisy_latent_rms": rms(noisy),
        "predicted_latent_rms": rms(pred),
    })


if not rows:
    raise RuntimeError("No rows evaluated.")

with out_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

avg_noisy = sum(r["latent_mse_noisy_vs_clean"] for r in rows) / len(rows)
avg_pred = sum(r["latent_mse_predicted_vs_clean"] for r in rows) / len(rows)
improved = sum(r["latent_improved"] for r in rows)

avg_clean_rms = sum(r["clean_latent_rms"] for r in rows) / len(rows)
avg_noisy_rms = sum(r["noisy_latent_rms"] for r in rows) / len(rows)
avg_pred_rms = sum(r["predicted_latent_rms"] for r in rows) / len(rows)

print(f"Wrote: {out_csv}")
print(f"Samples evaluated: {len(rows)}")
print()
print("Latent MSE lower is better:")
print(f"  noisy vs clean avg:     {avg_noisy:.6f}")
print(f"  predicted vs clean avg: {avg_pred:.6f}")
print(f"  improved samples:       {improved}/{len(rows)}")
print()
print("Latent RMS:")
print(f"  clean avg RMS:     {avg_clean_rms:.6f}")
print(f"  noisy avg RMS:     {avg_noisy_rms:.6f}")
print(f"  predicted avg RMS: {avg_pred_rms:.6f}")
