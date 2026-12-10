from pathlib import Path
import torch
import json


jsonl_path = Path("finetune_data/bark/debug/bark_denoising_one_sample.jsonl")
pred_dir = Path("finetune_data/bark/debug/predicted_clean_bark_latents_one_sample")


def load_packed(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "pred_packed_audio" in obj:
            return obj["pred_packed_audio"].float()
        if "packed_audio" in obj:
            return obj["packed_audio"].float()
    return obj.float()


def mse(a, b):
    return torch.mean((a - b) ** 2).item()


rows = []
with jsonl_path.open("r") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

# Only evaluate unique sample once.
row = rows[0]
sample_id = row["sample_id"]

clean_path = Path(row["clean_packed_audio_latent"])
noisy_path = Path(row["noisy_packed_audio_latent"])
pred_path = pred_dir / f"{sample_id}_predicted_clean.pt"

print("sample_id:", sample_id)
print("clean:", clean_path)
print("noisy:", noisy_path)
print("pred:", pred_path)
print()

clean = load_packed(clean_path)
noisy = load_packed(noisy_path)
pred = load_packed(pred_path)

print("clean shape:", tuple(clean.shape))
print("noisy shape:", tuple(noisy.shape))
print("pred shape:", tuple(pred.shape))
print()

noisy_mse = mse(clean, noisy)
pred_mse = mse(clean, pred)

print("Latent MSE lower is better:")
print(f"  noisy vs clean:     {noisy_mse:.6f}")
print(f"  predicted vs clean: {pred_mse:.6f}")

if pred_mse < noisy_mse:
    print("RESULT: PF improved over noisy baseline.")
else:
    print("RESULT: PF is still worse than noisy baseline.")
