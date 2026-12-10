from pathlib import Path
import json
import torch


jsonl_path = Path("finetune_data/bark/debug/bark_denoising_one_sample.jsonl")
pred_dir = Path("finetune_data/bark/debug/predicted_clean_bark_latents_one_sample_sign_test")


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


with jsonl_path.open("r") as f:
    row = json.loads(f.readline())

sample_id = row["sample_id"]

clean = load_packed(Path(row["clean_packed_audio_latent"]))
noisy = load_packed(Path(row["noisy_packed_audio_latent"]))

minus_path = pred_dir / f"{sample_id}_predicted_clean_minus.pt"
plus_path = pred_dir / f"{sample_id}_predicted_clean_plus.pt"

minus = load_packed(minus_path)
plus = load_packed(plus_path)

print("sample_id:", sample_id)
print()
print("Latent MSE lower is better:")
print(f"  noisy vs clean:  {mse(clean, noisy):.6f}")
print(f"  minus vs clean:  {mse(clean, minus):.6f}")
print(f"  plus vs clean:   {mse(clean, plus):.6f}")
