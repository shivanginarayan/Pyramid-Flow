"""Evaluate a single full-resolution PF flow on the untouched 159 test pairs."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train import HERE, MelPairs, make_model, pack

import sys
sys.path.insert(0, str(HERE.parent))
from experiment_common import RESULTS_DIR, save_test_results, unpack  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24, help="24 matches PF's 8 x 3 model evaluations")
    parser.add_argument("--max-test", type=int, default=0, help="Smoke test limit; zero uses all 159")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Submit evaluation to a GPU node")
    if args.steps < 1:
        raise ValueError("steps must be positive")

    test_set = MelPairs("test")
    if args.max_test:
        test_set = torch.utils.data.Subset(test_set, range(min(args.max_test, len(test_set))))
    loader = DataLoader(test_set, batch_size=1, shuffle=False)
    device = torch.device("cuda")
    model = make_model(gradient_checkpointing=False)
    checkpoint_path = HERE / "checkpoints/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("base", "").startswith("original PF pretrained") is False:
        raise RuntimeError("Checkpoint provenance does not identify original PF initialization")
    model.dit.load_state_dict(checkpoint["dit"], strict=True)
    model.dit.to(device).eval()
    model.text_encoder.to(device).eval()
    scheduler = copy.deepcopy(model.scheduler)
    scheduler.set_timesteps(args.steps, stage_index=0, device=device)
    with torch.no_grad():
        prompt, attention_mask, pooled = model.get_text_embeddings(
            ["machinery audio"], torch.zeros(1, dtype=torch.bool, device=device), device
        )

    output_dir = RESULTS_DIR / "single_scale_pf" / f"steps_{args.steps}"
    mel_dir = output_dir / "norm_mel"
    mel_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            noisy = batch["noisy"].to(device)
            clean = batch["clean"].to(device)
            current = pack(noisy).to(dtype=model.dtype)
            scheduler._step_index = None
            for timestep in scheduler.timesteps:
                prediction = model.dit(
                    sample=[[current]],
                    timestep_ratio=timestep.reshape(1).to(dtype=model.dtype),
                    encoder_hidden_states=prompt,
                    encoder_attention_mask=attention_mask,
                    pooled_projections=pooled,
                )[0]
                current = scheduler.step(prediction, timestep, current).prev_sample
            denoised = unpack(current).float()
            pair_id = int(batch["pair_id"].item())
            np.save(mel_dir / f"{pair_id:04d}.npy", denoised[0].cpu().numpy())
            rows.append({
                "pair_id": pair_id,
                "state": batch["state"][0],
                "noise_class": batch["noise_class"][0],
                "snr_db": float(batch["snr_db"].item()),
                "noisy_mse": float(((noisy.float() - clean.float()) ** 2).mean()),
                "denoised_mse": float(((denoised - clean.float()) ** 2).mean()),
            })
            if (index + 1) % 20 == 0:
                print(f"Evaluated {index + 1}/{len(loader)}", flush=True)
    save_test_results("single_scale_pf", rows, output_dir)


if __name__ == "__main__":
    main()
