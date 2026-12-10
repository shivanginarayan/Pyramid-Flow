"""Evaluate the adapted FlowSE architecture on the same 159 test Mel pairs."""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from flowse_idmt import HERE, MelPairs, as_flowse_input, build_model, no_transcript, save_test_results
from experiment_common import RESULTS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24, help="24 model evaluations, matching PF's 8 x 3")
    parser.add_argument("--max-test", type=int, default=0, help="Smoke test limit; zero uses all 159")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Submit evaluation to a GPU node")
    if args.steps < 1:
        raise ValueError("steps must be positive")
    device = torch.device("cuda")
    test_set = MelPairs("test")
    if args.max_test:
        test_set = torch.utils.data.Subset(test_set, range(min(args.max_test, len(test_set))))
    loader = DataLoader(test_set, batch_size=1, shuffle=False)
    checkpoint = torch.load(HERE / "checkpoints/best.pt", map_location="cpu")
    config = checkpoint["architecture"]
    model = build_model(config["dim"], config["depth"], config["heads"], checkpoint_activations=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    output_dir = RESULTS_DIR / "flowse" / f"steps_{args.steps}"
    mel_dir = output_dir / "norm_mel"
    mel_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            pair_id = int(batch["pair_id"].item())
            torch.manual_seed(60000 + pair_id)
            torch.cuda.manual_seed_all(60000 + pair_id)
            noisy = as_flowse_input(batch["noisy"], device)
            clean = as_flowse_input(batch["clean"], device)
            denoised, _ = model.sample(
                cond=noisy,
                text=no_transcript(1, device),
                steps=args.steps,
                cfg_strength=0.0,
                drop_text=False,
            )
            denoised = denoised.float()
            np.save(mel_dir / f"{pair_id:04d}.npy", denoised[0].transpose(0, 1).cpu().numpy())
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
    save_test_results("flowse_idmt_adapted", rows, output_dir)


if __name__ == "__main__":
    main()
