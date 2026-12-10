"""Export frozen IDMT-PF outputs for non-training MaFaulDa recordings."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive_flow_compute"))
from evaluate_budgets import load_model, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run with a CUDA GPU")
    torch.set_num_threads(4)
    frame = pd.read_csv(HERE / "manifest.csv")
    frame = frame[frame.role.isin(["validation", "calibration", "test"])]
    if args.max_samples:
        frame = frame.iloc[:args.max_samples]
    device = torch.device("cuda")
    model, prompt = load_model("single_scale_pf", device)
    rows = []
    for i, row in enumerate(frame.itertuples(index=False)):
        item = torch.load(row.tensor_path, map_location="cpu")
        noisy, clean = item["noisy"][None].to(device), item["clean"].to(device)
        noisy_mse = float((noisy[0] - clean).square().mean().item())
        for budget in (3, 4, 8):
            torch.cuda.synchronize()
            start = time.perf_counter()
            estimate = predict("single_scale_pf", model, prompt, noisy, int(row.pair_id), budget, device)
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if estimate.shape != clean.shape or not torch.isfinite(estimate).all():
                raise ValueError(f"Invalid PF output {row.pair_id}")
            dest = HERE / "predictions" / f"steps_{budget}"
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / f"{row.pair_id:04d}.npy", estimate.cpu().numpy())
            rows.append(dict(pair_id=row.pair_id, source_id=row.source_id, role=row.role,
                condition=row.condition, speed_bin=row.speed_bin, snr_db=row.snr_db, steps=budget,
                noisy_mse=noisy_mse, denoised_mse=float((estimate - clean).square().mean().item()),
                inference_ms=elapsed))
        if (i + 1) % 15 == 0 or i + 1 == len(frame):
            print(f"MaFaulDa PF: {i+1}/{len(frame)}", flush=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    suffix = "smoke" if args.max_samples else "full"
    pd.DataFrame(rows).to_csv(out / f"pf_{suffix}.csv", index=False)
    print(f"Saved {len(rows)} model outputs", flush=True)


if __name__ == "__main__":
    main()
