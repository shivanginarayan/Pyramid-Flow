"""Evaluate frozen IDMT single-scale PF on the external BLDC mixtures."""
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


def report(frame, group_cols):
    def summarize(g):
        return pd.Series(dict(mixtures=len(g), source_recordings=g.source_id.nunique(),
                              noisy_mse=g.noisy_mse.mean(), denoised_mse=g.denoised_mse.mean(),
                              improved=int((g.denoised_mse < g.noisy_mse).sum()),
                              mean_inference_ms=g.inference_ms.mean()))
    return frame.groupby(group_cols, dropna=False).apply(summarize).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--motor", default=None, help="Evaluate one named motor")
    parser.add_argument("--store-predictions", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda")
    manifest = pd.read_csv(HERE / "manifest.csv")
    if len(manifest) != 129 or manifest.source_id.nunique() != 43:
        raise ValueError("External mixture manifest incomplete")
    if args.motor:
        manifest = manifest[manifest.motor == args.motor]
    if args.max_samples:
        manifest = manifest.iloc[:args.max_samples]
    if manifest.empty:
        raise ValueError("No mixtures selected")
    model, prompt = load_model("single_scale_pf", device)
    # Inference is deterministic for fixed input and step count.
    first = torch.load(manifest.iloc[0].tensor_path, map_location="cpu")["noisy"][None].to(device)
    for budget in (3, 8):
        predict("single_scale_pf", model, prompt, first, 0, budget, device)
    rows = []
    for index, row in enumerate(manifest.itertuples(index=False)):
        data = torch.load(row.tensor_path, map_location="cpu")
        clean = data["clean"].to(device)
        noisy = data["noisy"][None].to(device)
        base = float((noisy[0] - clean).square().mean().item())
        for budget in (3, 8):
            torch.cuda.synchronize()
            start = time.perf_counter()
            denoised = predict("single_scale_pf", model, prompt, noisy, int(row.pair_id), budget, device)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            if denoised.shape != clean.shape or not torch.isfinite(denoised).all():
                raise ValueError(f"Invalid PF output for pair {row.pair_id}")
            if args.store_predictions:
                path = HERE / "results" / "predictions" / f"steps_{budget}"
                path.mkdir(parents=True, exist_ok=True)
                np.save(path / f"{row.pair_id:04d}.npy", denoised.cpu().numpy())
            rows.append(dict(pair_id=row.pair_id, source_id=row.source_id, motor=row.motor,
                             condition=row.condition, speed_label=row.speed_label,
                             noise_class=row.noise_class, snr_db=row.snr_db, steps=budget,
                             noisy_mse=base, denoised_mse=float((denoised - clean).square().mean().item()),
                             inference_ms=ms))
        if (index + 1) % 20 == 0 or index + 1 == len(manifest):
            print(f"External BLDC: {index + 1}/{len(manifest)}", flush=True)
    result = pd.DataFrame(rows)
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    suffix = f"motor_{args.motor}" if args.motor else (f"smoke_{len(manifest)}" if args.max_samples else "full")
    result.to_csv(output / f"{suffix}_per_mixture.csv", index=False)
    for name, cols in (("overall", ["steps"]), ("snr", ["steps", "snr_db"]),
                       ("motor_condition", ["steps", "motor", "condition"]),
                       ("noise", ["steps", "noise_class"])):
        summary = report(result, cols)
        summary.to_csv(output / f"{suffix}_{name}.csv", index=False)
        if name == "overall":
            print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
