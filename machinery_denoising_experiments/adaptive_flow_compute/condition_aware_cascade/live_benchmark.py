"""Measure the frozen PF cascade and fixed-8 baseline on the same GPU."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from condition_aware_pf import CLASSES, load_classifier  # noqa: E402
from evaluate_budgets import load_model, predict  # noqa: E402
from experiment_common import MelPairs  # noqa: E402

OUT = ROOT / "results/single_scale_pf/condition_aware_cascade"


@torch.inference_mode()
def run_one(model, prompt, net, noisy, pair_id, policy, threshold, device):
    # Fixed and cascade both include the downstream classifier. Input transfer,
    # checkpoint loading, file IO and Mel frontend are outside the timer.
    torch.cuda.synchronize()
    start = time.perf_counter()
    short = policy == "cascade"
    estimate = predict("single_scale_pf", model, prompt, noisy, pair_id, 3 if short else 8, device)
    logits = net(estimate[None, None])
    confidence = float(torch.softmax(logits, 1).max().item())
    rerun = short and confidence < threshold
    if rerun:
        estimate = predict("single_scale_pf", model, prompt, noisy, pair_id, 8, device)
        logits = net(estimate[None, None])
    torch.cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - start)
    return estimate, int(logits.argmax(1).item()), bool(rerun), elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    metadata = json.loads((OUT / "policy.json").read_text())
    threshold = metadata["threshold"]
    if threshold is None:
        raise RuntimeError("Validation selected fixed-8 fallback; no cascade to benchmark")
    device = torch.device("cuda")
    model, prompt = load_model("single_scale_pf", device)
    net = load_classifier().to(device).eval()
    data = MelPairs(args.split)
    count = min(len(data), args.max_samples) if args.max_samples else len(data)
    rows = []
    # Warm up both paths before timing. Alternating order reduces order bias.
    first = data[0]
    noisy = first["noisy"][None].to(device)
    for policy in ("fixed_8", "cascade"):
        run_one(model, prompt, net, noisy, first["pair_id"], policy, threshold, device)
    for i in range(count):
        item = data[i]
        noisy = item["noisy"][None].to(device)
        order = ("fixed_8", "cascade") if i % 2 == 0 else ("cascade", "fixed_8")
        for policy in order:
            estimate, label, rerun, elapsed = run_one(model, prompt, net, noisy, item["pair_id"], policy, threshold, device)
            mse = float(((estimate.cpu() - item["clean"]) ** 2).mean().item())
            rows.append(dict(pair_id=item["pair_id"], state=item["state"], method=policy,
                             prediction=CLASSES[label], rerun_8=rerun,
                             calls=(3 + 8 * int(rerun) if policy == "cascade" else 8),
                             mse=mse, elapsed_ms=elapsed))
        if (i + 1) % 20 == 0 or i + 1 == count:
            print(f"Live {args.split}: {i+1}/{count}", flush=True)
    frame = pd.DataFrame(rows)
    summary = []
    for method, group in frame.groupby("method"):
        summary.append(dict(method=method, n=len(group), mean_steps=group.calls.mean(),
                            mean_mse=group.mse.mean(), mean_ms=group.elapsed_ms.mean(),
                            accuracy=accuracy_score(group.state, group.prediction),
                            macro_f1=f1_score(group.state, group.prediction, labels=CLASSES, average="macro", zero_division=0),
                            broken_recall=recall_score(group.state, group.prediction, labels=["broken"], average="macro", zero_division=0)))
    suffix = f"{args.split}_n{count}"
    frame.to_csv(OUT / f"live_{suffix}_per_sample.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / f"live_{suffix}_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
