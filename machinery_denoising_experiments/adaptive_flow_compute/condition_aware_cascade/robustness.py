"""Evaluate the frozen PF cascade with other pre-existing condition CNNs.

This is an exploratory analysis of an already inspected test set. Confidence
intervals resample original source clips, not individual noise mixtures.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT.parent / "2d_cnn_classifier"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CNN))
sys.path.insert(0, str(ROOT.parent / "single_scale_flow_comparison"))
from model import StateCNN  # noqa: E402
from experiment_common import MelPairs  # noqa: E402

CLASSES = ("good", "broken", "heavyload")
INDEX = {name: i for i, name in enumerate(CLASSES)}
RESULTS = ROOT / "results/single_scale_pf/condition_aware_cascade"
OUT = RESULTS / "robustness"
CHECKPOINTS = {
    "clean_router_cnn": CNN / "runs/original_clean_seed42_job_49988/best.pt",
    "noisy_all_711": CNN / "runs/noisy_seed42_job_49995/best.pt",
    "noisy_one_seed7": CNN / "seed_sensitivity/seed_7_job_49998/best.pt",
    "noisy_one_seed42": CNN / "seed_sensitivity/seed_42_job_49999/best.pt",
    "noisy_one_seed123": CNN / "seed_sensitivity/seed_123_job_49997/best.pt",
}


def measure(y, pred):
    values = dict(accuracy=float(accuracy_score(y, pred)),
                  macro_f1=float(f1_score(y, pred, labels=np.arange(3), average="macro", zero_division=0)))
    for index, name in enumerate(CLASSES):
        mask = y == index
        values[f"recall_{name}"] = float((pred[mask] == index).mean())
    return values


def bootstrap_differences(frame, replicas, seed):
    """Stratified, paired source-cluster bootstrap for cascade minus fixed8."""
    source_labels = frame.groupby("source_id")["state"].unique()
    if any(len(v) != 1 for v in source_labels):
        raise ValueError("A source has multiple condition labels")
    source_by_class = {name: np.array([k for k, v in source_labels.items() if v[0] == name]) for name in CLASSES}
    groups = {int(k): v.index.to_numpy() for k, v in frame.groupby("source_id")}
    y = frame.state.map(INDEX).to_numpy()
    cascade = frame.cascade.map(INDEX).to_numpy()
    fixed = frame.fixed_8.map(INDEX).to_numpy()
    rng = np.random.RandomState(seed)
    result = {"accuracy": [], "macro_f1": [], "recall_broken": []}
    for _ in range(replicas):
        chosen_sources = np.concatenate([rng.choice(ids, size=len(ids), replace=True)
                                         for ids in source_by_class.values()])
        ix = np.concatenate([groups[int(source)] for source in chosen_sources])
        ca, fx = measure(y[ix], cascade[ix]), measure(y[ix], fixed[ix])
        for metric in result:
            result[metric].append(ca[metric] - fx[metric])
    return {f"{metric}_{suffix}": float(value)
            for metric, values in result.items()
            for suffix, value in zip(("ci_low", "ci_high"), np.percentile(values, [2.5, 97.5]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap draws")
    torch.set_num_threads(args.threads)
    choices = pd.read_csv(RESULTS / "exploratory_test_choices.csv")
    if choices.pair_id.duplicated().any():
        raise ValueError("Duplicate cascade decisions")
    choices = choices.set_index("pair_id")
    data = MelPairs("test")
    if set(choices.index) != set(data.rows.pair_id):
        raise ValueError("Cached cascade decisions do not cover the test split")
    ids, states, snrs, noisy, short, long, rerun = [], [], [], [], [], [], []
    for item in data:
        pair_id = int(item["pair_id"])
        a = np.load(ROOT / f"results/single_scale_pf/test/steps_3/{pair_id:04d}.npy")
        b = np.load(ROOT / f"results/single_scale_pf/test/steps_8/{pair_id:04d}.npy")
        if a.shape != (128, 259) or b.shape != a.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Invalid stored PF output {pair_id}")
        if choices.loc[pair_id, "state"] != item["state"]:
            raise ValueError(f"Condition mismatch for {pair_id}")
        ids.append(pair_id)
        states.append(item["state"])
        snrs.append(item["snr_db"])
        noisy.append(item["noisy"].numpy())
        short.append(a)
        long.append(b)
        rerun.append(bool(choices.loc[pair_id, "rerun_8"]))
    ids = np.asarray(ids)
    y = np.asarray([INDEX[s] for s in states])
    short, long = np.stack(short), np.stack(long)
    inputs = {"noisy": np.stack(noisy), "fixed_3": short, "fixed_8": long,
              "cascade": np.where(np.asarray(rerun)[:, None, None], long, short)}
    all_rows, summaries, intervals, metadata = [], [], [], {}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in CHECKPOINTS.items():
        checkpoint = torch.load(path, map_location="cpu")
        model = StateCNN().eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        cfg = checkpoint["config"]
        if tuple(cfg["classes"]) != CLASSES:
            raise ValueError(f"Unexpected class order in {path}")
        metadata[name] = dict(checkpoint=str(path), training_input=cfg["train_input"],
                              seed=cfg["seed"], epoch=checkpoint["epoch"])
        predictions = {}
        with torch.inference_mode():
            for method, array in inputs.items():
                # Batched inference uses exactly the same frozen checkpoint for all paths.
                logits = []
                for start in range(0, len(array), 16):
                    logits.append(model(torch.from_numpy(array[start:start+16]).float()[:, None]).argmax(1).numpy())
                pred = np.concatenate(logits)
                predictions[method] = np.asarray(CLASSES)[pred]
                summaries.append(dict(detector=name, input=method, n=len(y), **measure(y, pred)))
        frame = pd.DataFrame(dict(pair_id=ids, source_id=ids // 3, state=states, snr_db=snrs,
                                  rerun_8=rerun, **predictions))
        frame["detector"] = name
        all_rows.append(frame)
        ca = measure(y, np.array([INDEX[p] for p in predictions["cascade"]]))
        fx = measure(y, np.array([INDEX[p] for p in predictions["fixed_8"]]))
        intervals.append(dict(detector=name,
                              **{f"{metric}_difference": ca[metric] - fx[metric]
                                 for metric in ("accuracy", "macro_f1", "recall_broken")},
                              **bootstrap_differences(frame, args.bootstrap, args.seed)))
        print(f"Evaluated {name}", flush=True)
    pd.DataFrame(summaries).to_csv(OUT / "detector_summary.csv", index=False)
    pd.concat(all_rows, ignore_index=True).to_csv(OUT / "per_mixture.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "paired_source_bootstrap.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps(dict(checkpoints=metadata, bootstrap_samples=args.bootstrap,
        bootstrap_seed=args.seed, bootstrap="paired source-clip clusters, stratified by condition",
        limitation="already inspected test; source clips are not independent motors or sessions"), indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(pd.DataFrame(intervals).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
