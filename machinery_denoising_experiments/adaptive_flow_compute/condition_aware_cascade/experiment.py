"""Condition-aware PF cascade: short complete run, optionally rerun at 8 steps.

All threshold selection uses validation labels and cached validation outputs.
The already inspected IDMT test split is reported only as exploratory evidence.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from condition_aware_pf import CLASSES, load_classifier, noisy_inputs, read_grid  # noqa: E402
from select_budget import BUDGETS  # noqa: E402

OUT = ROOT / "results/single_scale_pf/condition_aware_cascade"
SHORT, LONG = 3, 8
MAX_F1_LOSS = 0.01
MAX_RECALL_LOSS = 0.0


def probabilities(split, ids, net):
    result = np.empty((len(ids), 2, len(CLASSES)), dtype=float)
    with torch.inference_mode():
        for col, steps in enumerate((SHORT, LONG)):
            for row, pair_id in enumerate(ids):
                path = ROOT / f"results/single_scale_pf/{split}/steps_{steps}/{pair_id:04d}.npy"
                x = np.load(path)
                if x.shape != (128, 259) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid cached prediction: {path}")
                result[row, col] = torch.softmax(net(torch.from_numpy(x).float()[None, None]), 1)[0].numpy()
    return result


def metrics(states, predictions):
    return dict(accuracy=float(accuracy_score(states, predictions)),
                macro_f1=float(f1_score(states, predictions, labels=CLASSES, average="macro", zero_division=0)),
                broken_recall=float(recall_score(states, predictions, labels=["broken"], average="macro", zero_division=0)))


def simulate(states, probs, grid, threshold):
    # Accept the 3-step output when the frozen CNN is sufficiently confident.
    # If not, restart inference at 8 steps: total work is 3 + 8 calls.
    rerun = probs[:, 0].max(axis=1) < threshold
    indices = rerun.astype(int)
    predictions = np.asarray(CLASSES)[probs[np.arange(len(states)), indices].argmax(axis=1)]
    short_col, long_col = BUDGETS.index(SHORT), BUDGETS.index(LONG)
    mse = grid["denoised_mse"][np.arange(len(states)), np.where(rerun, long_col, short_col)]
    model_ms = grid["inference_ms"][:, short_col] + rerun * grid["inference_ms"][:, long_col]
    row = metrics(states, predictions)
    row.update(mean_steps=float(SHORT + LONG * rerun.mean()), rerun_fraction=float(rerun.mean()),
               mean_mse=float(mse.mean()), estimated_model_ms=float(model_ms.mean()))
    return row, rerun, predictions


def fixed(states, probs, grid, steps):
    col = 0 if steps == SHORT else 1
    prediction = np.asarray(CLASSES)[probs[:, col].argmax(axis=1)]
    row = metrics(states, prediction)
    row.update(mean_steps=float(steps), rerun_fraction=0.0,
               mean_mse=float(grid["denoised_mse"][:, BUDGETS.index(steps)].mean()),
               estimated_model_ms=float(grid["inference_ms"][:, BUDGETS.index(steps)].mean()))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    net = load_classifier()
    val_ids, val_states, _, val_groups, _ = noisy_inputs("validation", net)
    val_grid = read_grid("single_scale_pf", "validation", val_ids)
    val_probs = probabilities("validation", val_ids, net)
    reference = fixed(val_states, val_probs, val_grid, LONG)
    # Include 0 and a threshold beyond 1 for exact always-short/always-rerun
    # controls. Full fixed-8 is an explicit zero-overhead fallback.
    thresholds = np.linspace(0, 1.000001, 102)
    candidates = []
    for threshold in thresholds:
        row, _, _ = simulate(val_states, val_probs, val_grid, threshold)
        row["threshold"] = float(threshold)
        row["feasible"] = (row["broken_recall"] >= reference["broken_recall"] - MAX_RECALL_LOSS - 1e-12
                           and row["macro_f1"] >= reference["macro_f1"] - MAX_F1_LOSS - 1e-12)
        candidates.append(row)
    feasible = [r for r in candidates if r["feasible"] and r["mean_steps"] < LONG]
    selected = min(feasible, key=lambda r: (r["mean_steps"], -r["macro_f1"], r["threshold"])) if feasible else None
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).to_csv(OUT / "validation_candidates.csv", index=False)
    metadata = dict(method="3-step complete run then optionally restart at 8 steps",
                    selection="lowest validation mean calls satisfying fixed-8 broken recall and macro-F1 within 0.01",
                    threshold=selected["threshold"] if selected else None,
                    fallback="fixed 8" if selected is None else None,
                    validation_sources=len(set(val_groups)), validation_pairs=len(val_ids),
                    fixed_8_validation=reference, selected_validation=selected,
                    caveat="IDMT test set was already inspected during earlier method development; exploratory only")
    (OUT / "policy.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Frozen validation policy:", json.dumps(metadata, indent=2), flush=True)
    test_ids, test_states, _, test_groups, _ = noisy_inputs("test", net)
    if set(val_groups) & set(test_groups):
        raise ValueError("Validation and test source IDs overlap")
    test_grid = read_grid("single_scale_pf", "test", test_ids)
    test_probs = probabilities("test", test_ids, net)
    rows = []
    for budget in (SHORT, LONG):
        row = fixed(test_states, test_probs, test_grid, budget)
        rows.append(dict(method=f"fixed_{budget}", **row))
    if selected:
        row, rerun, pred = simulate(test_states, test_probs, test_grid, selected["threshold"])
        rows.append(dict(method="condition_aware_cascade", **row))
        pd.DataFrame(dict(pair_id=test_ids, state=test_states, confidence=test_probs[:, 0].max(axis=1),
                          rerun_8=rerun, prediction=pred)).to_csv(OUT / "exploratory_test_choices.csv", index=False)
    else:
        print("No cascade met validation constraints with fewer calls; using fixed 8.", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "exploratory_test_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
