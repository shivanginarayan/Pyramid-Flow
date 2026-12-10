"""Fit an input-only step-budget policy on validation, then evaluate test.

Clean validation targets define training labels for the policy. Clean test
targets are read only after the policy is frozen, for reporting MSE.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent / "single_scale_flow_comparison"
sys.path.insert(0, str(COMPARISON))
from experiment_common import MelPairs  # noqa: E402

BUDGETS = (1, 2, 3, 4, 8, 12, 24)
CLASSES = ("good", "broken", "heavyload")


def features(noisy):
    """Small fixed vector computed from the noisy Mel only."""
    x = noisy.float().numpy()
    return np.array([
        x.mean(), x.std(), *np.percentile(x, (10, 50, 90)),
        np.abs(np.diff(x, axis=0)).mean(),
        np.abs(np.diff(x, axis=1)).mean(),
        x.mean(axis=0).std(), x.mean(axis=1).std(),
        (x > 0).mean(),
    ], dtype=np.float64)


def input_table(split):
    data = MelPairs(split)
    ids, states, vectors = [], [], []
    for item in data:
        ids.append(int(item["pair_id"]))
        states.append(item["state"])
        vectors.append(features(item["noisy"]))
    return ids, states, np.stack(vectors)


def read_grid(model, split, ids):
    path = HERE / "results" / model / split / "budget_results.csv"
    frame = pd.read_csv(path)
    if frame.duplicated(["pair_id", "steps"]).any():
        raise ValueError(f"Duplicate pair/budget rows in {path}")
    if set(frame["steps"]) != set(BUDGETS):
        raise ValueError(f"Expected budgets {BUDGETS} in {path}")
    if set(frame["pair_id"]) != set(ids):
        raise ValueError(f"Incomplete or mismatched {split} results in {path}")
    matrices = {}
    for column in ("denoised_mse", "noisy_mse", "inference_ms"):
        pivot = frame.pivot(index="pair_id", columns="steps", values=column)
        matrices[column] = pivot.loc[ids, list(BUDGETS)].to_numpy(dtype=float)
    return matrices


def quality_labels(mse, tolerance):
    """Cheapest budget within tolerance of each validation pair's best MSE."""
    best = mse.min(axis=1)
    acceptable = mse <= best[:, None] * (1 + tolerance) + 1e-8
    return np.asarray(BUDGETS)[acceptable.argmax(axis=1)]


def classifier_predictions(model, split, ids, chosen):
    classifier_dir = HERE.parent / "2d_cnn_classifier"
    sys.path.insert(0, str(classifier_dir))
    from model import StateCNN  # noqa: E402

    checkpoint = torch.load(
        classifier_dir / "runs/original_clean_seed42_job_49988/best.pt",
        map_location="cpu",
    )
    net = StateCNN().eval()
    net.load_state_dict(checkpoint["model"], strict=True)
    predictions = []
    with torch.inference_mode():
        for pair_id, steps in zip(ids, chosen):
            path = HERE / "results" / model / split / f"steps_{steps}" / f"{pair_id:04d}.npy"
            x = np.load(path)
            if x.shape != (128, 259) or not np.isfinite(x).all():
                raise ValueError(f"Invalid Mel output: {path}")
            logits = net(torch.from_numpy(x).float()[None, None])
            predictions.append(CLASSES[int(logits.argmax(1).item())])
    return predictions


def metrics_row(name, ids, states, chosen, grid, predictions):
    index = np.asarray([BUDGETS.index(int(step)) for step in chosen])
    positions = np.arange(len(ids))
    mse = grid["denoised_mse"][positions, index]
    noisy = grid["noisy_mse"][positions, index]
    runtime = grid["inference_ms"][positions, index]
    return dict(method=name, n=len(ids), mean_steps=float(np.mean(chosen)),
                mean_inference_ms=float(runtime.mean()),
                mean_noisy_mse=float(noisy.mean()),
                mean_denoised_mse=float(mse.mean()),
                samples_improved=int((mse < noisy).sum()),
                cnn_accuracy=float(accuracy_score(states, predictions)),
                cnn_macro_f1=float(f1_score(states, predictions, labels=CLASSES,
                                            average="macro", zero_division=0)))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("single_scale_pf", "flowse"), required=True)
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="Maximum relative MSE above each validation clip's best budget")
    parser.add_argument("--neighbors", type=int, default=7)
    args = parser.parse_args()
    if args.tolerance < 0 or args.neighbors < 1:
        raise ValueError("Invalid policy hyperparameters")

    val_ids, _, val_x = input_table("validation")
    test_ids, test_states, test_x = input_table("test")
    val_grid = read_grid(args.model, "validation", val_ids)
    test_grid = read_grid(args.model, "test", test_ids)
    val_labels = quality_labels(val_grid["denoised_mse"], args.tolerance)
    scaler = StandardScaler().fit(val_x)
    policy = KNeighborsClassifier(n_neighbors=min(args.neighbors, len(val_ids)),
                                  weights="distance")
    policy.fit(scaler.transform(val_x), val_labels)
    chosen = policy.predict(scaler.transform(test_x)).astype(int)
    if not set(chosen).issubset(BUDGETS):
        raise ValueError("Policy chose an unknown budget")

    summary = []
    for budget in BUDGETS:
        fixed = np.full(len(test_ids), budget, dtype=int)
        predictions = classifier_predictions(args.model, "test", test_ids, fixed)
        summary.append(metrics_row(f"fixed_{budget}", test_ids, test_states,
                                   fixed, test_grid, predictions))
    predictions = classifier_predictions(args.model, "test", test_ids, chosen)
    summary.append(metrics_row("adaptive", test_ids, test_states,
                               chosen, test_grid, predictions))

    # Retrospective upper bound only; it is never used to train or run the policy.
    oracle = quality_labels(test_grid["denoised_mse"], args.tolerance)
    oracle_predictions = classifier_predictions(args.model, "test", test_ids, oracle)
    summary.append(metrics_row("test_oracle_not_deployable", test_ids, test_states,
                               oracle, test_grid, oracle_predictions))

    out = HERE / "results" / args.model
    write_csv(out / "summary.csv", summary)
    details = []
    for i, pair_id in enumerate(test_ids):
        step = int(chosen[i])
        col = BUDGETS.index(step)
        details.append(dict(pair_id=pair_id, state=test_states[i], chosen_steps=step,
                            prediction=predictions[i],
                            noisy_mse=float(test_grid["noisy_mse"][i, col]),
                            denoised_mse=float(test_grid["denoised_mse"][i, col]),
                            inference_ms=float(test_grid["inference_ms"][i, col])))
    write_csv(out / "adaptive_per_sample.csv", details)
    (out / "policy_metadata.json").write_text(json.dumps(dict(
        model=args.model, budgets=BUDGETS, tolerance=args.tolerance,
        neighbors=args.neighbors, features="noisy normalized log-Mel only",
        validation_pairs=len(val_ids), test_pairs=len(test_ids),
        validation_target_budgets=dict(Counter(map(int, val_labels))),
        test_selected_budgets=dict(Counter(map(int, chosen))),
        checkpoint="existing trained model; no retraining",
        test_oracle="retrospective bound only; never used for budget choice",
    ), indent=2) + "\n")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
