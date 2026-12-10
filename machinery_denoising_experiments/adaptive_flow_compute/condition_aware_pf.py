"""Validation-trained, condition-aware inference-budget router for single-scale PF.

The router sees only the noisy Mel and a frozen clean-trained classifier's
noisy-input probabilities at deployment. It chooses one complete PF run; the
saved fixed-budget trajectories are independent, so this is budget routing,
not a mid-trajectory early exit. Test labels/clean targets are for reporting.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
CLASSIFIER_DIR = HERE.parent / "2d_cnn_classifier"
sys.path.insert(0, str(CLASSIFIER_DIR))
from model import StateCNN  # noqa: E402
from select_budget import BUDGETS, CLASSES, features, read_grid  # noqa: E402
from experiment_common import MelPairs  # noqa: E402

MODEL = "single_scale_pf"
OUT = HERE / "results" / MODEL / "condition_aware"
LEAVES = (3, 8, 16)
STEP_PENALTIES = (0.0, 0.01, 0.03, 0.06)
QUALITY_WEIGHT = 0.05
SELECTION_STEP_PENALTY = 0.003


def load_classifier():
    checkpoint = torch.load(
        CLASSIFIER_DIR / "runs/original_clean_seed42_job_49988/best.pt",
        map_location="cpu",
    )
    net = StateCNN().eval()
    net.load_state_dict(checkpoint["model"], strict=True)
    return net


def noisy_inputs(split, classifier):
    """Read noisy-only features and report the per-clip CPU router overhead."""
    data = MelPairs(split)
    ids, states, vectors, groups, elapsed = [], [], [], [], []
    with torch.inference_mode():
        for index in range(len(data)):
            item = data[index]
            start = time.perf_counter()
            mel = item["noisy"]
            vector = features(mel)
            probability = torch.softmax(classifier(mel[None, None]), dim=1)[0].numpy()
            x = np.concatenate((vector, probability,
                                [float(-np.sum(probability * np.log(probability + 1e-12))),
                                 float(np.sort(probability)[-1] - np.sort(probability)[-2])]))
            elapsed.append(1000 * (time.perf_counter() - start))
            ids.append(int(item["pair_id"]))
            states.append(item["state"])
            # Mixing assigned three consecutive pair IDs to each original
            # clean source (one each at +6, 0, and -6 dB). Saved clean_wav
            # paths are per-mixture copies, so they cannot serve as groups.
            groups.append(int(item["pair_id"]) // 3)
            vectors.append(x)
    return ids, states, np.stack(vectors), groups, np.asarray(elapsed)


def output_predictions(split, ids, classifier):
    """Frozen classifier predictions for every saved budget; no model training."""
    predicted = np.empty((len(ids), len(BUDGETS)), dtype=object)
    with torch.inference_mode():
        for col, budget in enumerate(BUDGETS):
            for row, pair_id in enumerate(ids):
                path = HERE / "results" / MODEL / split / f"steps_{budget}" / f"{pair_id:04d}.npy"
                mel = np.load(path)
                if mel.shape != (128, 259) or not np.isfinite(mel).all():
                    raise ValueError(f"Invalid or missing cached PF output: {path}")
                logits = classifier(torch.from_numpy(mel).float()[None, None])
                predicted[row, col] = CLASSES[int(logits.argmax(1).item())]
    return predicted


def rewards(states, predictions, grid, step_penalty):
    correct = (predictions == np.asarray(states)[:, None]).astype(float)
    relative_mse = grid["denoised_mse"] / np.maximum(grid["noisy_mse"], 1e-8)
    return (correct - QUALITY_WEIGHT * relative_mse
            - step_penalty * np.asarray(BUDGETS)[None, :] / 8.0)


def choose(regressor, scaled, step_penalty):
    predicted = regressor.predict(scaled)
    # Apply the known compute cost exactly rather than expecting the forest
    # to learn a constant subtraction from its reward targets.
    utility = predicted - step_penalty * np.asarray(BUDGETS)[None, :] / 8.0
    return utility.argmax(axis=1)


def fit_model(x, states, predictions, grid, leaf):
    # Fit unpenalized diagnostic/quality utility once; each candidate policy
    # then varies only its explicit per-step compute penalty.
    target = rewards(states, predictions, grid, step_penalty=0.0)
    model = RandomForestRegressor(n_estimators=160, min_samples_leaf=leaf,
                                  max_features=0.8, n_jobs=4, random_state=42)
    model.fit(x, target)
    return model


def policy_score(states, predicted, indices):
    selected = predicted[np.arange(len(indices)), indices]
    macro_f1 = f1_score(states, selected, labels=CLASSES, average="macro",
                        zero_division=0)
    steps = np.asarray(BUDGETS)[indices]
    return float(macro_f1 - SELECTION_STEP_PENALTY * steps.mean())


def select_hyperparameters(x, groups, states, predictions, grid):
    if len(set(groups)) < 5:
        raise ValueError("Need at least five distinct validation source clips")
    folds = list(GroupKFold(n_splits=5).split(x, states, groups))
    rows = []
    for leaf in LEAVES:
        oof_utility = np.full((len(x), len(BUDGETS)), np.nan)
        for train, holdout in folds:
            scaler = StandardScaler().fit(x[train])
            model = fit_model(scaler.transform(x[train]),
                              np.asarray(states)[train], predictions[train],
                              {key: value[train] for key, value in grid.items()}, leaf)
            oof_utility[holdout] = model.predict(scaler.transform(x[holdout]))
        if not np.isfinite(oof_utility).all():
            raise ValueError("Incomplete source-group cross-validation")
        for penalty in STEP_PENALTIES:
            choice = (oof_utility - penalty * np.asarray(BUDGETS)[None, :] / 8).argmax(1)
            selected = predictions[np.arange(len(x)), choice]
            steps = np.asarray(BUDGETS)[choice]
            rows.append(dict(min_samples_leaf=leaf, step_penalty=penalty,
                             source_cv_accuracy=float(accuracy_score(states, selected)),
                             source_cv_macro_f1=float(f1_score(states, selected,
                                    labels=CLASSES, average="macro", zero_division=0)),
                             source_cv_mean_steps=float(steps.mean()),
                             selection_score=policy_score(states, predictions, choice)))
    # Fixed tie break favors simpler forests and fewer steps; no test metric is used.
    return max(rows, key=lambda row: (row["selection_score"],
                                      -row["source_cv_mean_steps"],
                                      row["min_samples_leaf"])), rows


def report_row(method, ids, states, indices, predictions, grid, overhead_ms=0.0):
    positions = np.arange(len(ids))
    selected = predictions[positions, indices]
    mse = grid["denoised_mse"][positions, indices]
    noisy = grid["noisy_mse"][positions, indices]
    runtime = grid["inference_ms"][positions, indices]
    steps = np.asarray(BUDGETS)[indices]
    return dict(method=method, n=len(ids), mean_steps=float(steps.mean()),
                mean_pf_inference_ms=float(runtime.mean()),
                mean_router_cpu_ms=float(overhead_ms),
                estimated_serial_ms=float(runtime.mean() + overhead_ms),
                mean_noisy_mse=float(noisy.mean()), mean_denoised_mse=float(mse.mean()),
                samples_improved=int((mse < noisy).sum()),
                cnn_accuracy=float(accuracy_score(states, selected)),
                cnn_macro_f1=float(f1_score(states, selected, labels=CLASSES,
                                            average="macro", zero_division=0)),
                broken_recall=float(np.mean(selected[np.asarray(states) == "broken"] == "broken")))


def save_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    classifier = load_classifier()
    val_ids, val_states, val_x, val_groups, _ = noisy_inputs("validation", classifier)
    test_ids, test_states, test_x, test_groups, test_overhead = noisy_inputs("test", classifier)
    if len(set(val_groups)) != 54 or len(set(test_groups)) != 55:
        raise ValueError("Unexpected number of original clean source clips")
    if set(val_groups) & set(test_groups):
        raise ValueError("Validation and test share original source IDs")
    val_grid = read_grid(MODEL, "validation", val_ids)
    test_grid = read_grid(MODEL, "test", test_ids)
    val_predictions = output_predictions("validation", val_ids, classifier)
    best, cv_rows = select_hyperparameters(val_x, val_groups, val_states,
                                           val_predictions, val_grid)
    print("Selected using source-group validation CV:", best, flush=True)
    scaler = StandardScaler().fit(val_x)
    policy = fit_model(scaler.transform(val_x), val_states, val_predictions,
                       val_grid, int(best["min_samples_leaf"]))
    # The test policy sees only the noisy input features. Its tiny forest
    # prediction overhead is measured separately from the feature/CNN overhead.
    start = time.perf_counter()
    test_choice = choose(policy, scaler.transform(test_x), best["step_penalty"])
    predict_ms = 1000 * (time.perf_counter() - start) / len(test_ids)
    test_predictions = output_predictions("test", test_ids, classifier)
    overhead_ms = float(test_overhead.mean() + predict_ms)
    rows = []
    for col, budget in enumerate(BUDGETS):
        rows.append(report_row(f"fixed_{budget}", test_ids, test_states,
                               np.full(len(test_ids), col), test_predictions, test_grid))
    rows.append(report_row("condition_aware", test_ids, test_states,
                           test_choice, test_predictions, test_grid, overhead_ms))
    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUT / "summary.csv", rows)
    save_csv(OUT / "validation_cv.csv", cv_rows)
    details = []
    for i, pair_id in enumerate(test_ids):
        col = int(test_choice[i])
        details.append(dict(pair_id=pair_id, state=test_states[i],
                            chosen_steps=BUDGETS[col], prediction=test_predictions[i, col],
                            denoised_mse=float(test_grid["denoised_mse"][i, col]),
                            pf_inference_ms=float(test_grid["inference_ms"][i, col])))
    save_csv(OUT / "test_choices.csv", details)
    metadata = dict(model=MODEL, method="pre-inference budget routing",
                    chosen_validation_cv=best, validation_pairs=len(val_ids),
                    validation_sources=len(set(val_groups)), test_pairs=len(test_ids),
                    selected_steps=dict(Counter(map(int, np.asarray(BUDGETS)[test_choice]))),
                    test_label_use="reporting only; no policy fitting or tuning",
                    router_cpu_ms_excludes="tensor file loading and Mel computation",
                    inference_ms_source="cached GPU fixed-budget evaluation")
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
