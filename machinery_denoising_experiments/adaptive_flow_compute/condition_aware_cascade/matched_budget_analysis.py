"""Exploratory fixed and random budget controls for a frozen PF cascade."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from experiment import CLASSES, BUDGETS, probabilities, load_classifier, read_grid  # noqa: E402
from experiment_common import MelPairs  # noqa: E402

BASE = ROOT / "results/single_scale_pf/condition_aware_cascade"
OUT = BASE / "matched_budget"


def scores(states, predictions):
    return dict(accuracy=float(accuracy_score(states, predictions)),
                macro_f1=float(f1_score(states, predictions, labels=CLASSES, average="macro", zero_division=0)),
                broken_recall=float(recall_score(states, predictions, labels=["broken"], average="macro", zero_division=0)))


def fixed_predictions(split, ids, budget, classifier):
    result = []
    with torch.inference_mode():
        for pair_id in ids:
            path = ROOT / f"results/single_scale_pf/{split}/steps_{budget}/{pair_id:04d}.npy"
            mel = np.load(path)
            if mel.shape != (128, 259) or not np.isfinite(mel).all():
                raise ValueError(f"Invalid cached output {path}")
            result.append(CLASSES[int(classifier(torch.from_numpy(mel).float()[None, None]).argmax(1).item())])
    return np.array(result)


def main():
    torch.set_num_threads(4)
    policy = json.loads((BASE / "policy.json").read_text())
    if policy["threshold"] is None:
        raise ValueError("The frozen policy selected a fixed-eight fallback")
    net = load_classifier()
    rows, grouped, allocations = [], [], []
    rng = np.random.RandomState(42)
    for split in ("validation", "test"):
        data = MelPairs(split)
        ids = data.rows.pair_id.to_numpy(dtype=int)
        states = data.rows.state.to_numpy()
        snrs = data.rows.snr_db.to_numpy()
        grid = read_grid("single_scale_pf", split, ids)
        probabilities_3_8 = probabilities(split, ids, net)
        p3, p8 = (np.asarray(CLASSES)[probabilities_3_8[:, i].argmax(axis=1)] for i in (0, 1))
        preds = {3: p3, 4: fixed_predictions(split, ids, 4, net), 8: p8}
        rerun = probabilities_3_8[:, 0].max(axis=1) < policy["threshold"]
        cascade_pred = np.where(rerun, p8, p3)
        ix3, ix4, ix8 = (BUDGETS.index(i) for i in (3, 4, 8))
        casc_mse = np.where(rerun, grid["denoised_mse"][:, ix8], grid["denoised_mse"][:, ix3])
        casc_ms = grid["inference_ms"][:, ix3] + rerun * grid["inference_ms"][:, ix8]
        target_calls = float((3 + 8 * rerun).mean())
        # A direct 8-step run costs 8 calls, whereas a cascade rerun costs 11.
        # Match total calls to within 2.5 / N calls per mixture.
        n_long = int(round(len(ids) * (target_calls - 3) / 5))
        n_long = max(0, min(len(ids), n_long))
        def add(method, choice, mse, steps, times):
            rows.append(dict(split=split, method=method, n=len(ids), mean_calls=float(np.mean(steps)),
                             mean_model_ms=float(np.mean(times)), mse=float(np.mean(mse)), **scores(states, choice)))
            for snr in sorted(set(snrs)):
                mask = snrs == snr
                grouped.append(dict(split=split, method=method, snr_db=snr, n=int(mask.sum()),
                                    mean_calls=float(np.mean(np.asarray(steps)[mask])), mse=float(np.mean(mse[mask])),
                                    accuracy=float(accuracy_score(states[mask], choice[mask]))))
        for budget, col in ((3, ix3), (4, ix4), (8, ix8)):
            add(f"fixed_{budget}", preds[budget], grid["denoised_mse"][:, col],
                np.full(len(ids), budget), grid["inference_ms"][:, col])
        add("cascade", cascade_pred, casc_mse, 3 + 8 * rerun, casc_ms)
        for trial in range(2000):
            choose8 = np.zeros(len(ids), dtype=bool)
            choose8[rng.choice(len(ids), n_long, replace=False)] = True
            prediction = np.where(choose8, p8, p3)
            vals = scores(states, prediction)
            allocations.append(dict(split=split, trial=trial, mean_calls=float(3 + 5 * choose8.mean()),
                mean_model_ms=float(np.where(choose8, grid["inference_ms"][:, ix8], grid["inference_ms"][:, ix3]).mean()),
                mse=float(np.where(choose8, grid["denoised_mse"][:, ix8], grid["denoised_mse"][:, ix3]).mean()), **vals))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "fixed_and_cascade.csv", index=False)
    pd.DataFrame(grouped).to_csv(OUT / "by_snr.csv", index=False)
    rand = pd.DataFrame(allocations)
    rand.to_csv(OUT / "random_allocations.csv", index=False)
    metrics = ["mean_calls", "mean_model_ms", "mse", "accuracy", "macro_f1", "broken_recall"]
    summaries = []
    for split, group in rand.groupby("split"):
        entry = {"split": split, "allocations": len(group)}
        for metric in metrics:
            entry[metric + "_mean"] = float(group[metric].mean())
            entry[metric + "_p025"] = float(group[metric].quantile(.025))
            entry[metric + "_p975"] = float(group[metric].quantile(.975))
        summaries.append(entry)
    pd.DataFrame(summaries).to_csv(OUT / "random_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
