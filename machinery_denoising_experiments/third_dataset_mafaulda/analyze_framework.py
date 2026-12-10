"""Evaluate fixed, cascaded and calibrated diagnostic paths on held-out speeds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, recall_score

from train_classifier import LABELS, SEEDS, model_factory

HERE = Path(__file__).resolve().parent
BUDGETS = (3, 4, 8)


def load_role(role):
    m = pd.read_csv(HERE / "manifest.csv")
    m = m[m.role == role].reset_index(drop=True)
    data = {method: [] for method in ("clean", "noisy", "pf3", "pf4", "pf8")}
    for row in m.itertuples(index=False):
        pair = torch.load(row.tensor_path, map_location="cpu")
        data["clean"].append(pair["clean"])
        data["noisy"].append(pair["noisy"])
        for steps in BUDGETS:
            arr = np.load(HERE / f"predictions/steps_{steps}/{row.pair_id:04d}.npy")
            if arr.shape != (128, 259) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid output {row.pair_id}, {steps}")
            data[f"pf{steps}"].append(torch.from_numpy(arr).float())
    return m, {name: torch.stack(values)[:, None] for name, values in data.items()}


def predict_all(net, data):
    out = {}
    with torch.inference_mode():
        for name, x in data.items():
            probabilities = []
            for batch in x.split(16):
                probabilities.append(torch.softmax(net(batch), 1).cpu().numpy())
            out[name] = np.concatenate(probabilities)
    return out


def statistics(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
                fault_recall=float(recall_score(y, pred, pos_label=1, zero_division=0)))


def choose_threshold(prob, y):
    baseline = statistics(y, prob["pf8"].argmax(1))
    candidates = []
    for threshold in np.linspace(0, 1.000001, 102):
        rerun = prob["pf3"].max(1) < threshold
        pred = np.where(rerun[:, None], prob["pf8"], prob["pf3"]).argmax(1)
        metric = statistics(y, pred)
        calls = float((3 + 8 * rerun).mean())
        if (metric["fault_recall"] >= baseline["fault_recall"] - 1e-12
                and metric["macro_f1"] >= baseline["macro_f1"] - 0.01 - 1e-12 and calls < 8):
            candidates.append((calls, -metric["macro_f1"], float(threshold)))
    return min(candidates)[2] if candidates else None


def route(prob, threshold):
    rerun = np.ones(len(prob["pf3"]), dtype=bool) if threshold is None else prob["pf3"].max(1) < threshold
    final = np.where(rerun[:, None], prob["pf8"], prob["pf3"])
    return final, rerun


def scale(p, temperature):
    x = np.log(np.maximum(p, 1e-15)) / temperature
    x -= x.max(1, keepdims=True)
    z = np.exp(x)
    return z / z.sum(1, keepdims=True)


def calibrate(val_probs, val_y, cal_probs, cal_y, cal_sources):
    def loss(log_temperature):
        p = scale(val_probs, np.exp(log_temperature))
        return float(-np.log(np.maximum(p[np.arange(len(val_y)), val_y], 1e-15)).mean())
    fit = minimize_scalar(loss, bounds=(-3, 4), method="bounded")
    if not fit.success:
        raise ValueError("Temperature fitting failed")
    temperature = float(np.exp(fit.x))
    p = scale(cal_probs, temperature)
    nonconformity = 1 - p[np.arange(len(cal_y)), cal_y]
    scores = np.array([nonconformity[cal_sources == source].max() for source in np.unique(cal_sources)])
    rank = int(np.ceil((len(scores) + 1) * .9))
    q = float(np.sort(scores)[rank - 1]) if rank <= len(scores) else 1.0
    return temperature, q, len(scores), rank


def result(name, y, prediction, calls, mse, ms, base):
    accepted = prediction >= 0
    correct = prediction == y
    faulty = y == 1
    result = dict(method=name, n=len(y), auto_decisions=int(accepted.sum()),
                  referred=int((~accepted).sum()), coverage=float(accepted.mean()),
                  accepted_accuracy=float(correct[accepted].mean()) if accepted.any() else None,
                  correct_over_all=float(correct.mean()),
                  accepted_errors=int((accepted & ~correct).sum()),
                  faults=int(faulty.sum()), faults_detected=int(((prediction == 1) & faulty).sum()),
                  faults_referred=int(((~accepted) & faulty).sum()),
                  fault_wrong_automatic=int((accepted & faulty & ~correct).sum()),
                  fault_recall_over_all=float(((prediction == 1) & faulty).sum() / faulty.sum()),
                  mean_calls=float(np.mean(calls)), mean_mse=float(np.mean(mse)),
                  noisy_mse=float(np.mean(base)), mean_model_ms=float(np.mean(ms)))
    if accepted.all():
        result.update(statistics(y, prediction))
    else:
        result.update(accuracy=None, macro_f1=None, fault_recall=None)
    return result


def main():
    torch.set_num_threads(4)
    data = {role: load_role(role) for role in ("validation", "calibration", "test")}
    for a, b in (("validation", "calibration"), ("validation", "test"), ("calibration", "test")):
        for col in ("source_id", "speed_bin", "noise_source_path"):
            if set(data[a][0][col]) & set(data[b][0][col]):
                raise ValueError(f"{col} overlaps between {a} and {b}")
    pf = pd.read_csv(HERE / "results/pf_full.csv")
    if pf.duplicated(["pair_id", "steps"]).any():
        raise ValueError("Duplicate cached PF result")
    test_manifest = data["test"][0]
    ids = test_manifest.pair_id.to_numpy()
    source = test_manifest.source_id.to_numpy()
    y_test = np.array([LABELS.index(v) for v in test_manifest.condition])
    mse = pf.pivot(index="pair_id", columns="steps", values="denoised_mse").loc[ids, list(BUDGETS)].to_numpy()
    runtime = pf.pivot(index="pair_id", columns="steps", values="inference_ms").loc[ids, list(BUDGETS)].to_numpy()
    base = pf[pf.steps == 3].set_index("pair_id").loc[ids, "noisy_mse"].to_numpy()
    rows, details, policies = [], [], []
    for mode in ("clean", "noisy"):
        for seed in SEEDS:
            ck = torch.load(HERE / f"classifiers/{mode}_seed_{seed}.pt", map_location="cpu")
            if (set(ck["train_source_ids"]) | set(ck["validation_source_ids"])) & set(source):
                raise ValueError("Classifier development and test sources overlap")
            net = model_factory().eval()
            net.load_state_dict(ck["model"], strict=True)
            probs = {role: predict_all(net, x) for role, (_, x) in data.items()}
            val_y = np.array([LABELS.index(v) for v in data["validation"][0].condition])
            cal_y = np.array([LABELS.index(v) for v in data["calibration"][0].condition])
            cal_sources = data["calibration"][0].source_id.to_numpy()
            threshold = choose_threshold(probs["validation"], val_y)
            pv, _ = route(probs["validation"], threshold)
            pc, _ = route(probs["calibration"], threshold)
            pt, rerun = route(probs["test"], threshold)
            temperature, quantile, cal_count, rank = calibrate(pv, val_y, pc, cal_y, cal_sources)
            fixed_t, fixed_q, _, _ = calibrate(probs["validation"]["pf8"], val_y,
                                                 probs["calibration"]["pf8"], cal_y, cal_sources)
            costs = np.full(len(ids), 8) if threshold is None else 3 + 8 * rerun
            route_mse = np.where(rerun, mse[:, 2], mse[:, 0])
            route_ms = runtime[:, 2] if threshold is None else runtime[:, 0] + rerun * runtime[:, 2]
            methods = {"clean": (probs["test"]["clean"].argmax(1), np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))),
                       "noisy": (probs["test"]["noisy"].argmax(1), np.zeros(len(ids)), base, np.zeros(len(ids))),
                       "fixed3": (probs["test"]["pf3"].argmax(1), np.full(len(ids), 3), mse[:, 0], runtime[:, 0]),
                       "fixed4": (probs["test"]["pf4"].argmax(1), np.full(len(ids), 4), mse[:, 1], runtime[:, 1]),
                       "fixed8": (probs["test"]["pf8"].argmax(1), np.full(len(ids), 8), mse[:, 2], runtime[:, 2]),
                       "cascade": (pt.argmax(1), costs, route_mse, route_ms)}
            for name, p, t, q, calls, err, ms in (
                    ("cascade_uncertain", pt, temperature, quantile, costs, route_mse, route_ms),
                    ("fixed8_uncertain", probs["test"]["pf8"], fixed_t, fixed_q, np.full(len(ids), 8), mse[:, 2], runtime[:, 2])):
                sets = (1 - scale(p, t)) <= q
                prediction = np.where(sets.sum(1) == 1, sets.argmax(1), -1)
                methods[name] = (prediction, calls, err, ms)
            for name, (pred, calls, err, ms) in methods.items():
                rows.append(dict(classifier=mode, seed=seed, source_recordings=len(set(source)),
                                 **result(name, y_test, pred, calls, err, ms, base)))
                details.extend(dict(classifier=mode, seed=seed, method=name, pair_id=int(ids[i]),
                    source_id=int(source[i]), true_condition=LABELS[y_test[i]],
                    prediction="uncertain" if pred[i] < 0 else LABELS[pred[i]]) for i in range(len(ids)))
            policies.append(dict(classifier=mode, seed=seed, threshold=threshold, temperature=temperature,
                                 quantile=quantile, calibration_sources=cal_count, rank=rank,
                                 fixed8_temperature=fixed_t, fixed8_quantile=fixed_q))
            print(f"Analyzed {mode}, seed {seed}", flush=True)
    out = HERE / "results"
    pd.DataFrame(rows).to_csv(out / "framework_summary.csv", index=False)
    pd.DataFrame(details).to_csv(out / "framework_decisions.csv", index=False)
    (out / "framework_policies.json").write_text(json.dumps(policies, indent=2) + "\n")
    print(pd.DataFrame(rows)[["classifier", "seed", "method", "accuracy", "fault_recall_over_all", "coverage", "mean_calls", "mean_mse"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
