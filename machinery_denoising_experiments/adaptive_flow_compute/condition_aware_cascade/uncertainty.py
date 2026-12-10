"""Exploratory source-group calibration and selective condition prediction.

The neural checkpoints were selected using the existing validation set. These
retrospective calibration results do not establish formal coverage guarantees
or generalization to new machines; fresh independent calibration/test data
are required for those claims.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiment import ROOT, CLASSES, BUDGETS, fixed, simulate, probabilities, load_classifier, read_grid  # noqa: E402
from experiment_common import MelPairs  # noqa: E402

OUT = ROOT / "results/single_scale_pf/condition_aware_cascade/uncertainty"


def rescale(probability, temperature):
    logits = np.log(np.maximum(probability, 1e-15)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exponent = np.exp(logits)
    return exponent / exponent.sum(axis=1, keepdims=True)


def decide(probability, temperature, quantile):
    """Deployment decision: probabilities only; no labels or clean targets."""
    scaled = rescale(np.atleast_2d(probability), temperature)
    included = (1 - scaled) <= quantile
    labels = np.array([CLASSES[int(row.argmax())] if count == 1 else "uncertain"
                       for row, count in zip(included, included.sum(axis=1))])
    return labels, included, scaled


@torch.inference_mode()
def infer(noisy, pair_id, model, prompt, classifier, device, policy):
    """Run the calibrated cascade on one normalized [128,259] noisy Mel.

    Models are loaded once by the caller. No clean target or condition label
    enters this API. Returns a normalized output Mel and an audit dictionary.
    """
    from evaluate_budgets import predict
    if noisy.shape != (128, 259) or not torch.isfinite(noisy).all():
        raise ValueError("Expected a finite normalized Mel with shape [128,259]")
    threshold = policy["route_threshold"]
    initial_steps = 8 if threshold is None else 3
    output = predict("single_scale_pf", model, prompt, noisy[None].to(device),
                     pair_id, initial_steps, device)
    probability = torch.softmax(classifier(output[None, None]), 1)[0].cpu().numpy()
    rerun = threshold is not None and float(probability.max()) < threshold
    if rerun:
        output = predict("single_scale_pf", model, prompt, noisy[None].to(device), pair_id, 8, device)
        probability = torch.softmax(classifier(output[None, None]), 1)[0].cpu().numpy()
    labels, sets, calibrated = decide(probability, policy["temperature"], policy["nonconformity_quantile"])
    return output, dict(prediction=labels[0], candidate_conditions=list(np.asarray(CLASSES)[sets[0]]),
                        calibrated_probabilities=calibrated[0].tolist(),
                        model_calls=initial_steps + (8 if rerun else 0), rerun_8=bool(rerun))


def dataset(split):
    rows = MelPairs(split).rows
    return rows.pair_id.to_numpy(dtype=int), rows.state.to_numpy(), rows.pair_id.to_numpy(dtype=int) // 3


def choose_development_threshold(states, probs, grid):
    baseline = fixed(states, probs, grid, 8)
    candidates = []
    for threshold in np.linspace(0, 1.000001, 102):
        row, _, _ = simulate(states, probs, grid, threshold)
        if (row["broken_recall"] >= baseline["broken_recall"] - 1e-12
                and row["macro_f1"] >= baseline["macro_f1"] - 0.01 - 1e-12
                and row["mean_steps"] < 8):
            candidates.append((row["mean_steps"], -row["macro_f1"], float(threshold)))
    return min(candidates)[2] if candidates else None


def route(probs, threshold):
    rerun = np.ones(len(probs), dtype=bool) if threshold is None else probs[:, 0].max(axis=1) < threshold
    return probs[np.arange(len(probs)), rerun.astype(int)], rerun


def summarize(name, states, labels, sets, groups):
    accepted = labels != "uncertain"
    correct = labels == states
    broken = states == "broken"
    truth_indices = np.array([CLASSES.index(s) for s in states])
    covered = sets[np.arange(len(states)), truth_indices]
    return dict(method=name, n=len(states), automatic_decisions=int(accepted.sum()),
                referred=int((~accepted).sum()), decision_coverage=float(accepted.mean()),
                automatic_accuracy=float(correct[accepted].mean()) if accepted.any() else None,
                automatically_correct_fraction=float(correct.mean()),
                accepted_errors=int((accepted & ~correct).sum()),
                broken_total=int(broken.sum()),
                broken_automatically_detected=int(((labels == "broken") & broken).sum()),
                broken_referred=int(((~accepted) & broken).sum()),
                broken_wrong_automatic_label=int((accepted & broken & ~correct).sum()),
                prediction_set_coverage=float(covered.mean()),
                source_all_variants_set_coverage=float(np.mean([covered[groups == g].all() for g in np.unique(groups)])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be between zero and one")
    torch.set_num_threads(4)
    net = load_classifier()
    ids, states, groups = dataset("validation")
    source = pd.DataFrame(dict(source_id=groups, state=states)).drop_duplicates()
    if source.source_id.duplicated().any():
        raise ValueError("Source has conflicting conditions")
    develop, remainder = train_test_split(source, train_size=1/3, stratify=source.state, random_state=args.seed)
    temperature_set, calibration = train_test_split(remainder, test_size=0.5, stratify=remainder.state, random_state=args.seed)
    parts = [set(frame.source_id) for frame in (develop, temperature_set, calibration)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    masks = [np.isin(groups, list(part)) for part in parts]
    probs = probabilities("validation", ids, net)
    grid = read_grid("single_scale_pf", "validation", ids)
    threshold = choose_development_threshold(states[masks[0]], probs[masks[0]],
                                             {k: v[masks[0]] for k, v in grid.items()})
    routed, _ = route(probs, threshold)
    targets = np.array([CLASSES.index(s) for s in states])
    temp_probs, temp_targets = routed[masks[1]], targets[masks[1]]
    def nll(log_temperature):
        p = rescale(temp_probs, np.exp(log_temperature))
        return float(-np.log(np.maximum(p[np.arange(len(p)), temp_targets], 1e-15)).mean())
    fit = minimize_scalar(nll, bounds=(-3, 4), method="bounded")
    if not fit.success:
        raise RuntimeError("Temperature fit failed")
    temperature = float(np.exp(fit.x))
    calibrated = rescale(routed[masks[2]], temperature)
    nonconformity = 1 - calibrated[np.arange(len(calibrated)), targets[masks[2]]]
    cal_groups = groups[masks[2]]
    scores = np.array([nonconformity[cal_groups == group].max() for group in np.unique(cal_groups)])
    rank = int(np.ceil((len(scores) + 1) * (1 - args.alpha)))
    quantile = float(np.sort(scores)[rank - 1]) if rank <= len(scores) else 1.0
    OUT.mkdir(parents=True, exist_ok=True)
    policy = dict(alpha=args.alpha, seed=args.seed, route_threshold=threshold, temperature=temperature,
                  nonconformity_quantile=quantile, calibration_sources=len(scores), quantile_rank=rank,
                  scope="exploratory; base neural checkpoints were selected on this validation set",
                  deployment="singleton prediction set gives a label; empty or multi-class set gives uncertain",
                  statistical_limit="exchangeability of independent source groups is required for coverage theory; independent motors are absent here")
    (OUT / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    role = np.select(masks, ["route_development", "temperature_fit", "conformal_calibration"], default="ERROR")
    pd.DataFrame(dict(pair_id=ids, source_id=groups, state=states, role=role)).to_csv(OUT / "validation_roles.csv", index=False)
    test_ids, test_states, test_groups = dataset("test")
    if set(test_groups) & set(groups):
        raise ValueError("Validation and test sources overlap")
    test_probs = probabilities("test", test_ids, net)
    final_probs, rerun = route(test_probs, threshold)
    labels, sets, scaled = decide(final_probs, temperature, quantile)
    forced = np.asarray(CLASSES)[final_probs.argmax(axis=1)]
    fixed8 = np.asarray(CLASSES)[test_probs[:, 1].argmax(axis=1)]
    summary = [summarize("fixed_8_forced", test_states, fixed8, np.eye(3, dtype=bool)[test_probs[:, 1].argmax(axis=1)], test_groups),
               summarize("cascade_forced", test_states, forced, np.eye(3, dtype=bool)[final_probs.argmax(axis=1)], test_groups),
               summarize("cascade_calibrated_uncertainty", test_states, labels, sets, test_groups)]
    pd.DataFrame(summary).to_csv(OUT / "exploratory_test_summary.csv", index=False)
    frame = pd.DataFrame(dict(pair_id=test_ids, source_id=test_groups, state=test_states, prediction=labels,
                              forced_prediction=forced, prediction_set=["|".join(np.array(CLASSES)[row]) for row in sets],
                              set_size=sets.sum(axis=1), calibrated_confidence=scaled.max(axis=1), rerun_8=rerun,
                              model_calls=np.full(len(rerun), 8) if threshold is None else 3 + 8 * rerun.astype(int)))
    frame.to_csv(OUT / "exploratory_test_decisions.csv", index=False)
    print(json.dumps(policy, indent=2), flush=True)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
