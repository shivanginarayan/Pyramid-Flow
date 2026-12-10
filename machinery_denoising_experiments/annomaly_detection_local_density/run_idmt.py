"""IDMT adaptation of MERL's local-density ratio for ASDKit raw_spec embeddings."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
ASDKIT = HERE.parent / "annomaly_detection_dcase_asd_toolkit"
sys.path.insert(0, str(ASDKIT))
from run_broken_only_idmt import load_data  # noqa: E402
from run_raw_spec_idmt import features  # noqa: E402
from run_thresholded_idmt import load_validation  # noqa: E402

OUTPUT = HERE / "results/idmt_broken_only"
K = 1  # MERL's published conf.yaml uses norm_type=ratio and norm_param=1.
QUANTILE = 0.95  # Existing IDMT threshold experiment's declared operating point.


def score(vectors, reference_mask):
    """Implement MERL utils.get_scores ratio/K=1, with one machine ID.

    MERL uses 0.5*(1-cosine), divides distances to each normal reference by
    that reference's nearest *other* normal-reference distance, and takes the
    minimum. The raw score is the minimum unnormalized distance.
    """
    unit = vectors.astype(np.float64)
    unit /= np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
    reference = unit[reference_mask]
    pairwise = np.maximum(0.0, 0.5 * (1.0 - unit @ reference.T))
    reference_dist = np.maximum(0.0, 0.5 * (1.0 - reference @ reference.T))
    np.fill_diagonal(reference_dist, np.inf)
    local_scale = np.partition(reference_dist, K - 1, axis=1)[:, K - 1]
    if np.any(local_scale <= 1e-12):
        raise ValueError("Zero local density scale: duplicated reference embedding")
    return pairwise.min(axis=1), (pairwise / local_scale[None, :]).min(axis=1)


def evaluate(data, anomaly_scores, modality, method):
    calibration = data.role == "calibration"
    test = data.role == "evaluation"
    threshold = float(np.quantile(anomaly_scores[calibration], QUANTILE, method="higher"))
    result = data.loc[test, ["pair_id", "clean_source_path", "state", "snr_db_requested"]].copy()
    result["modality"] = modality
    result["method"] = method
    result["anomaly_score"] = anomaly_scores[test]
    result["threshold"] = threshold
    result["actual_broken"] = result.state == "broken"
    result["predicted_broken"] = result.anomaly_score > threshold
    truth = result.actual_broken.to_numpy()
    pred = result.predicted_broken.to_numpy()
    tp, tn = int((truth & pred).sum()), int((~truth & ~pred).sum())
    fp, fn = int((~truth & pred).sum()), int((truth & ~pred).sum())
    summary = dict(method=method, modality=modality, n_test=len(result),
                   n_normal=int((~truth).sum()), n_broken=int(truth.sum()),
                   threshold=threshold, auroc=float(roc_auc_score(truth, result.anomaly_score)),
                   accuracy=(tp + tn) / len(result), broken_recall=tp / (tp + fn),
                   normal_specificity=tn / (tn + fp), false_alarms=fp, missed_broken=fn)
    return summary, result


def main():
    torch.set_num_threads(2)
    original, _ = load_data()
    data = load_validation(original)
    reference_mask = (data.role == "reference").to_numpy()
    if (int(reference_mask.sum()) != 453 or (data.role == "calibration").sum() != 101
            or (data.role == "evaluation").sum() != 159):
        raise ValueError("Unexpected IDMT split")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary, predictions = [], []
    for modality in ("clean", "noisy", "pf"):
        vectors = features(data, modality)
        # Three mixture rows share the identical clean source waveform. The
        # paper's local-scale denominator requires another *distinct* normal
        # reference, so use one clean reference per source for this control.
        modality_reference = (reference_mask & ~data.clean_source_path.duplicated().to_numpy()
                              if modality == "clean" else reference_mask)
        raw, ratio = score(vectors, modality_reference)
        for method, values in (("raw_cosine_1nn", raw), ("local_density_ratio_k1", ratio)):
            row, result = evaluate(data, values, modality, method)
            summary.append(row)
            predictions.append(result)
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT / "per_pair_predictions.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "paper": "Wilkinghoff et al., Local Density-Based Anomaly Score Normalization for Domain Generalization",
        "official_code": "https://github.com/merlresearch/anomaly-score-normalization",
        "official_commit": "b9998bd73d3ab376eb373f4ce79876eb4f586986",
        "formula_source": "utils.py:get_scores and get_pairwise_distance, ratio K=1",
        "frontend": "ASDKit raw_spec 128-dimensional time-mean embedding",
        "reference": "453 normal train mixtures (good + heavy load)",
        "clean_control_reference": "161 distinct clean training source clips; duplicated clean waveforms were removed to avoid a zero local-density denominator",
        "calibration": "101 normal validation mixtures, 95th-percentile threshold per modality/method",
        "test": "159 mixtures (102 normal, 57 broken)",
        "pair_manifest_sha256": hashlib.sha256((ASDKIT.parent.parent / "finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv").read_bytes()).hexdigest(),
        "adaptation": "One machine ID and no known source/target-domain labels; this tests normalization on IDMT, not the paper's multi-domain setting.",
    }, indent=2) + "\n")
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
