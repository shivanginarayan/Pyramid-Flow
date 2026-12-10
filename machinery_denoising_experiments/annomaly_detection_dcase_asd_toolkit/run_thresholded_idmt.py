"""Calibrate ASDKit raw_spec scores on normal validation, then test accuracy."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from run_broken_only_idmt import HERE, load_data
from run_raw_spec_idmt import features, scores


VALIDATION = HERE / "pf_validation_normals"
OUTPUT = HERE / "results/raw_spec_idmt_broken_only_thresholded"
NORMAL_QUANTILE = 0.95


def load_validation(reference_and_test):
    val = pd.read_csv(VALIDATION / "manifest.csv")
    if (len(val) != 101 or val.pair_id.nunique() != 101
            or val.clean_source_path.nunique() != 35
            or set(val.state) != {"good", "heavyload"}
            or set(val.split) != {"val"}):
        raise ValueError("Expected 101 good/heavy-load validation mixtures from 35 sources")
    val = val.rename(columns={"noisy_wav": "noisy_output_path",
                              "clean_wav": "clean_output_path",
                              "snr_db": "snr_db_requested"})
    val["role"] = "calibration"
    columns = ["pair_id", "clean_source_path", "state", "snr_db_requested",
               "noise_class", "role", "noisy_output_path", "clean_output_path", "output_wav"]
    data = pd.concat([reference_and_test[columns], val[columns]], ignore_index=True)
    if (len(data) != 713 or data.pair_id.nunique() != 713
            or data.groupby("clean_source_path").role.nunique().max() != 1):
        raise ValueError("Reference, validation or test identities overlap")
    for path in val.output_wav:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return data


def main():
    torch.set_num_threads(2)
    reference_and_test, configs = load_data()
    data = load_validation(reference_and_test)
    print(pd.crosstab(data.role, data.state).to_string(), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT / "split_manifest.csv", index=False)
    reference_mask = (data.role == "reference").to_numpy()
    calibration_mask = (data.role == "calibration").to_numpy()
    test_mask = (data.role == "evaluation").to_numpy()
    rows, calibration_rows, test_rows = [], [], []
    for modality in ("clean", "noisy", "pf"):
        vectors = features(data, modality)
        anomaly_scores = scores(vectors, reference_mask)
        # Choose the operating point without using broken labels or test data.
        threshold = float(np.quantile(anomaly_scores[calibration_mask],
                                      NORMAL_QUANTILE, method="higher"))
        test = data.loc[test_mask, ["pair_id", "clean_source_path", "state",
                                    "snr_db_requested", "noise_class"]].copy()
        test["modality"] = modality
        test["anomaly_score"] = anomaly_scores[test_mask]
        test["threshold"] = threshold
        test["predicted_broken"] = test.anomaly_score > threshold
        test["is_broken"] = test.state == "broken"
        truth = test.is_broken.astype(int)
        prediction = test.predicted_broken.astype(int)
        rows.append(dict(
            modality=modality, threshold=threshold,
            n_calibration=int(calibration_mask.sum()), n_test=len(test),
            n_normal=int((truth == 0).sum()), n_broken=int((truth == 1).sum()),
            accuracy=float(accuracy_score(truth, prediction)),
            balanced_accuracy=float(balanced_accuracy_score(truth, prediction)),
            broken_recall=float(recall_score(truth, prediction)),
            normal_specificity=float(((prediction == 0) & (truth == 0)).sum() / (truth == 0).sum()),
            broken_precision=float(precision_score(truth, prediction, zero_division=0)),
            broken_f1=float(f1_score(truth, prediction, zero_division=0)),
            false_alarms=int(((prediction == 1) & (truth == 0)).sum()),
            missed_broken=int(((prediction == 0) & (truth == 1)).sum()),
            auroc=float(roc_auc_score(truth, test.anomaly_score)),
        ))
        calibration = data.loc[calibration_mask, ["pair_id", "clean_source_path", "state"]].copy()
        calibration["modality"] = modality
        calibration["anomaly_score"] = anomaly_scores[calibration_mask]
        calibration_rows.append(calibration)
        test_rows.append(test)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(calibration_rows, ignore_index=True).to_csv(OUTPUT / "calibration_scores.csv", index=False)
    pd.concat(test_rows, ignore_index=True).to_csv(OUTPUT / "per_pair_predictions.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "normal_states": ["good", "heavyload"], "anomaly_state": "broken",
        "calibration": "101 existing validation normal mixtures; 95th percentile of each modality's scores; higher quantile; strict greater-than threshold",
        "reference": "453 existing PF-denoised good/heavy-load training mixtures, 161 source clips",
        "evaluation": "159 held-out test mixtures, 102 normal and 57 broken",
        "frontend": "ASDKit raw_spec time_mean, 16 kHz, 1024 FFT, 512 hop, 128 Mel",
        "backend": "ASDKit cosine 1-NN formula; separate reference and calibration for clean, noisy and PF modalities",
        "pf_checkpoint": configs[0]["checkpoint"],
        "validation_manifest": str((VALIDATION / "manifest.csv").resolve()),
        "validation_manifest_sha256": hashlib.sha256((VALIDATION / "manifest.csv").read_bytes()).hexdigest(),
        "limitation": "Threshold is an explicit 5% nominal normal-calibration false-alarm operating point, not supplied by ASDKit or optimized on test labels; machine/session independence is unestablished.",
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
