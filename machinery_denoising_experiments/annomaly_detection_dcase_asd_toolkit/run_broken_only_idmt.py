"""ASDKit raw_spec pilot: good + heavy load normal, broken anomalous."""

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from run_raw_spec_idmt import (HERE, PAIRS, PF_RESULTS, UPSTREAM, features, scores)


GOOD = HERE / "pf_train_normals"
HEAVY = HERE / "pf_train_heavyload"
OUTPUT = HERE / "results/raw_spec_idmt_broken_only"


def load_data():
    configs = [json.loads((path / "export_config.json").read_text()) for path in (GOOD, HEAVY)]
    shared = ("checkpoint", "checkpoint_size", "checkpoint_mtime_ns", "model_path",
              "manifest_sha256", "steps_per_stage", "stages", "dtype")
    if any(configs[0][key] != configs[1][key] for key in shared):
        raise ValueError("Good and heavy-load reference exports used different PF settings")
    refs = []
    for path, state, count, sources in ((GOOD, "good", 219, 73),
                                        (HEAVY, "heavyload", 234, 88)):
        ref = pd.read_csv(path / "manifest.csv")
        if (len(ref) != count or ref.pair_id.nunique() != count
                or ref.clean_source_path.nunique() != sources
                or set(ref.state) != {state} or set(ref.split) != {"train"}):
            raise ValueError(f"Unexpected {state} reference manifest")
        ref = ref.rename(columns={"noisy_wav": "noisy_output_path",
                                  "clean_wav": "clean_output_path",
                                  "snr_db": "snr_db_requested"})
        ref["role"] = "reference"
        refs.append(ref)
    pairs = pd.read_csv(PAIRS)
    test = pairs[pairs.split == "test"].copy()
    pf = pd.read_csv(PF_RESULTS)
    if len(test) != 159 or len(pf) != 159:
        raise ValueError("Expected 159 existing PF test outputs")
    test = test.merge(pf[["pair_id", "state", "noisy_path", "output_wav"]],
                      on="pair_id", validate="one_to_one", suffixes=("", "_pf"))
    if not (test.state == test.state_pf).all() or not (test.noisy_output_path == test.noisy_path).all():
        raise ValueError("Test PF outputs do not match the pair manifest")
    test["role"] = "evaluation"
    columns = ["pair_id", "clean_source_path", "state", "snr_db_requested",
               "noise_class", "role", "noisy_output_path", "clean_output_path", "output_wav"]
    data = pd.concat([refs[0][columns], refs[1][columns], test[columns]], ignore_index=True)
    if (len(data) != 612 or data.pair_id.nunique() != 612
            or data.groupby("clean_source_path").role.nunique().max() != 1):
        raise ValueError("Reference/test identity overlap or incomplete pairs")
    for path in data.output_wav:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return data, configs


def summarize(frame):
    rows = []
    frame = frame[frame.role == "evaluation"]
    for modality, group in frame.groupby("modality"):
        for normal_condition in ("good", "heavyload", "both"):
            normals = (group[group.state != "broken"] if normal_condition == "both"
                       else group[group.state == normal_condition])
            broken = group[group.state == "broken"]
            evaluated = pd.concat([normals, broken], ignore_index=True)
            labels = (evaluated.state == "broken").astype(int)
            rows.append(dict(modality=modality, normal_condition=normal_condition,
                             n_normal=len(normals), n_broken=len(broken),
                             auroc=float(roc_auc_score(labels, evaluated.anomaly_score))))
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(2)
    data, configs = load_data()
    print(pd.crosstab(data.role, data.state).to_string(), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT / "split_manifest.csv", index=False)
    reference_mask = (data.role == "reference").to_numpy()
    scored = []
    for modality in ("clean", "noisy", "pf"):
        vectors = features(data, modality)
        part = data[["pair_id", "clean_source_path", "state", "snr_db_requested",
                     "noise_class", "role"]].copy()
        part["modality"] = modality
        part["anomaly_score"] = scores(vectors, reference_mask)
        scored.append(part)
    scored = pd.concat(scored, ignore_index=True)
    scored.to_csv(OUTPUT / "per_pair_scores.csv", index=False)
    summary = summarize(scored)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    by_source = (scored[scored.role == "evaluation"]
                 .groupby(["modality", "clean_source_path", "state"], as_index=False)
                 .anomaly_score.mean())
    by_source["role"] = "evaluation"
    summarize(by_source).to_csv(OUTPUT / "summary_by_source.csv", index=False)
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    (OUTPUT / "config.json").write_text(json.dumps({
        "upstream_commit": commit,
        "recipe": "ASDKit raw_spec time_mean frontend and cosine 1-nearest-neighbor score",
        "normal_states": ["good", "heavyload"], "anomaly_state": "broken",
        "reference": "219 good + 234 heavyload PF-denoised training mixtures, 161 source clips",
        "evaluation": "All 159 existing test mixtures: 102 normal, 57 broken",
        "reference_manifests": [str((path / "manifest.csv").resolve()) for path in (GOOD, HEAVY)],
        "pf_checkpoint": configs[0]["checkpoint"],
        "pf_steps_per_stage": configs[0]["steps_per_stage"],
        "pair_manifest_sha256": hashlib.sha256(PAIRS.read_bytes()).hexdigest(),
        "pf_test_results_sha256": hashlib.sha256(PF_RESULTS.read_bytes()).hexdigest(),
        "limitation": "Operating-state-normal IDMT experiment, not official DCASE evaluation; machine/session independence is unestablished.",
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
