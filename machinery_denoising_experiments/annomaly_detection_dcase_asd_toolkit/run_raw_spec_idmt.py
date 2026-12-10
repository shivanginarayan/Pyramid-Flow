"""IDMT pilot using ASDKit's training-free raw_spec frontend and 1-NN score.

The upstream STFT implementation is loaded from the pinned local clone. Its
DCASE file-layout runner cannot consume our IDMT manifest, so this adapter
handles the source-disjoint split and metrics without modifying upstream code.
"""

import argparse
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


HERE = Path(__file__).resolve().parent
MACHINERY = HERE.parent
PROJECT = MACHINERY.parent
UPSTREAM = HERE / "dcase-asd-toolkit"
PAIRS = PROJECT / "finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv"
PF_RESULTS = MACHINERY / "imcra-issa/pf_waveform_snr/results.csv"
OUTPUT = HERE / "results/raw_spec_idmt_seed42"
TRAIN_OUTPUT = HERE / "results/raw_spec_idmt_train_reference_seed42"
SEED = 42
SOURCE_RATE = 44100
FEATURE_RATE = 16000
SAMPLES = 3 * SOURCE_RATE


def upstream_stft_class():
    path = UPSTREAM / "asdkit/models/audio_feature/stft.py"
    if not path.is_file():
        raise FileNotFoundError(f"Clone ASDKit first: {path}")
    spec = importlib.util.spec_from_file_location("asdkit_raw_spec_stft", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.STFT


def load_manifest(reference_manifest=None):
    pairs = pd.read_csv(PAIRS)
    pairs = pairs[pairs.split == "test"].copy()
    pf = pd.read_csv(PF_RESULTS)
    if len(pairs) != 159 or len(pf) != 159 or pairs.pair_id.nunique() != 159:
        raise ValueError("Expected exactly 159 test mixtures and PF outputs")
    merged = pairs.merge(pf[["pair_id", "state", "noisy_path", "output_wav"]],
                         on="pair_id", validate="one_to_one", suffixes=("", "_pf"))
    if not (merged.state == merged.state_pf).all():
        raise ValueError("PF and mixture labels differ")
    if not (merged.noisy_output_path == merged.noisy_path).all():
        raise ValueError("PF and mixture noisy paths differ")
    if set(merged.state) != {"good", "broken", "heavyload"}:
        raise ValueError("Unexpected IDMT states")
    if merged.groupby("clean_source_path").state.nunique().max() != 1:
        raise ValueError("A source clip has multiple states")
    if reference_manifest is not None:
        reference = pd.read_csv(reference_manifest)
        if (len(reference) != 219 or reference.pair_id.nunique() != 219
                or set(reference.state) != {"good"}
                or set(reference.split) != {"train"}):
            raise ValueError("Expected 219 exported train/good normal references")
        reference = reference.rename(columns={"noisy_wav": "noisy_output_path",
                                              "clean_wav": "clean_output_path",
                                              "snr_db": "snr_db_requested"})
        reference["role"] = "reference"
        merged["role"] = "evaluation"
        columns = ["pair_id", "clean_source_path", "state", "snr_db_requested",
                   "noise_class", "role", "noisy_output_path", "clean_output_path", "output_wav"]
        combined = pd.concat([reference[columns], merged[columns]], ignore_index=True)
        if (combined.pair_id.nunique() != len(combined)
                or set(reference.clean_source_path) & set(merged.clean_source_path)
                or reference.clean_source_path.nunique() != 73):
            raise ValueError("Normal reference identities overlap test or are incomplete")
        for path in reference.output_wav:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        return combined
    normals = sorted(merged.loc[merged.state == "good", "clean_source_path"].unique())
    if len(normals) != 16 or merged[merged.state == "good"].groupby("clean_source_path").size().ne(3).any():
        raise ValueError("Expected 16 normal sources with three noise variants each")
    ranked = sorted(normals, key=lambda path: hashlib.sha256(f"{SEED}:{path}".encode()).hexdigest())
    reference_sources = set(ranked[:8])
    merged["role"] = np.where(merged.clean_source_path.isin(reference_sources),
                              "reference", "evaluation")
    if not (merged[merged.role == "reference"].state == "good").all():
        raise ValueError("An anomaly entered the normal reference set")
    if merged.role.value_counts().to_dict() != {"evaluation": 135, "reference": 24}:
        raise ValueError("Unexpected source-group split")
    return merged


def read_waveform(path):
    wave, rate = sf.read(path, dtype="float32")
    if rate != SOURCE_RATE or wave.ndim != 1 or len(wave) != SAMPLES:
        raise ValueError(f"Unexpected waveform rate or shape: {path}")
    if not np.isfinite(wave).all():
        raise ValueError(f"Non-finite waveform: {path}")
    return torch.from_numpy(wave)


def features(manifest, modality):
    # The exact ASDKit raw_spec STFT class is used with the upstream recipe
    # configuration; only IDMT-specific resampling and IO live here.
    stft = upstream_stft_class()(
        sr=FEATURE_RATE, n_fft=1024, hop_length=512, n_mels=128,
        power=1.0, f_min=0.0, f_max=8000.0, temporal_norm=False,
    )
    path_col = {"noisy": "noisy_output_path", "pf": "output_wav",
                "clean": "clean_output_path"}[modality]
    vectors = []
    with torch.inference_mode():
        for index, row in enumerate(manifest.itertuples(), 1):
            wave = read_waveform(getattr(row, path_col))
            wave = torchaudio.functional.resample(wave, SOURCE_RATE, FEATURE_RATE)
            spectrum = stft(wave.unsqueeze(0))
            vector = spectrum.mean(dim=2)[0].cpu().numpy()  # ASDKit time_mean.
            if vector.shape != (128,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid raw_spec feature: pair {row.pair_id}")
            vectors.append(vector)
            if index % 40 == 0 or index == len(manifest):
                print(f"{modality}: extracted {index}/{len(manifest)}", flush=True)
    return np.stack(vectors)


def scores(vectors, reference_mask):
    # ASDKit Knn(metric='cosine', n_neighbors_so=1): L2 normalization,
    # Euclidean nearest-neighbor distance, then divide by two.
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(unit[reference_mask])
    return nn.kneighbors(unit)[0][:, 0] / 2


def summarize(frame, expected_normals=24):
    rows = []
    for modality, group in frame[frame.role == "evaluation"].groupby("modality"):
        normal = group[group.state == "good"]
        if len(normal) != expected_normals:
            raise ValueError(f"Expected {expected_normals} held-out normal items")
        for condition in ("broken", "heavyload", "both"):
            anomaly = group[group.state != "good"] if condition == "both" else group[group.state == condition]
            evaluated = pd.concat([normal, anomaly])
            labels = (evaluated.state != "good").astype(int)
            rows.append(dict(modality=modality, anomaly_condition=condition,
                             n_normal=len(normal), n_anomaly=len(anomaly),
                             auroc=float(roc_auc_score(labels, evaluated.anomaly_score))))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Validate inputs and split only")
    parser.add_argument("--reference-manifest", type=Path,
                        help="Use PF-denoised train/good references and evaluate all test pairs")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to a separate output for each reference protocol")
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = load_manifest(args.reference_manifest)
    output = args.output_dir or (TRAIN_OUTPUT if args.reference_manifest else OUTPUT)
    if args.check:
        print(pd.crosstab(manifest.role, manifest.state).to_string())
        print("All source clips stay within one role; no frontend weights are trained.")
        return
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output / "split_manifest.csv", index=False)
    reference_mask = (manifest.role == "reference").to_numpy()
    results = []
    for modality in ("clean", "noisy", "pf"):
        vectors = features(manifest, modality)
        anomaly_scores = scores(vectors, reference_mask)
        result = manifest[["pair_id", "clean_source_path", "state", "snr_db_requested",
                           "noise_class", "role"]].copy()
        result["modality"] = modality
        result["anomaly_score"] = anomaly_scores
        results.append(result)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(output / "per_pair_scores.csv", index=False)
    normal_count = 48 if args.reference_manifest else 24
    summary = summarize(results, expected_normals=normal_count)
    summary.to_csv(output / "summary.csv", index=False)
    source_scores = (results[results.role == "evaluation"]
                     .groupby(["modality", "clean_source_path", "state"], as_index=False)
                     .anomaly_score.mean())
    source_scores["role"] = "evaluation"
    summarize(source_scores, expected_normals=16 if args.reference_manifest else 8).to_csv(
        output / "summary_by_source.csv", index=False)
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    (output / "config.json").write_text(json.dumps({
        "upstream_commit": commit,
        "upstream_recipe": "raw_spec, time_mean, Knn cosine, n_neighbors_so=1",
        "frontend": "Upstream ASDKit STFT class; 16 kHz, 1024 FFT, 512 hop, 128 Mel, magnitude power=1, fmax=8000, temporal mean",
        "backend": "ASDKit Knn cosine formula: unit-normalize embeddings, 1-nearest Euclidean distance divided by two",
        "reference": ("73 good training sources, 219 PF-denoised mixtures" if args.reference_manifest
                      else "8 good test sources x 3 variants, hash-ranked seed 42"),
        "evaluation": ("all 159 PF test mixtures" if args.reference_manifest
                       else "8 disjoint good test sources x 3 variants plus 111 broken/heavyload mixtures"),
        "reference_manifest": str(args.reference_manifest.resolve()) if args.reference_manifest else None,
        "pf_waveform": "Cached inverse Mel plus noisy-phase WAV from imcra-issa/pf_waveform_snr",
        "input_rate": SOURCE_RATE, "feature_rate": FEATURE_RATE,
        "pair_manifest_sha256": hashlib.sha256(PAIRS.read_bytes()).hexdigest(),
        "pf_results_sha256": hashlib.sha256(PF_RESULTS.read_bytes()).hexdigest(),
        "limitation": "Exploratory IDMT adaptation, not an official DCASE score or evaluation on independently recorded machines. Heavyload is an operating-state shift, not a confirmed fault.",
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
