"""Frozen FISHER-tiny embeddings + declared 1-NN IDMT anomaly-score adapter."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from transformers import AutoModel


HERE = Path(__file__).resolve().parent
ASDKIT = HERE.parent / "annomaly_detection_dcase_asd_toolkit"
sys.path.insert(0, str(ASDKIT))
from run_broken_only_idmt import load_data  # noqa: E402
from run_thresholded_idmt import load_validation  # noqa: E402
from run_raw_spec_idmt import read_waveform  # noqa: E402

CHECKPOINT = HERE / "checkpoint_tiny"
OUTPUT = HERE / "results/idmt_broken_only"
QUANTILE = 0.95


def embed(wave, model, device, transform):
    """Use the FISHER authors' published waveform-to-STFT preprocessing."""
    wave = wave - wave.mean()
    spectrum = torch.log(torch.abs(transform(wave.unsqueeze(0))) + 1e-10)
    spectrum = spectrum.transpose(-2, -1)
    spectrum = (spectrum + 3.017344307886898) / (2.1531635155379805 * 2)
    spectrum = spectrum[:, :1024]
    if spectrum.shape[-1] < model.cfg.band_width:
        spectrum = F.pad(spectrum, (0, model.cfg.band_width - spectrum.shape[-1]))
    with torch.inference_mode():
        tensor = spectrum.unsqueeze(1).to(device)
        if device.type == "cuda":
            with torch.autocast("cuda"):
                vector = model.extract_features(tensor)
        else:
            vector = model.extract_features(tensor)
    output = vector.float().cpu().numpy()[0]
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite FISHER representation")
    return output


def modality_vectors(data, modality, model, device, transform):
    column = {"clean": "clean_output_path", "noisy": "noisy_output_path",
              "pf": "output_wav"}[modality]
    cache = HERE / "embedding_cache" / modality
    cache.mkdir(parents=True, exist_ok=True)
    vectors = []
    for index, row in enumerate(data.itertuples(), 1):
        target = cache / f"pair_{int(row.pair_id):06d}.npy"
        if target.is_file():
            vector = np.load(target)
        else:
            vector = embed(read_waveform(getattr(row, column)), model, device, transform)
            np.save(target, vector)
        vectors.append(vector)
        if index % 40 == 0 or index == len(data):
            print(f"{modality}: {index}/{len(data)} embeddings", flush=True)
    matrix = np.stack(vectors)
    if matrix.shape != (len(data), matrix.shape[1]) or not np.isfinite(matrix).all():
        raise ValueError("Invalid cached FISHER embeddings")
    return matrix


def main():
    if not (CHECKPOINT / "model.safetensors").is_file():
        raise FileNotFoundError("Download the released FISHER-tiny checkpoint first")
    os.environ.setdefault("HF_HOME", str(HERE / "hf_cache"))
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(str(CHECKPOINT), trust_remote_code=True,
                                     local_files_only=True).to(device).eval()
    original, _ = load_data()
    data = load_validation(original)
    reference_mask = (data.role == "reference").to_numpy()
    calibration_mask = (data.role == "calibration").to_numpy()
    test_mask = (data.role == "evaluation").to_numpy()
    transform = torchaudio.transforms.Spectrogram(
        n_fft=25 * 44100 // 1000, hop_length=10 * 44100 // 1000,
        power=1, center=False)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries, predictions = [], []
    for modality in ("clean", "noisy", "pf"):
        vectors = modality_vectors(data, modality, model, device, transform)
        normalized = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(normalized[reference_mask])
        scores = nn.kneighbors(normalized)[0][:, 0] / 2.0
        threshold = float(np.quantile(scores[calibration_mask], QUANTILE, method="higher"))
        test = data.loc[test_mask, ["pair_id", "clean_source_path", "state"]].copy()
        test["modality"] = modality
        test["anomaly_score"] = scores[test_mask]
        test["threshold"] = threshold
        test["actual_broken"] = test.state == "broken"
        test["predicted_broken"] = test.anomaly_score > threshold
        truth = test.actual_broken.to_numpy()
        pred = test.predicted_broken.to_numpy()
        tp, tn = int((truth & pred).sum()), int((~truth & ~pred).sum())
        fp, fn = int((~truth & pred).sum()), int((truth & ~pred).sum())
        summaries.append(dict(modality=modality, n_test=len(test), n_normal=102,
                              n_broken=57, auroc=float(roc_auc_score(truth, test.anomaly_score)),
                              threshold=threshold, accuracy=(tp + tn) / len(test),
                              broken_recall=tp / 57, normal_specificity=tn / 102,
                              false_alarms=fp, missed_broken=fn))
        predictions.append(test)
    pd.DataFrame(summaries).to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT / "per_pair_predictions.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "representation": "Frozen public FISHER-tiny HuggingFace checkpoint jiangab/FISHER-tiny-0723",
        "checkpoint_sha256": hashlib.sha256((CHECKPOINT / "model.safetensors").read_bytes()).hexdigest(),
        "scoring_adapter": "Our cosine 1-NN score on FISHER embeddings; this detector is not supplied by the FISHER paper",
        "reference": "453 normal train mixtures (good + heavy load)",
        "calibration": "101 normal validation mixtures; 95th-percentile threshold",
        "test": "159 test mixtures (102 normal, 57 broken)",
        "sample_rate": 44100,
        "limitation": "IDMT adaptation; machine/session independence and generalization are unestablished.",
    }, indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
