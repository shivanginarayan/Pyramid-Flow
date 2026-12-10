"""Create the shared-metric IDMT denoising table, including PF."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import PAIR_MANIFEST, PF_TEST_RESULTS, SAMPLE_RATE
from common import load_audio


def _segmental_snr(clean: np.ndarray, estimate: np.ndarray) -> float:
    """Mean of 1024-sample, non-overlapping frame SNRs; no clipping."""
    frame_length = 1024
    n_frames = min(len(clean), len(estimate)) // frame_length
    if not n_frames:
        raise ValueError("Audio too short for segmental SNR")
    clean_frames = clean[:n_frames * frame_length].reshape(n_frames, frame_length).astype(np.float64)
    estimated_frames = estimate[:n_frames * frame_length].reshape(n_frames, frame_length).astype(np.float64)
    signal_energy = np.sum(clean_frames ** 2, axis=1)
    error_energy = np.sum((clean_frames - estimated_frames) ** 2, axis=1)
    return float(np.mean(10 * np.log10((signal_energy + 1e-12) / (error_energy + 1e-12))))


def _segmental_results(data: pd.DataFrame) -> tuple:
    noisy_scores = []
    output_scores = []
    for row in data.itertuples():
        clean = load_audio(row.clean_path)
        noisy = load_audio(row.noisy_path)
        output, sample_rate = sf.read(row.output_wav, dtype="float32")
        if sample_rate != SAMPLE_RATE or output.shape != clean.shape:
            raise ValueError(f"Output waveform shape or sample rate mismatch: {row.output_wav}")
        noisy_scores.append(_segmental_snr(clean, noisy))
        output_scores.append(_segmental_snr(clean, output))
    return float(np.mean(noisy_scores)), float(np.mean(output_scores))


def _waveform_row(label: str, path: Path) -> dict:
    data = pd.read_csv(path).sort_values("sample_id")
    if len(data) != 159 or data.sample_id.tolist() != list(range(159)):
        raise ValueError(f"{label}: expected sample IDs 0–158 exactly once")
    numeric = data[["noisy_mel_mse", "denoised_mel_mse", "noisy_snr_db", "denoised_snr_db"]]
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"{label}: non-finite scores")
    noisy_mse = float(data.noisy_mel_mse.mean())
    denoised_mse = float(data.denoised_mel_mse.mean())
    noisy_segmental, output_segmental = _segmental_results(data)
    return {
        "method": label,
        "n": len(data),
        "noisy_logmel_mse": noisy_mse,
        "output_logmel_mse": denoised_mse,
        "mse_reduction_pct": 100 * (1 - denoised_mse / noisy_mse),
        "improved_n": int((data.denoised_mel_mse < data.noisy_mel_mse).sum()),
        "noisy_waveform_snr_db": float(data.noisy_snr_db.mean()),
        "output_waveform_snr_db": float(data.denoised_snr_db.mean()),
        "waveform_snr_gain_db": float(data.snr_improvement_db.mean()),
        "noisy_segmental_snr_db": noisy_segmental,
        "output_segmental_snr_db": output_segmental,
        "segmental_snr_gain_db": output_segmental - noisy_segmental,
    }


def main():
    files = [
        ("SSA (pyroomacoustics library)", ROOT / "01_spectral_subtraction/results.csv"),
        ("OSA (documented reproduction)", ROOT / "imcra-issa/osa/results.csv"),
        ("MCRA-OSA (documented reproduction)", ROOT / "imcra-issa/mcra_osa/results.csv"),
        ("IMCRA-ISSA (documented reproduction)", ROOT / "imcra-issa/results.csv"),
    ]
    reconstructed_pf = ROOT / "imcra-issa/pf_waveform_snr/results.csv"
    if reconstructed_pf.exists():
        files.append(("PF + inverse Mel + noisy phase", reconstructed_pf))
    manifest = pd.read_csv(PAIR_MANIFEST)
    test = manifest[manifest.split.astype(str).str.lower() == "test"].reset_index(drop=True)
    if len(test) != 159 or test.pair_id.nunique() != 159:
        raise ValueError("Expected 159 unique test pairs in the manifest")
    for label, path in files:
        scores = pd.read_csv(path).sort_values("sample_id")
        for result_col, manifest_col in (
            ("clean_path", "clean_output_path"), ("noisy_path", "noisy_output_path")
        ):
            if scores[result_col].tolist() != test[manifest_col].tolist():
                raise ValueError(f"{label}: {result_col} does not match the test manifest")
    rows = [_waveform_row(label, path) for label, path in files]
    reference = rows[0]
    for row in rows[1:]:
        if abs(row["noisy_logmel_mse"] - reference["noisy_logmel_mse"]) > 1e-5:
            raise ValueError(f"Noisy MSE disagrees for {row['method']}")
        if abs(row["noisy_waveform_snr_db"] - reference["noisy_waveform_snr_db"]) > 1e-5:
            raise ValueError(f"Noisy waveform SNR disagrees for {row['method']}")
        if abs(row["noisy_segmental_snr_db"] - reference["noisy_segmental_snr_db"]) > 1e-5:
            raise ValueError(f"Noisy segmental SNR disagrees for {row['method']}")

    pf = pd.read_csv(PF_TEST_RESULTS)
    if len(pf) != 159 or pf.pair_id.nunique() != 159:
        raise ValueError("Expected 159 unique PF test pairs")
    if set(pf.pair_id) != set(test.pair_id):
        raise ValueError("PF pair IDs do not match the test manifest")
    pf = pf.set_index("pair_id").loc[test.pair_id].reset_index()
    reference_scores = pd.read_csv(files[0][1]).sort_values("sample_id")
    if not np.allclose(pf.baseline_mse, reference_scores.noisy_mel_mse, rtol=1e-5, atol=1e-6):
        raise ValueError("PF per-pair noisy MSE disagrees with the reference")
    if not np.isfinite(pf[["baseline_mse", "predicted_mse"]].to_numpy()).all():
        raise ValueError("PF scores contain non-finite values")
    pf_noisy = float(pf.baseline_mse.mean())
    if abs(pf_noisy - reference["noisy_logmel_mse"]) > 1e-5:
        raise ValueError("PF noisy MSE disagrees with waveform method scoring")
    pf_output = float(pf.predicted_mse.mean())
    rows.insert(0, {
        "method": "Noisy input",
        "n": 159,
        "noisy_logmel_mse": pf_noisy,
        "output_logmel_mse": pf_noisy,
        "mse_reduction_pct": 0.0,
        "improved_n": 0,
        "noisy_waveform_snr_db": reference["noisy_waveform_snr_db"],
        "output_waveform_snr_db": reference["noisy_waveform_snr_db"],
        "waveform_snr_gain_db": 0.0,
        "noisy_segmental_snr_db": reference["noisy_segmental_snr_db"],
        "output_segmental_snr_db": reference["noisy_segmental_snr_db"],
        "segmental_snr_gain_db": 0.0,
    })
    rows.append({
        "method": "Pyramidal Flow",
        "n": 159,
        "noisy_logmel_mse": pf_noisy,
        "output_logmel_mse": pf_output,
        "mse_reduction_pct": 100 * (1 - pf_output / pf_noisy),
        "improved_n": int((pf.predicted_mse < pf.baseline_mse).sum()),
        "noisy_waveform_snr_db": reference["noisy_waveform_snr_db"],
        "output_waveform_snr_db": np.nan,
        "waveform_snr_gain_db": np.nan,
        "noisy_segmental_snr_db": reference["noisy_segmental_snr_db"],
        "output_segmental_snr_db": np.nan,
        "segmental_snr_gain_db": np.nan,
    })
    output = Path(__file__).with_name("idmt_comparison.csv")
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
