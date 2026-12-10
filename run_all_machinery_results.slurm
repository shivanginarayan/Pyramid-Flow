#!/bin/bash

#SBATCH --job-name=machinery_all_results
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=07:55:00
#SBATCH --output=results_machinery_audio/master_%j.out
#SBATCH --error=results_machinery_audio/master_%j.err

set -e

echo "============================================================"
echo "MACHINERY AUDIO DENOISING - COMPLETE RESULTS RUN"
echo "============================================================"
echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

REPO=~/Pyramid-Flow
EXP=$REPO/machinery_denoising_experiments
RESULTS=$REPO/results_machinery_audio

cd "$REPO"

mkdir -p \
    "$RESULTS/00_dataset" \
    "$RESULTS/01_spectral_subtraction" \
    "$RESULTS/02_iterative_wiener" \
    "$RESULTS/03_autoencoder/checkpoint" \
    "$RESULTS/04_pyramidal_flow/predictions" \
    "$RESULTS/05_audit" \
    "$RESULTS/06_comparison"


echo
echo "============================================================"
echo "0. SAVE DATASET RECORD"
echo "============================================================"

cp \
"$REPO/finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv" \
"$RESULTS/00_dataset/pair_manifest.csv"

cp \
"$REPO/finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv" \
"$RESULTS/00_dataset/mel_manifest.csv"

cp \
"$REPO/finetune_data/idmt_datasec_pairs/mel_normalization_stats.json" \
"$RESULTS/00_dataset/normalization_stats.json"

cd "$EXP"

python 00_check_dataset.py \
2>&1 | tee \
"$RESULTS/00_dataset/dataset_check.txt"


echo
echo "============================================================"
echo "1. FAIRNESS / MEL FRONTEND AUDIT"
echo "============================================================"

PYTHONPATH=. python audit_baseline_mse.py \
2>&1 | tee \
"$RESULTS/05_audit/audit_output.txt"

cp \
"$EXP/baseline_mse_audit.csv" \
"$RESULTS/05_audit/baseline_mse_audit.csv"


echo
echo "============================================================"
echo "2. SPECTRAL SUBTRACTION"
echo "============================================================"

python 01_spectral_subtraction.py \
2>&1 | tee \
"$RESULTS/01_spectral_subtraction/terminal_output.txt"

cp \
"$EXP/01_spectral_subtraction/summary.txt" \
"$RESULTS/01_spectral_subtraction/summary.txt"

cp \
"$EXP/01_spectral_subtraction/results.csv" \
"$RESULTS/01_spectral_subtraction/results.csv"


echo
echo "============================================================"
echo "3. ITERATIVE WIENER"
echo "============================================================"

python 02_iterative_wiener.py \
2>&1 | tee \
"$RESULTS/02_iterative_wiener/terminal_output.txt"

cp \
"$EXP/02_iterative_wiener/summary.txt" \
"$RESULTS/02_iterative_wiener/summary.txt"

cp \
"$EXP/02_iterative_wiener/results.csv" \
"$RESULTS/02_iterative_wiener/results.csv"


echo
echo "============================================================"
echo "4. DENOISING AUTOENCODER"
echo "============================================================"

# Marker lets us identify files created by this AE run.
AE_MARKER="$RESULTS/03_autoencoder/.run_started"
touch "$AE_MARKER"

python 04_denoising_autoencoder.py \
2>&1 | tee \
"$RESULTS/03_autoencoder/terminal_output.txt"


# ------------------------------------------------------------
# Extract a screenshot-friendly AE TEST summary
# ------------------------------------------------------------

python - <<'PY'
from pathlib import Path
import re

p = Path(
    "~/Pyramid-Flow/results_machinery_audio/"
    "03_autoencoder/terminal_output.txt"
).expanduser()

text = p.read_text()

patterns = {
    "N": r"N:\s*([0-9]+)",
    "Noisy MSE": r"Noisy MSE:\s*([0-9.]+)",
    "AE MSE": r"AE MSE:\s*([0-9.]+)",
    "Relative reduction": r"Relative reduction:\s*([\-0-9.]+%)",
    "Improved": r"Improved:\s*([0-9]+/[0-9]+)",
}

lines = [
    "Method: Denoising Autoencoder",
]

for name, pattern in patterns.items():
    matches = re.findall(pattern, text)
    if matches:
        lines.append(
            f"{name}: {matches[-1]}"
        )

out = p.parent / "summary.txt"
out.write_text("\n".join(lines) + "\n")

print()
print(out.read_text())
PY


# ------------------------------------------------------------
# Preserve any AE checkpoints/files produced during this run.
# This is deliberately tolerant of the script's output naming.
# ------------------------------------------------------------

find "$EXP" \
    -type f \
    -newer "$AE_MARKER" \
    \( -name "*.pt" -o -name "*.pth" \) \
    -exec cp {} "$RESULTS/03_autoencoder/checkpoint/" \; \
    2>/dev/null || true


# Save any newly generated AE CSV files too.
find "$EXP" \
    -type f \
    -newer "$AE_MARKER" \
    -name "*.csv" \
    -exec cp {} "$RESULTS/03_autoencoder/" \; \
    2>/dev/null || true


echo
echo "============================================================"
echo "5. PYRAMIDAL FLOW - FULL 159 TEST SAMPLES"
echo "============================================================"

cd "$REPO"

IDMT_MAX_SAMPLES=0 \
IDMT_DENOISE_STEPS=8 \
PYTHONUNBUFFERED=1 \
PYTHONPATH=. \
python training/eval_idmt_directmel_test.py \
2>&1 | tee \
"$RESULTS/04_pyramidal_flow/terminal_output.txt"


cp \
"$REPO/eval_idmt_directmel/test_results.csv" \
"$RESULTS/04_pyramidal_flow/test_results.csv"


# Copy the PF prediction tensors that the evaluator saves.
cp \
"$REPO"/eval_idmt_directmel/*_prediction.pt \
"$RESULTS/04_pyramidal_flow/predictions/" \
2>/dev/null || true


echo
echo "============================================================"
echo "6. SAVE PF CHECKPOINT INFORMATION"
echo "============================================================"

python - <<'PY' \
| tee "$RESULTS/04_pyramidal_flow/checkpoint_info.txt"

import torch
from pathlib import Path

p = Path(
    "~/Pyramid-Flow/"
    "audio_checkpoints_idmt_directmel_full/"
    "best.pt"
).expanduser()

ckpt = torch.load(
    p,
    map_location="cpu",
)

print("Checkpoint:", p.resolve())

print(
    "Epoch index:",
    ckpt.get("epoch"),
)

print(
    "Completed training epochs: 10"
)

print(
    "Global step:",
    ckpt.get("global_step"),
)

print(
    "Train loss:",
    ckpt.get("train_loss"),
)

print(
    "Validation loss:",
    ckpt.get("val_loss"),
)

print(
    "Best validation loss:",
    ckpt.get("best_val_loss"),
)

print(
    "Representation:",
    ckpt.get("representation"),
)

print(
    "PF shape:",
    ckpt.get("pf_shape"),
)

print(
    "Padded time:",
    ckpt.get("padded_time"),
)
PY


echo
echo "============================================================"
echo "7. GENERATE FINAL COMPARISON TABLE"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import re
import pandas as pd


ROOT = Path(
    "~/Pyramid-Flow/results_machinery_audio"
).expanduser()


# ============================================================
# HELPER
# ============================================================

def waveform_result(
    name,
    path,
):

    df = pd.read_csv(path)

    noisy = (
        df["noisy_mel_mse"]
        .mean()
    )

    den = (
        df["denoised_mel_mse"]
        .mean()
    )

    improved = int(
        (
            df["denoised_mel_mse"]
            < df["noisy_mel_mse"]
        ).sum()
    )

    return {
        "Method": name,
        "N": len(df),
        "Noisy MSE": noisy,
        "Denoised MSE": den,
        "Error reduction %":
            (1 - den / noisy) * 100,
        "Samples improved": improved,
        "Percent improved":
            improved / len(df) * 100,
    }


rows = []


# ============================================================
# SPECTRAL SUBTRACTION
# ============================================================

rows.append(
    waveform_result(
        "Spectral subtraction",
        ROOT
        / "01_spectral_subtraction/results.csv",
    )
)


# ============================================================
# WIENER
# ============================================================

rows.append(
    waveform_result(
        "Iterative Wiener",
        ROOT
        / "02_iterative_wiener/results.csv",
    )
)


# ============================================================
# AUTOENCODER
# Parse final TEST block from the permanently saved log.
# ============================================================

ae_text = (
    ROOT
    / "03_autoencoder/terminal_output.txt"
).read_text()

def last_float(pattern):
    matches = re.findall(
        pattern,
        ae_text,
    )
    if not matches:
        raise RuntimeError(
            f"Could not find AE value: {pattern}"
        )
    return float(matches[-1])


ae_n = int(
    re.findall(
        r"N:\s*([0-9]+)",
        ae_text,
    )[-1]
)

ae_noisy = last_float(
    r"Noisy MSE:\s*([0-9.]+)"
)

ae_mse = last_float(
    r"AE MSE:\s*([0-9.]+)"
)

ae_improved_match = re.findall(
    r"Improved:\s*([0-9]+)/([0-9]+)",
    ae_text,
)[-1]

ae_improved = int(
    ae_improved_match[0]
)

rows.append(
    {
        "Method":
            "Denoising Autoencoder",
        "N": ae_n,
        "Noisy MSE": ae_noisy,
        "Denoised MSE": ae_mse,
        "Error reduction %":
            (1 - ae_mse / ae_noisy)
            * 100,
        "Samples improved":
            ae_improved,
        "Percent improved":
            ae_improved / ae_n * 100,
    }
)


# ============================================================
# PYRAMIDAL FLOW
# ============================================================

pf = pd.read_csv(
    ROOT
    / "04_pyramidal_flow/test_results.csv"
)

pf_noisy = (
    pf["baseline_mse"]
    .mean()
)

pf_mse = (
    pf["predicted_mse"]
    .mean()
)

pf_improved = int(
    pf["improved"].sum()
)

rows.append(
    {
        "Method":
            "Pyramidal Flow",
        "N":
            len(pf),
        "Noisy MSE":
            pf_noisy,
        "Denoised MSE":
            pf_mse,
        "Error reduction %":
            (
                1
                - pf_mse / pf_noisy
            )
            * 100,
        "Samples improved":
            pf_improved,
        "Percent improved":
            pf_improved
            / len(pf)
            * 100,
    }
)


# ============================================================
# SAVE
# ============================================================

comparison = pd.DataFrame(
    rows
)

csv_path = (
    ROOT
    / "06_comparison/final_comparison.csv"
)

txt_path = (
    ROOT
    / "06_comparison/final_comparison.txt"
)

comparison.to_csv(
    csv_path,
    index=False,
)


display = comparison.copy()

for col in [
    "Noisy MSE",
    "Denoised MSE",
    "Error reduction %",
    "Percent improved",
]:
    display[col] = (
        display[col]
        .map(lambda x: f"{x:.3f}")
    )


table = display.to_string(
    index=False
)


with txt_path.open("w") as f:

    f.write(
        "MACHINERY AUDIO DENOISING\n"
    )

    f.write(
        "FINAL TEST COMPARISON\n"
    )

    f.write(
        "Same 159 test samples, "
        "same TorchAudio mel frontend, "
        "same normalization.\n\n"
    )

    f.write(table)

    f.write("\n")


print()
print(
    "======================================="
)

print(
    "FINAL MACHINERY DENOISING COMPARISON"
)

print(
    "======================================="
)

print()

print(table)

print()

print(
    "Saved:",
    csv_path,
)

print(
    "Saved:",
    txt_path,
)
PY


echo
echo "============================================================"
echo "8. CREATE MASTER RESULT SUMMARY"
echo "============================================================"

{
    echo "MACHINERY AUDIO DENOISING RESULTS"
    echo "================================="
    echo
    echo "Run completed: $(date)"
    echo
    echo "Dataset:"
    echo "  Train:      711 pairs"
    echo "  Validation: 158 pairs"
    echo "  Test:       159 pairs"
    echo
    echo "Noise levels:"
    echo "  -6 dB"
    echo "   0 dB"
    echo "  +6 dB"
    echo
    echo "Noise classes:"
    echo "  air compressor"
    echo "  drill"
    echo "  grinder"
    echo "  jackhammer"
    echo "  saw"
    echo
    echo "Motor states:"
    echo "  good"
    echo "  broken"
    echo "  heavyload"
    echo
    echo "Mel:"
    echo "  sample rate = 44100"
    echo "  n_fft       = 2048"
    echo "  hop         = 512"
    echo "  n_mels      = 128"
    echo
    echo "FINAL COMPARISON:"
    echo
    cat "$RESULTS/06_comparison/final_comparison.txt"
} \
| tee \
"$RESULTS/RESULTS_SUMMARY.txt"


echo
echo "============================================================"
echo "ALL PIPELINES FINISHED"
echo "============================================================"
echo
echo "Results directory:"
echo "$RESULTS"
echo
echo "Most useful screenshot files:"
echo
echo "$RESULTS/00_dataset/dataset_check.txt"
echo "$RESULTS/01_spectral_subtraction/summary.txt"
echo "$RESULTS/02_iterative_wiener/summary.txt"
echo "$RESULTS/03_autoencoder/summary.txt"
echo "$RESULTS/04_pyramidal_flow/terminal_output.txt"
echo "$RESULTS/04_pyramidal_flow/checkpoint_info.txt"
echo "$RESULTS/05_audit/audit_output.txt"
echo "$RESULTS/06_comparison/final_comparison.txt"
echo "$RESULTS/RESULTS_SUMMARY.txt"
echo
echo "Finished: $(date)"
