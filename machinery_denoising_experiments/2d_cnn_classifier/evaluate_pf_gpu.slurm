#!/bin/bash
# Submit from this folder: sbatch evaluate_pf_gpu.slurm
# Required classifier run: sbatch evaluate_pf_gpu.slurm runs/original_clean_seed42_job_<JOBID>
#SBATCH --job-name=machinery_pf_classify
#SBATCH --partition=gpucluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=cnn_pf_eval_%j.out
#SBATCH --error=cnn_pf_eval_%j.err

set -eo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pyramid
set -u

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the classifier folder}"
if [[ ! -f classifier.py || ! -f export_pf.py ]]; then
    echo 'Submit from machinery_denoising_experiments/2d_cnn_classifier.' >&2
    exit 1
fi

if [[ $# -ne 1 ]]; then
    echo 'Usage: sbatch evaluate_pf_gpu.slurm runs/original_clean_seed42_job_<TRAIN_JOBID>' >&2
    exit 2
fi
cnn_run_dir="$1"
evaluation_name="pf_job_${SLURM_JOB_ID}"
if [[ ! -f "$cnn_run_dir/best.pt" ]]; then
    echo "Classifier checkpoint missing: $cnn_run_dir/best.pt" >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job: $SLURM_JOB_ID; node: ${SLURMD_NODENAME:-unknown}"
echo "Frozen classifier: $PWD/$cnn_run_dir/best.pt"
echo 'No training or new noise mixing will run.'
python -u - "$cnn_run_dir" <<'PY'
import sys
from pathlib import Path
import torch
from data import PAIR_MANIFEST, MEL_MANIFEST, CLASSES, manifest_signature

if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable inside GPU allocation; check the pyramid environment.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
checkpoint = torch.load(Path(sys.argv[1]) / 'best.pt', map_location='cpu', weights_only=True)
if checkpoint['config']['manifest_sha256'] != manifest_signature(PAIR_MANIFEST, MEL_MANIFEST):
    raise SystemExit('Classifier manifests differ from the PF export dataset.')
if checkpoint['config']['classes'] != list(CLASSES):
    raise SystemExit('Classifier class order differs from this experiment.')
print('Classifier training input:', checkpoint['config']['train_input'], flush=True)
print('Selected classifier epoch:', checkpoint['epoch'], flush=True)
PY

echo 'Step 1/2: export all test PF predictions (resumes matching cached predictions).'
python -u export_pf.py --output-dir pf_predictions --steps 8

# Separate processes release PF GPU memory before loading the small classifier.
echo 'Step 2/2: classify clean, noisy, and PF features with the same frozen CNN.'
python -u classifier.py evaluate \
    --device cuda \
    --cpu-threads "$SLURM_CPUS_PER_TASK" \
    --run-dir "$cnn_run_dir" \
    --pf-dir pf_predictions \
    --evaluation-name "$evaluation_name"

python -u - "$cnn_run_dir/$evaluation_name/summary.csv" <<'PY'
import csv
import sys

with open(sys.argv[1], newline='') as f:
    rows = {r['method']: r for r in csv.DictReader(f)}
print('\nFrozen-classifier comparison (all values in percent):')
for name in ('clean', 'noisy', 'pf'):
    r = rows[name]
    print(f"{name:6s} N={r['n']} accuracy={100*float(r['accuracy']):.2f} "
          f"balanced_accuracy={100*float(r['balanced_accuracy']):.2f} "
          f"macro_F1={100*float(r['macro_f1']):.2f}")
print('\nPF minus noisy (percentage points; negative means worse):')
for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
    delta = 100 * (float(rows['pf'][metric]) - float(rows['noisy'][metric]))
    print(f'{metric}: {delta:+.2f}')
print('Results:', sys.argv[1])
PY
