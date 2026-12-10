#!/bin/bash
# Submit from machinery_denoising_experiments/2d_cnn_classifier:
#   sbatch train_gpu.slurm
#SBATCH --job-name=machinery_cnn
#SBATCH --partition=gpucluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=cnn_train_%j.out
#SBATCH --error=cnn_train_%j.err

set -eo pipefail

# Use the same environment initialization as the existing PF Slurm jobs.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pyramid
set -u

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the classifier folder}"
if [[ ! -f classifier.py || ! -f model.py ]]; then
    echo 'Submit from machinery_denoising_experiments/2d_cnn_classifier.' >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job: $SLURM_JOB_ID; node: ${SLURMD_NODENAME:-unknown}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
python -u - <<'PY'
import sys
import torch
print('Python:', sys.executable, flush=True)
print('PyTorch:', torch.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable inside GPU allocation. Check the pyramid environment and cluster CUDA configuration.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

cnn_run_dir="runs/original_clean_seed42_job_${SLURM_JOB_ID}"
echo "Output: $PWD/$cnn_run_dir"
python -u classifier.py train \
    --device cuda \
    --cpu-threads "$SLURM_CPUS_PER_TASK" \
    --train-input clean \
    --seed 42 \
    --run-dir "$cnn_run_dir"

echo "Training complete. Classifier: $PWD/$cnn_run_dir/best.pt"
echo 'PF export and test evaluation are separate steps; see README.md.'
