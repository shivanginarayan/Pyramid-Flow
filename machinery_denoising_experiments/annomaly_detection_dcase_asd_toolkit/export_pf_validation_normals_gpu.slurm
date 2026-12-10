#!/bin/bash
# Submit from this directory: sbatch export_pf_validation_normals_gpu.slurm
#SBATCH --job-name=pf_val_calibration
#SBATCH --partition=gpucluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=pf_val_calibration_%j.out
#SBATCH --error=pf_val_calibration_%j.err

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pyramid
cd "${SLURM_SUBMIT_DIR:?Submit from the anomaly-detection folder}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
python -u export_pf_train_normals.py --split val --state both
python -u run_thresholded_idmt.py
