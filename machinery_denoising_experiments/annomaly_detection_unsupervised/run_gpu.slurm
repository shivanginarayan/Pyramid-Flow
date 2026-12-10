#!/bin/bash
# Submit from this folder: sbatch run_gpu.slurm
#SBATCH --job-name=idmt_aegan_ad
#SBATCH --partition=gpucluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=aegan_%j.out
#SBATCH --error=aegan_%j.err

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pyramid
cd "${SLURM_SUBMIT_DIR:?Submit from the AEGAN-AD experiment folder}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMBA_CACHE_DIR="$PWD/numba_cache"
python -u run_idmt.py
