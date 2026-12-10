#!/bin/bash
# Submit from this folder: sbatch run_gpu.slurm
#SBATCH --job-name=idmt_fisher_asd
#SBATCH --partition=gpucluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=fisher_%j.out
#SBATCH --error=fisher_%j.err

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pyramid
cd "${SLURM_SUBMIT_DIR:?Submit from the FISHER experiment folder}"
export PYTHONUNBUFFERED=1
export HF_HOME="$PWD/hf_cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
python -u run_idmt.py
