#!/bin/bash
#SBATCH --job-name=adaptive_pf_budgets
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=../results/pf_%j.out
#SBATCH --error=../results/pf_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
for split in validation test; do
    NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python \
        machinery_denoising_experiments/adaptive_flow_compute/evaluate_budgets.py \
        --model single_scale_pf --split "$split"
done
