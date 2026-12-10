#!/bin/bash
#SBATCH --job-name=ottawa_external
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/selective_denoising/ottawa_frozen_test/gpu_%j.out
#SBATCH --error=machinery_denoising_experiments/selective_denoising/ottawa_frozen_test/gpu_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
for model in single_scale_pf flowse; do
  NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/selective_denoising/ottawa_frozen_test/export.py --model "$model"
done
