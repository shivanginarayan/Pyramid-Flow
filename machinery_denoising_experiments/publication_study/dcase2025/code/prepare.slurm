#!/bin/bash
#SBATCH --job-name=dcase_prepare
#SBATCH --partition=gpuquick
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=machinery_denoising_experiments/publication_study/dcase2025/logs/%x_%j.out
#SBATCH --error=machinery_denoising_experiments/publication_study/dcase2025/logs/%x_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1
python machinery_denoising_experiments/publication_study/dcase2025/code/prepare.py
