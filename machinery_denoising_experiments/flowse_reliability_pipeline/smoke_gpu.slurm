#!/bin/bash
#SBATCH --job-name=flowse_reliability
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=machinery_denoising_experiments/flowse_reliability_pipeline/smoke_%j.out
#SBATCH --error=machinery_denoising_experiments/flowse_reliability_pipeline/smoke_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/flowse_reliability_pipeline/smoke_gpu.py
