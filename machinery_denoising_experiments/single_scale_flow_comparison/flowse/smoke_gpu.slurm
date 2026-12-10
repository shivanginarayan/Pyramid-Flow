#!/bin/bash
#SBATCH --job-name=idmt_flowse_smoke
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/single_scale_flow_comparison/flowse/train.py --epochs 1 --max-train 3 --max-val 2 --output-dir machinery_denoising_experiments/single_scale_flow_comparison/flowse/smoke_checkpoints
