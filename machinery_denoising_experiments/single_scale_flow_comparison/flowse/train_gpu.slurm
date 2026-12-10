#!/bin/bash
#SBATCH --job-name=idmt_flowse
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/single_scale_flow_comparison/flowse/train.py --max-runtime-seconds 19800
