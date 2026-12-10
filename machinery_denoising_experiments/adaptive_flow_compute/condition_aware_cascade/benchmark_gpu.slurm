#!/bin/bash
#SBATCH --job-name=pf_cascade
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/adaptive_flow_compute/results/single_scale_pf/condition_aware_cascade/gpu_%j.out
#SBATCH --error=machinery_denoising_experiments/adaptive_flow_compute/results/single_scale_pf/condition_aware_cascade/gpu_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/live_benchmark.py --split test
