#!/bin/bash
#SBATCH --job-name=fault_flow
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/train_%A_%a.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/train_%A_%a.err
#SBATCH --array=0-1
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
arms=(flow_only fault_guided)
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/train_flowse.py --arm "${arms[$SLURM_ARRAY_TASK_ID]}" "$@"
