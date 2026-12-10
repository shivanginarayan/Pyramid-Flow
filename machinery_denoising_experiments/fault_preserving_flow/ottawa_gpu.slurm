#!/bin/bash
#SBATCH --job-name=fault_flow_ext
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/ottawa_%j.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/ottawa_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
for model in flowse single_scale_pf; do
 for arm in flow_only fault_guided; do
  NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/export_ottawa.py --model "$model" --arm "$arm"
 done
done
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/evaluate_ottawa.py
