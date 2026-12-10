#!/bin/bash
#SBATCH --job-name=fault_pf_repeats
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/pf_seeds_%j.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/pf_seeds_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
for seed in 7 123; do
 for arm in flow_only fault_guided; do
  NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/train_pf.py --seed "$seed" --arm "$arm"
  NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/export_pf.py --seed "$seed" --arm "$arm"
 done
 NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/evaluate.py --model single_scale_pf --seed "$seed"
done
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/fault_preserving_flow/aggregate_seeds.py --model single_scale_pf
