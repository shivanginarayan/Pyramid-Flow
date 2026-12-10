#!/bin/bash
#SBATCH --job-name=fault_seed_eval
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/seeds_eval_%A_%a.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/seeds_eval_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
model="${1:?Specify flowse or single_scale_pf}"
seeds=(7 123)
seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
script=export_flowse.py
if [[ "$model" == single_scale_pf ]]; then script=export_pf.py; elif [[ "$model" != flowse ]]; then exit 2; fi
for arm in flow_only fault_guided; do
 NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python "machinery_denoising_experiments/fault_preserving_flow/$script" --arm "$arm" --seed "$seed"
done
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/evaluate.py --model "$model" --seed "$seed"
