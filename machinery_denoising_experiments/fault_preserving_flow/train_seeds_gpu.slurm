#!/bin/bash
#SBATCH --job-name=fault_more_seeds
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/seeds_train_%A_%a.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/seeds_train_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
model="${1:?Specify flowse or single_scale_pf}"
seeds=(7 7 123 123)
arms=(flow_only fault_guided flow_only fault_guided)
script=train_flowse.py
if [[ "$model" == single_scale_pf ]]; then script=train_pf.py; elif [[ "$model" != flowse ]]; then exit 2; fi
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python "machinery_denoising_experiments/fault_preserving_flow/$script" --arm "${arms[$SLURM_ARRAY_TASK_ID]}" --seed "${seeds[$SLURM_ARRAY_TASK_ID]}"
