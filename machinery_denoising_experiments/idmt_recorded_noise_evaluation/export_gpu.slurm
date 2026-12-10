#!/bin/bash
#SBATCH --job-name=idmt_recorded_noise
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/export_%A_%a.out
#SBATCH --error=logs/export_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
case "$SLURM_ARRAY_TASK_ID" in
    0) FLOW_MODEL=pf ;;
    1) FLOW_MODEL=flowse ;;
    *) exit 1 ;;
esac
python machinery_denoising_experiments/idmt_recorded_noise_evaluation/export.py --model "$FLOW_MODEL"
