#!/bin/bash
#SBATCH --job-name=flow_followup_export
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%2
#SBATCH --output=logs/export_%A_%a.out
#SBATCH --error=logs/export_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
case "$SLURM_ARRAY_TASK_ID" in
    0) KIND=pf ;;
    1) KIND=flowse ;;
    2) KIND=cnn ;;
esac
RUN=machinery_denoising_experiments/flow_followup_study
python "$RUN/export.py" --kind "$KIND" --dataset existing
python "$RUN/export.py" --kind "$KIND" --dataset severity
