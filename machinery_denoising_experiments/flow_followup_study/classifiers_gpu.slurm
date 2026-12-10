#!/bin/bash
#SBATCH --job-name=matched_cnn_tcn
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-8%2
#SBATCH --output=logs/classifier_%A_%a.out
#SBATCH --error=logs/classifier_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
KINDS=(pf flowse cnn)
SEEDS=(7 42 123)
KIND=${KINDS[$((SLURM_ARRAY_TASK_ID / 3))]}
EXPERIMENT_SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
python machinery_denoising_experiments/flow_followup_study/train_classifier.py --kind "$KIND" --seed "$EXPERIMENT_SEED"
