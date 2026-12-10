#!/bin/bash
#SBATCH --job-name=idmt_recorded_score
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/score_%j.out
#SBATCH --error=logs/score_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
python machinery_denoising_experiments/idmt_recorded_noise_evaluation/score.py
