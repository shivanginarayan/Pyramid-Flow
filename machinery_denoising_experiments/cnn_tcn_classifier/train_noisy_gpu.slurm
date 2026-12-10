#!/bin/bash
#SBATCH --job-name=idmt_cnn_tcn_noisy
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/noisy_%j.out
#SBATCH --error=logs/noisy_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
RUN=machinery_denoising_experiments/cnn_tcn_classifier
python "$RUN/train.py" train --run-dir "$RUN/runs/noisy_seed42" --train-input noisy --device cuda --seed 42 --epochs 500 --patience 10 --batch-size 32 --lr 0.0003 --cpu-threads 4
python "$RUN/evaluate.py" --run-dir "$RUN/runs/noisy_seed42" --output-dir "$RUN/results/noisy_seed42" --methods clean noisy original_pyramid_pf flowse
