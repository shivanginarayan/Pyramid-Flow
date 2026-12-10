#!/bin/bash
#SBATCH --job-name=idmt_cnn_tcn
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/run_%j.out
#SBATCH --error=logs/run_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
RUN=machinery_denoising_experiments/cnn_tcn_classifier
python "$RUN/train.py" train --run-dir "$RUN/runs/clean_seed42" --train-input clean --device cuda --seed 42 --epochs 500 --patience 10 --batch-size 32 --lr 0.0003 --cpu-threads 4
python "$RUN/evaluate.py" --run-dir "$RUN/runs/clean_seed42" --output-dir "$RUN/results/clean_seed42"
