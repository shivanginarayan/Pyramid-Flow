#!/bin/bash
#SBATCH --job-name=bark_pred_minus
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bark_pred_minus_%j.out
#SBATCH --error=logs/bark_pred_minus_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs

PYTHONUNBUFFERED=1 PYTHONPATH=. \
python training/predict_bark_denoising.py
