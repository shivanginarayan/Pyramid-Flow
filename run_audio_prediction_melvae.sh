#!/bin/bash
#SBATCH --job-name=audio_pred_melvae
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/audio_pred_melvae_%j.out
#SBATCH --error=logs/audio_pred_melvae_%j.err

echo "Starting prediction on $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs

PYTHONUNBUFFERED=1 PYTHONPATH=. python training/predict_audio_melvae_timechunk16.py
