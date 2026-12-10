#!/bin/bash
#SBATCH --job-name=audio_pred
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/audio_pred_%j.out
#SBATCH --error=logs/audio_pred_%j.err

echo "Starting prediction on $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

PYTHONUNBUFFERED=1 PYTHONPATH=. python training/predict_audio_direct24.py