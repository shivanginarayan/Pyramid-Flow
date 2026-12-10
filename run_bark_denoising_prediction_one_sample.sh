#!/bin/bash
#SBATCH --job-name=bark_denoise_pred
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bark_denoise_pred_%j.out
#SBATCH --error=logs/bark_denoise_pred_%j.err

echo "Starting bark denoising prediction"
echo "Host: $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs
mkdir -p finetune_data/bark/predicted_clean_bark_latents

PYTHONUNBUFFERED=1 PYTHONPATH=. python training/predict_bark_denoising_one_sample_debug_sign.py

echo "Prediction finished"
echo "Date: $(date)"
