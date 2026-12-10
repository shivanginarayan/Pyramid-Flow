#!/bin/bash
#SBATCH --job-name=bark_denoise_pf
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/bark_denoise_pf_%j.out
#SBATCH --error=logs/bark_denoise_pf_%j.err

echo "Starting bark denoising PF training"
echo "Host: $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs
mkdir -p audio_checkpoints_bark_denoising

PYTHONUNBUFFERED=1 PYTHONPATH=. python training/train_bark_denoising.py

