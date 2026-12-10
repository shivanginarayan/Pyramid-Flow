#!/bin/bash
#SBATCH --job-name=bark_one_overfit
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bark_one_overfit_%j.out
#SBATCH --error=logs/bark_one_overfit_%j.err

echo "Starting one-sample bark denoising overfit"
echo "Host: $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs
mkdir -p audio_checkpoints_bark_denoising_one_sample

PYTHONUNBUFFERED=1 PYTHONPATH=. python training/train_bark_denoising_one_sample.py

echo "One-sample overfit finished"
echo "Date: $(date)"
