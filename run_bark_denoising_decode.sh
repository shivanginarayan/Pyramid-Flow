#!/bin/bash
#SBATCH --job-name=bark_denoise_decode
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bark_denoise_decode_%j.out
#SBATCH --error=logs/bark_denoise_decode_%j.err

echo "Starting bark denoising decode"
echo "Host: $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs
mkdir -p outputs/denoised_bark_outputs

PYTHONUNBUFFERED=1 PYTHONPATH=. python training/decode_all_denoised_bark.py

echo "Decode finished"
echo "Date: $(date)"
