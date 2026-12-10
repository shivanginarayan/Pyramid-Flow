#!/bin/bash
#SBATCH --job-name=bark_n100_pf
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bark_n100_pf_%j.out
#SBATCH --error=logs/bark_n100_pf_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow
mkdir -p logs

echo "BARK_DENOISE_STEPS=${BARK_DENOISE_STEPS:-8}"
echo "BARK_MAX_SAMPLES=${BARK_MAX_SAMPLES:-1}"

PYTHONUNBUFFERED=1 PYTHONPATH=. \
python \
training/predict_bark_denoising_connected_noise100_single_stage.py
