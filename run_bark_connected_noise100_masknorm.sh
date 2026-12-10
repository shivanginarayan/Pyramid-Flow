#!/bin/bash
#SBATCH --job-name=bark_n100_mask
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bark_n100_mask_%j.out
#SBATCH --error=logs/bark_n100_mask_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow
mkdir -p logs

echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

PYTHONUNBUFFERED=1 PYTHONPATH=. \
python \
training/train_bark_denoising_connected_noise100_masknorm.py

status=$?

echo "End time: $(date)"
echo "Exit status: ${status}"

exit ${status}
