#!/bin/bash
#SBATCH --job-name=bark_conn_var
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bark_conn_var_%j.out
#SBATCH --error=logs/bark_conn_var_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow
mkdir -p logs

PYTHONUNBUFFERED=1 PYTHONPATH=. \
python training/train_bark_denoising_connected_one_sample_varying_lr1e5.py
