#!/bin/bash

#SBATCH --job-name=idmt_directmel_1pair
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/idmt_directmel_1pair_%j.out
#SBATCH --error=logs/idmt_directmel_1pair_%j.err

echo "Starting job on $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"
echo "Job ID: $SLURM_JOB_ID"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

PYTHONUNBUFFERED=1 \
PYTHONPATH=. \
python training/train_idmt_directmel_onepair.py
