#!/bin/bash

#SBATCH --job-name=idmt_pf_eval
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/idmt_pf_eval_%j.out
#SBATCH --error=logs/idmt_pf_eval_%j.err

echo "Starting on $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

IDMT_MAX_SAMPLES=0 \
IDMT_DENOISE_STEPS=8 \
PYTHONUNBUFFERED=1 \
PYTHONPATH=. \
python training/eval_idmt_directmel_test.py
