#!/bin/bash
#SBATCH --job-name=audio_pf
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/audio_pf_%j.out
#SBATCH --error=logs/audio_pf_%j.err

echo "Starting job on $(hostname)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow

mkdir -p logs audio_checkpoints

# PYTHONPATH=. torchrun --nproc_per_node=2 training/test_audio_pipeline_forward_direct24.py
# PYTHONPATH=. python training/test_audio_pipeline_forward_direct24.py
PYTHONUNBUFFERED=1 PYTHONPATH=. python training/train_audio_direct24.py