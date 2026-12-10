#!/bin/bash

#SBATCH --job-name=paper_ae
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=07:55:00
#SBATCH --output=results_machinery_audio/03b_paper_autoencoder/slurm_%j.out
#SBATCH --error=results_machinery_audio/03b_paper_autoencoder/slurm_%j.err

set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow/machinery_denoising_experiments

echo "=============================================="
echo "PAPER-STYLE AUTOENCODER"
echo "=============================================="
echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "CUDA: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo

PYTHONUNBUFFERED=1 \
python 04b_paper_autoencoder.py \
2>&1 | tee \
~/Pyramid-Flow/results_machinery_audio/03b_paper_autoencoder/terminal_output.txt

echo
echo "Finished: $(date)"
