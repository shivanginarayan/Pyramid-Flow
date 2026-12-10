#!/bin/bash
#SBATCH --job-name=small_pf_compare
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/compare_%j.out
#SBATCH --error=logs/compare_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export OMP_NUM_THREADS=4
python machinery_denoising_experiments/small_pf_from_scratch/analyze.py
