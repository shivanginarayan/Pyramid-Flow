#!/bin/bash
#SBATCH --job-name=cnn_tcn_seed_summary
#SBATCH --partition=cputest
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/seed_summary_%j.out
#SBATCH --error=logs/seed_summary_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
python machinery_denoising_experiments/cnn_tcn_classifier/summarize_seeds.py
