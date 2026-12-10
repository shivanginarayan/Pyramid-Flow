#!/bin/bash
#SBATCH --job-name=pf_data_a_eval
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/Users/920002990/Pyramid-Flow/machinery_denoising_experiments/imcra-issa/runs/pf_data_a_44k_seed42/eval_%j.out
#SBATCH --error=/Users/920002990/Pyramid-Flow/machinery_denoising_experiments/imcra-issa/runs/pf_data_a_44k_seed42/eval_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
PYTHONUNBUFFERED=1 PYTHONPATH=. python machinery_denoising_experiments/imcra-issa/evaluate_pf_data_a.py
