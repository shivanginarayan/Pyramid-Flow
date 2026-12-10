#!/bin/bash
#SBATCH --job-name=data_a_snr
#SBATCH --partition=cpucluster
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/Users/920002990/Pyramid-Flow/machinery_denoising_experiments/imcra-issa/runs/pf_data_a_44k_seed42/snr_%j.out
#SBATCH --error=/Users/920002990/Pyramid-Flow/machinery_denoising_experiments/imcra-issa/runs/pf_data_a_44k_seed42/snr_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
PYTHONUNBUFFERED=1 python machinery_denoising_experiments/imcra-issa/compare_data_a_snr.py
