#!/bin/bash
#SBATCH --job-name=idmt_flow_compare
#SBATCH --partition=cputest
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=compare_%j.out
#SBATCH --error=compare_%j.err

set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
PYTHONPATH=. python machinery_denoising_experiments/single_scale_flow_comparison/compare_results.py
