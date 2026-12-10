#!/bin/bash
#SBATCH --job-name=fault_seed_summary
#SBATCH --partition=cputest
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/seeds_summary_%j.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/seeds_summary_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/fault_preserving_flow/aggregate_seeds.py --model "${1:?Specify flowse or single_scale_pf}"
