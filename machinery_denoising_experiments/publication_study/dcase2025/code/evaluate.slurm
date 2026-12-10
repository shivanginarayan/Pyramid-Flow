#!/bin/bash
#SBATCH --job-name=dcase_flow
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/publication_study/dcase2025/logs/%x_%j.out
#SBATCH --error=machinery_denoising_experiments/publication_study/dcase2025/logs/%x_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1
python machinery_denoising_experiments/publication_study/cross_domain/verify_pyramid.py
for model in three_stage_pf single_scale_pf flowse; do
  python machinery_denoising_experiments/publication_study/dcase2025/code/export.py --model "$model" --max-samples 2
  python machinery_denoising_experiments/publication_study/dcase2025/code/export.py --model "$model"
done
python machinery_denoising_experiments/publication_study/dcase2025/code/analyze.py
python machinery_denoising_experiments/publication_study/dcase2025/code/decision.py
