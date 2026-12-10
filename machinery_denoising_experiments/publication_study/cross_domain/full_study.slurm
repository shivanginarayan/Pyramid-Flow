#!/bin/bash
#SBATCH --job-name=pf_compare
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/publication_study/logs/%x_%j.out
#SBATCH --error=machinery_denoising_experiments/publication_study/logs/%x_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1
python machinery_denoising_experiments/publication_study/cross_domain/verify_pyramid.py
for dataset in bldc mafaulda; do
  python machinery_denoising_experiments/publication_study/cross_domain/export.py --dataset "$dataset" --model three_stage_pf --steps 8
  python machinery_denoising_experiments/publication_study/cross_domain/export.py --dataset "$dataset" --model single_scale_pf --steps 24
  python machinery_denoising_experiments/publication_study/cross_domain/export.py --dataset "$dataset" --model flowse --steps 24
  python machinery_denoising_experiments/publication_study/diagnosis/analyze.py --dataset "$dataset"
  python machinery_denoising_experiments/publication_study/diagnosis/summarize.py --dataset "$dataset"
  python machinery_denoising_experiments/publication_study/diagnosis/normal_reference.py --dataset "$dataset"
done
