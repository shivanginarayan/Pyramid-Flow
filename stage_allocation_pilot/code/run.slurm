#!/bin/bash
#SBATCH --job-name=pf_stage_allocation
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=stage_allocation_pilot/logs/%x_%j.out
#SBATCH --error=stage_allocation_pilot/logs/%x_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=. PYTHONUNBUFFERED=1 NUMBA_DISABLE_JIT=1 OMP_NUM_THREADS=4
python stage_allocation_pilot/code/test_pilot.py
python stage_allocation_pilot/code/run.py
python stage_allocation_pilot/code/analyze.py
python stage_allocation_pilot/code/export_review_sheets.py
python stage_allocation_pilot/code/build_rating_form.py
