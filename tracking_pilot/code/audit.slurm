#!/bin/bash
#SBATCH --job-name=tracking_audit
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=tracking_pilot/logs/%x_%j.out
#SBATCH --error=tracking_pilot/logs/%x_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1
python tracking_pilot/code/audit_checkpoints.py
python tracking_pilot/code/summarize_pilot.py
python tracking_pilot/code/plot_results.py
