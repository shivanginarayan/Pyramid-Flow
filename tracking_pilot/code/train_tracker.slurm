#!/bin/bash
#SBATCH --job-name=tracking_train
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=tracking_pilot/logs/%x_%j.out
#SBATCH --error=tracking_pilot/logs/%x_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1
python tracking_pilot/code/motion_audit.py --variant standard
python tracking_pilot/code/train_tracker.py --steps 600 --seeds 7 42 123
