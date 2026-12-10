#!/bin/bash
#SBATCH --job-name=flow_matched_and_curves
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/finish_%j.out
#SBATCH --error=logs/finish_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
RUN=machinery_denoising_experiments/flow_followup_study
python "$RUN/score.py" --stage baseline
for KIND in pf flowse cnn; do
    for EXPERIMENT_SEED in 7 42 123; do
        python "$RUN/train_classifier.py" --kind "$KIND" --seed "$EXPERIMENT_SEED"
    done
done
python "$RUN/score.py" --stage main
python "$RUN/score.py" --stage seeds
