#!/bin/bash
#SBATCH --job-name=idmt_cnn_tcn_seeds
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/seeds_%A_%a.out
#SBATCH --error=logs/seeds_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
case "$SLURM_ARRAY_TASK_ID" in
    0) TRAIN_INPUT=clean; EXPERIMENT_SEED=7 ;;
    1) TRAIN_INPUT=noisy; EXPERIMENT_SEED=7 ;;
    2) TRAIN_INPUT=clean; EXPERIMENT_SEED=123 ;;
    3) TRAIN_INPUT=noisy; EXPERIMENT_SEED=123 ;;
    *) exit 1 ;;
esac
RUN=machinery_denoising_experiments/cnn_tcn_classifier
echo "Training=$TRAIN_INPUT seed=$EXPERIMENT_SEED job=$SLURM_JOB_ID"
python "$RUN/train.py" train --run-dir "$RUN/runs/${TRAIN_INPUT}_seed${EXPERIMENT_SEED}" --train-input "$TRAIN_INPUT" --device cuda --seed "$EXPERIMENT_SEED" --epochs 500 --patience 10 --batch-size 32 --lr 0.0003 --cpu-threads 4
python "$RUN/evaluate.py" --run-dir "$RUN/runs/${TRAIN_INPUT}_seed${EXPERIMENT_SEED}" --output-dir "$RUN/results/${TRAIN_INPUT}_seed${EXPERIMENT_SEED}" --methods clean noisy original_pyramid_pf flowse
