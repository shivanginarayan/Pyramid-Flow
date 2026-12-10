#!/bin/bash
#SBATCH --job-name=flow_denoiser_seeds
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/denoiser_%A_%a.out
#SBATCH --error=logs/denoiser_%A_%a.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
RUN=machinery_denoising_experiments/flow_followup_study
case "$SLURM_ARRAY_TASK_ID" in
    0) KIND=pf; EXPERIMENT_SEED=7 ;;
    1) KIND=pf; EXPERIMENT_SEED=123 ;;
    2) KIND=flowse; EXPERIMENT_SEED=7 ;;
    3) KIND=flowse; EXPERIMENT_SEED=123 ;;
esac
OUTPUT="$RUN/denoiser_seeds/${KIND}_seed${EXPERIMENT_SEED}"
if [ "$KIND" = pf ]; then
    python "$RUN/train_pf.py" --seed "$EXPERIMENT_SEED"
else
    OMP_NUM_THREADS=4 python machinery_denoising_experiments/single_scale_flow_comparison/flowse/train.py --seed "$EXPERIMENT_SEED" --output-dir "$OUTPUT" --epochs 50 --patience 10 --max-runtime-seconds 5700
fi
python "$RUN/export.py" --kind "$KIND" --checkpoint "$OUTPUT/best.pt" --tag "${KIND}_seed${EXPERIMENT_SEED}" --dataset existing --split test
