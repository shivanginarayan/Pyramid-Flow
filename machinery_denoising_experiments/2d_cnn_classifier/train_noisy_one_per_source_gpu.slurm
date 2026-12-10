#!/bin/bash
# Submit from machinery_denoising_experiments/2d_cnn_classifier:
#   sbatch train_noisy_one_per_source_gpu.slurm
#SBATCH --job-name=machinery_one_snr_cnn
#SBATCH --partition=gpucluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=cnn_one_snr_%j.out
#SBATCH --error=cnn_one_snr_%j.err

set -eo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pyramid
set -u

cd "${SLURM_SUBMIT_DIR:?Submit from the classifier folder}"
if [[ ! -f classifier.py || ! -f model.py ]]; then
    echo 'Submit from machinery_denoising_experiments/2d_cnn_classifier.' >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

python -u - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable inside GPU allocation.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

cnn_run_dir="runs/noisy_one_per_source_seed42_job_${SLURM_JOB_ID}"
echo "Training on one randomly selected existing noisy variant per source: 248 train, 54 validation."
echo "Architecture and hyperparameters match the prior classifiers."
python -u classifier.py train \
    --device cuda \
    --cpu-threads "$SLURM_CPUS_PER_TASK" \
    --train-input noisy_one_per_source \
    --seed 42 \
    --epochs 50 \
    --patience 8 \
    --batch-size 16 \
    --lr 0.001 \
    --run-dir "$cnn_run_dir"

echo 'Evaluating frozen classifier on the same 159 test pair IDs.'
python -u classifier.py evaluate \
    --device cuda \
    --cpu-threads "$SLURM_CPUS_PER_TASK" \
    --run-dir "$cnn_run_dir" \
    --pf-dir pf_predictions \
    --evaluation-name all_existing_methods \
    --baseline spectral_subtraction=../../results_machinery_audio/01_spectral_subtraction/results.csv \
    --baseline iterative_wiener=../../results_machinery_audio/02_iterative_wiener/results.csv \
    --baseline cnn_denoiser=../../results_machinery_audio/03_autoencoder/results.csv \
    --baseline paper_autoencoder=../../results_machinery_audio/03b_paper_autoencoder/results.csv

echo "Results: $PWD/$cnn_run_dir/all_existing_methods/summary.csv"
