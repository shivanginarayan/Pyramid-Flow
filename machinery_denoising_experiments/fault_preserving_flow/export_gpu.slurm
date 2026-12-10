#!/bin/bash
#SBATCH --job-name=fault_flow_eval
#SBATCH --partition=gpuquick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=machinery_denoising_experiments/fault_preserving_flow/export_%j.out
#SBATCH --error=machinery_denoising_experiments/fault_preserving_flow/export_%j.err
set -euo pipefail
source /Users/920002990/miniconda3/etc/profile.d/conda.sh
conda activate pyramid
cd /Users/920002990/Pyramid-Flow
for arm in flow_only fault_guided; do
 NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/export_flowse.py --arm "$arm" "$@"
done
NUMBA_DISABLE_JIT=1 PYTHONPATH=. PYTHONUNBUFFERED=1 python machinery_denoising_experiments/fault_preserving_flow/evaluate.py "$@"
if [[ "${1:-}" != "--smoke" ]]; then
 NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/fault_preserving_flow/bootstrap.py --model flowse
 NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/fault_preserving_flow/subgroups.py --model flowse
fi
