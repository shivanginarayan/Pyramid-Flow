#!/bin/bash

#SBATCH --job-name=idmt_pf_1pair
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/idmt_pf_1pair_%j.out
#SBATCH --error=logs/idmt_pf_1pair_%j.err

cd ~/Pyramid-Flow

mkdir -p logs

source ~/.bashrc
conda activate pyramid

export PYTHONPATH=.

python training/train_idmt_directmel_onepair.py
