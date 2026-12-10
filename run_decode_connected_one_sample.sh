#!/bin/bash
#SBATCH --job-name=decode_conn
#SBATCH --partition=gpucluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/decode_conn_%j.out
#SBATCH --error=logs/decode_conn_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyramid

cd ~/Pyramid-Flow
mkdir -p outputs logs

python training/decode_melvae_timechunk_to_audio.py \
  --packed_pt \
  finetune_data/bark/predicted_clean_bark_latents_connected_8steps/2mJbGx5D-zA_150_160_dacvae_latent_decoded_from_direct24_packed_predicted_clean.pt \
  --mel_vae_ckpt \
  outputs/small_mel_vae_folder.pt \
  --output_wav \
  outputs/connected_denoised_overfit_8steps.wav
