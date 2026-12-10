# Smaller PF trained from scratch on IDMT–DataSEC

This experiment reads the existing 711/158/159 train/validation/test paired normalized log-Mel tensors and their existing split. No noise is mixed. `single` and `pyramid` use the **same** small PF transformer: 4 joint and 8 single blocks, 12 attention heads of dimension 64 (width 768). Original PF has 8 joint blocks, 16 single blocks and 30 heads. The denoising transformer is initialized randomly: no original or IDMT-fine-tuned PF transformer checkpoint is loaded. The fixed `machinery audio` text condition still uses the existing **frozen pretrained** PF text encoder, so the entire system is not pretrained-free. No audio VAE is used.

Both use seed 42, AdamW at 7.5e-5, weight decay 0.01, batch size 3, bfloat16 autocast and up to 20 epochs with best validation flow loss checkpointing. Both have the same six-hour Slurm limit and stop training after roughly 19000 seconds to leave time for validation. Their completed epoch counts and compute differ; equal epochs do not imply equal compute. The three-stage flow objective is not identical to the single-stage objective; validation losses are for selecting a checkpoint within a run, not a cross-model quality metric. The last validation batch is padded by duplicating its last item so the three-stage wrapper receives a multiple of three; the same rule is used for both models. Validation includes all 158 original pairs but the last item has extra weight. The test set is not used for checkpoint selection.

Inference uses 24 velocity evaluations: 24 at full resolution for `single`, 8 at each resolution for `pyramid`. Results are normalized log-Mel MSE, not waveform SNR; predictions are saved as `.npy` files. Test samples from one clean source are correlated. This is an exploratory comparison, not proof of generalization or novelty.

From this folder, submit two independent jobs:

```bash
sbatch train_gpu.slurm --variant single
sbatch train_gpu.slurm --variant pyramid
```

After each successful training job, evaluate using the same variant and seed:

```bash
sbatch evaluate_gpu.slurm --variant single
sbatch evaluate_gpu.slurm --variant pyramid
```

The logs are in `logs/`, checkpoints and loss history in `runs/<variant>_seed42/`, and per-sample and summary results in `results/<variant>_seed42/`. Avoid launching overlapping runs of the same variant and seed because they write to the same paths. Smoke tests accept `--max-train`, `--max-val`, and `--max-test`; use a different seed to avoid overwriting full runs.

The evaluations also report GPU time and allocated memory after three warm-up clips over the following 30 clips. These measurements use float32 model weights with bfloat16 autocast; historical PF used bfloat16 weights and the old benchmark sampled test clips across the full list. Thus the resource numbers are useful measurements, but precision and sample selection differ and must be disclosed. The frozen text encoder is present on the GPU during measurement.

After both evaluations, `analyze.py` checks the test pair IDs, evaluates the existing distinct-clean-trained condition CNN, and writes `results/comparison.csv` alongside the previous PF and FlowSE measurements. This is a fixed-classifier assessment, not classifier retraining.

Submitted full run: single training 54998 -> evaluation 55001; pyramid training 54999 -> evaluation 55000; comparison 55002 waits for both evaluations. Check with `squeue -u "$USER"`, and consult the corresponding `logs/` files if a job fails. A dependent job does not run when a prerequisite fails.
