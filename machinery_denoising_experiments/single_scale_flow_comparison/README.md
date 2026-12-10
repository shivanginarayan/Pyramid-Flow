# Single-scale flow comparison on IDMT/DataSEC

Two experiments use the **same existing** 711 training, 158 validation, and 159 test noisy-clean log-Mel pairs in `finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv`. No new audio mixing or split generation occurs. The test targets are read only during evaluation.

| Folder | Model and initialization | Mel input | Training |
| --- | --- | --- | --- |
| `single_scale_pf/` | Same PF DiT, copied **original pretrained** 768p weights, one full-resolution stage. It never loads `audio_checkpoints_idmt_directmel_full`. | Existing 44.1 kHz, 128-bin, globally normalized log-Mel; same factor-four packing as PF. | 10 epochs, AdamW 1e-5, effective batch 3 (microbatch 1, gradient accumulation 3), seed 42. |
| `flowse/` | [Wang et al. FlowSE (Interspeech 2025)](https://github.com/Honee-W/FlowSE), official code at commit `4a16692a4a9116d5041f89e758b0add33070467b`, adapted to 128 Mel bins. Its published 24 kHz / 100-bin speech checkpoint cannot initialize this 128-bin input/output architecture, so training starts from random weights. | The **same stored** 44.1 kHz, 128-bin normalized log-Mel tensors, transposed to FlowSE's time-major shape. No extra resampling or vocoder. | Up to 50 epochs with validation early stopping, AdamW 7.5e-5, effective batch 3, seed 42. |

Both submitted training jobs now run on `gpuquick` with a **six-hour Slurm limit**. Training stops cleanly after about 5.5 hours if it has not reached the planned epoch count, then validates and saves the best checkpoint. The actual number of completed epochs and whether training was time-limited must be reported with the results.

Single-scale PF uses `stages=[1]`, `sample_ratios=[1]`, and `stage_range=[0,1]`; the one stage transports the full-resolution noisy packed Mel directly toward the clean target. The copied original DiT weights are in `single_scale_pf/original_pf_snapshot/diffusion_transformer_768p/`. Its SHA-256 is `864de0e1afd9dd2c373d957ac2c54346f5006036dc7aa8ec7605db80eea2272c`, identical to `pyramid_flow_model/diffusion_transformer_768p/diffusion_pytorch_model.safetensors`. Frozen original text-encoder/tokenizer directories are linked from that snapshot. Only the DiT is fine-tuned.

Both new runs use all 158 validation pairs for checkpoint selection. The historical three-stage PF training used a batch of three with `drop_last=True`, so its checkpoint-selection loss saw 156 of the 158 validation pairs per epoch. This difference does not affect the 159 held-out test-pair comparison, but it should be disclosed when describing training.

FlowSE uses the authors' `DiT` and `CFM` classes without editing their repository. The official training script creates new noisy mixtures and uses a different speech frontend, so `flowse/train.py` feeds our stored paired tensors to those official model classes. This is an **adaptation of FlowSE**, not a reproduction of its published speech experiment. The null text token is used because machinery clips have no transcript. The released speech checkpoint is [here](https://huggingface.co/flowse/wenetspeech4tts_Premium.pt.tar), but is not used for this 128-bin run. `flowse/vendor_deps/` contains local dependencies; the existing conda environment is unchanged. `NUMBA_DISABLE_JIT=1` works around the cluster's librosa/Numba import issue and does not alter the precomputed Mel input.

After training, both evaluations use **24 velocity-model evaluations** per sample, matching the three-stage PF run's eight Euler evaluations per stage. All test outputs are saved in this parent folder's `results/` directory: each model has `results/<model>/steps_24/summary.csv`, `per_sample.csv`, and `norm_mel/*.npy`. This controls test pairs, representation and inference-evaluation count; the models still differ in architecture, initialization, and training budget. A FlowSE result alone cannot isolate the benefit of the pyramid.

Submit from each experiment's directory so Slurm creates logs there:

```bash
cd /Users/920002990/Pyramid-Flow/machinery_denoising_experiments/single_scale_flow_comparison/single_scale_pf
sbatch train_gpu.slurm
# After training succeeds:
sbatch evaluate_gpu.slurm

cd ../flowse
sbatch train_gpu.slurm
# After training succeeds:
sbatch evaluate_gpu.slurm
```

Do not submit evaluation before its `checkpoints/best.pt` exists. To hold an evaluation until training finishes, submit with `--dependency=afterok:<training-job-id>`.

The submitted job IDs and dependencies are recorded in `JOBS.md`. When both evaluations complete, `compare_results.py` checks the pair IDs and noisy-input MSE against the original three-stage PF results in `eval_idmt_directmel/test_results.csv`, then writes `results/comparison_summary.csv` and `results/comparison_per_sample.csv`.
