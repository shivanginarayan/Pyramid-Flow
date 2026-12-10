# Pyramid Flow tracking pilot — completed

The end-to-end feasibility experiment is complete. Data and video generation work, and all tracking runs were evaluated and audited. The current motion/label-agreement filter **did not improve tracking**. Read [RESULTS.md](RESULTS.md) for the findings and [protocol/PROTOCOL.md](protocol/PROTOCOL.md) for decisions made before downstream evaluation.

## Main result

Three training seeds, the same eight real development sequences, first 25 frames excluding initialization, and a fixed-budget translation-only Siamese tracker:

| Training data | Mean box IoU |
| --- | ---: |
| Real only | 0.5259 |
| Real plus ordinary augmentation | 0.5241 |
| Real plus all PF clips | 0.5269 |
| Real plus size-matched random PF subset | 0.5159 |
| Real plus motion/CSRT-flow-filtered PF subset | 0.5025 |

The filter kept just one of eight longer clips (`bus_p1`). The random same-size control was `bus_p0` from the same source image. The filtered subset lost to that control at all three seeds. Adding all PF clips showed no consistent gain over ordinary augmentation. This is a small exploratory result with a weak tracker and unverified pseudo-labels; it does not establish a paper contribution or prove synthetic tracking data never helps.

## Files

- `data/`: locally available DAVIS 2017 archive, checksum, source details and extracted original data. Train and validation scenes are separate. See [data/SOURCES.md](data/SOURCES.md).
- `protocol/`: feasibility protocol and explicitly recorded follow-up decisions.
- `code/`: dataset selection, real baselines, generation, verification, motion analysis, fixed-budget training, checkpoint audit, plots and reporting.
- `outputs/candidates/`: the original eight 25-frame clips; `outputs/standard/candidates/`: eight 121-frame clips, images and run metadata. Source images came from four fixed DAVIS train scenes.
- `results/real_validation/`: historical MIL baseline and verifier audit. `results/real_validation_csrt/`: repeatable CSRT sanity-check baseline; it is not a SAM 2 or a learned modern tracker.
- `results/standard/`: candidate manifest, source-mask motion audit, CSRT/flow pseudo-trajectories, visual contact sheets, MP4 previews and an assistant visual review. The review is not independent human ground truth.
- `results/standard/tracker_training/`: all 15 checkpoints, training protocol, seed/sequence/frame metrics, an independently recomputed box-score audit, and `comparison.png` / `comparison.svg`.
- `vendor/`: pilot-local `opencv-contrib-python==4.10.0.84`; no shared environment package was changed.
- `logs/`: completed batch job output. Smoke 54801 and short batch 54803; longer batch 54810; learned-tracker study 54811; checkpoint audit 54814.

## Verification and interpretation

All eight short clips (200 frames) and eight longer clips (968 frames) exist. The original short MIL verifier was stochastic despite requesting the same RNG seed. The longer experiment uses CSRT, whose repeatability passed on eight synthetic fixtures and eight real sequences. The accumulated dense-flow position also retains fractional pixels to avoid rounding drift. The previous MIL/flow AUROC is a historical pilot observation, not validation of the new CSRT filter.

The original real MIL baseline gave 0.689 macro mean box IoU excluding initialization; CSRT gave 0.633 on the same subset. CSRT is used as a repeatable pseudo-labeler, and is not uniformly more accurate. The learned tracker is a small translation-only model trained from scratch for 600 steps per seed/arm. All five arms use matching optimizer-step budgets. Synthetic arms draw approximately half their training pairs from the selected generated bank, so data exposure and source balance change. No tracker evaluation outcomes selected checkpoints, thresholds or prompts. The eight real development scenes had already been inspected in the baseline audit and are not an untouched final test.

Static clips can get excellent agreement, and moving clips can lose their target or change identity. Only one longer clip met the exploratory combined gate. Independent generated-label annotation, more sources and stronger trackers are still needed before claiming usefulness; the present pilot does not support scaling the current filter as a successful method.

## Reproduction

Use the `pyramid` environment from the repository root. Existing experiment outputs are preserved; use a fresh output location or archive them deliberately before regenerating. The longer generator and training runner fail on existing outputs to prevent accidental overwrites.

```bash
python tracking_pilot/code/prepare.py
python tracking_pilot/code/evaluate_real.py --tracker CSRT
sbatch tracking_pilot/code/standard.slurm
# Use the actual generation job ID:
sbatch --dependency=afterok:GENERATION_JOB_ID tracking_pilot/code/train_tracker.slurm
# Use the actual training job ID:
sbatch --dependency=afterok:TRAINING_JOB_ID tracking_pilot/code/audit.slurm
```

The generation run is about 67 seconds per 121-frame clip on the measured A100 80 GB, excluding model loading and disk export. Raw data, generated media, local dependencies and binary checkpoints are excluded from Git by `.gitignore`; result tables and documentation remain reviewable.
