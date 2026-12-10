# Completed tracking feasibility pilot

The queued short jobs completed, followed by a longer 121-frame-per-clip experiment and fixed-budget downstream training. All PF generation uses the original video checkpoint. This is a small exploratory development experiment, not a publication-ready tracking benchmark.

## Data and execution

- DAVIS 2017 is locally available and passed ZIP integrity and split checks. Eight train and eight separate validation sources were fixed before scoring.
- The short pilot produced eight 25-frame clips. The standard follow-up produced 8 clips and 968 frames from the same four training images. Repeated prompts/seeds are correlated and are not eight independent source scenes.
- Standard generation used 10 steps per stage and 16 temporal units; mean generation time was 66.7 seconds per clip on an A100 80 GB, excluding initial model loading. This is a workload measurement with other cluster jobs present.
- CSRT from a pilot-local OpenCV contrib package supplied standard pseudo-boxes; dense flow and source-mask feature tracks supplied heuristic verification. MIL was used in the historical short experiment. CSRT repeatability passed on both eight synthetic fixtures and eight real sequences.
- Independent human annotations of generated trajectories have not been collected. Pseudo-boxes are not ground truth. Source-mask point retention and flow agreement can also follow the wrong target.

## Generated-data selection

The fixed exploratory motion check accepted 2/8 clips before the agreement requirement. The combined motion/retention/CSRT-flow rule retained 1/8 clips: bus_p1.

## Downstream result

Each arm used the same three-convolution translation-only Siamese tracker from scratch, 600 Adam steps, batch 16, seeds 7/42/123 and final checkpoints. Every seed was scored on all eight real development sequences and the first 25 frames, excluding initialization. No tracking evaluation label chose checkpoints or filtering parameters. This is a weak fixed-scale feasibility control; it cannot establish state-of-the-art tracking.

| Training arm | Mean box IoU | Seed SD | Recall at IoU 0.5 |
| --- | ---: | ---: | ---: |
| pf_all | 0.5269 | 0.0160 | 0.5990 |
| pf_filtered | 0.5025 | 0.0287 | 0.5833 |
| pf_random_subset | 0.5159 | 0.0339 | 0.6181 |
| real_augmented | 0.5241 | 0.0079 | 0.6094 |
| real_only | 0.5259 | 0.0154 | 0.6215 |

Seed SD describes variation in these three training runs, not uncertainty across machines, videos or populations. The eight real sequences were already inspected for the separate baseline/verifier audits, so this is development evaluation, not an untouched final test.

Filtered-minus-real-augmentation IoU by seed: 7: -0.0100, 42: -0.0583, 123: +0.0036.
Filtered-minus-random-subset IoU by seed: 7: -0.0093, 42: -0.0101, 123: -0.0208.

The filtered arm does not consistently beat both controls across seeds. The current run does not demonstrate a reliable advantage for the selection framework.

## Remaining research requirements

The infrastructure and local data are operational. A paper still needs independent label-quality annotation, a strong modern tracker, many more training sources, full-length/occlusion-aware evaluation and a fresh real test set. The prompts do not guarantee motion or occlusion. Static generation, disappearing targets, label drift and source imbalance remain substantive research problems. The generic generation-to-pseudo-label pipeline has prior art; using PF alone does not establish novelty.

Files: `results/standard/tracker_training/` for checkpoints, protocol and seed/sequence/frame scores; `results/standard/motion_audit/` for motion measurements and nine-frame views; `results/standard/previews/` for MP4 previews; `protocol/PROTOCOL.md` for decisions and amendments.
