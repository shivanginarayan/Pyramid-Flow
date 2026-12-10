# FlowSE reliability pipeline: IDMT feasibility study

This folder implements a two-stage, **spectrogram-domain** research pipeline on the existing IDMT–DataSEC dataset. A frozen adapted FlowSE denoises the noisy normalized log-Mel; the same detector scores the noisy and FlowSE inputs independently. Separately calibrated thresholds turn the two scores into alarms. The primary rule returns `normal` if neither alarms, `anomaly` if both alarm and `review` if they disagree. A review is not a correct diagnosis and a referred fault is not automatically detected. Both branches can agree and still be wrong. This rule is a reliability hypothesis, not a validated fault-preservation test or safety guarantee. FlowSE does not predict a waveform or phase here.

## Detectors and calibration

1. **Mel cosine 1-NN** uses one clean target per distinct normal training source clip as a reference: good and heavy load are normal, broken is the anomaly. There are 161 normal reference clips. Score is cosine distance from flattened normalized log-Mel to its nearest normal reference. This is a simple local mel detector, **not** the ASDKit waveform raw_spec recipe.
2. **Supervised clean CNN** uses the existing clean-trained three-class CNN's softmax score for broken. This is a supervised classifier, not an unsupervised anomaly detector. Its raw-input score often saturates near one; the normal 95th-percentile cutoff is exactly 1.0 for the main split, leading to raw alarms never firing under a strict `>` rule. The scored CNN is fixed, but it was trained with good, heavy-load and broken labels.

The 35 normal validation source clips are split by source and normal condition with a fixed seed. For seed 42, 17 source clips (48 mixtures) calibrate each branch's separate normal 95th-percentile threshold, and 18 source clips (53 mixtures) set review-budget thresholds. Broken validation labels are not used for threshold or policy fitting. The thresholds use empirical normal mixtures, whose three noise variants share a clip. They are not statistically guaranteed 5% false-alarm thresholds. The upstream FlowSE and CNN checkpoints previously used validation for model selection; thus even this normal-only calibration is not completely independent of model development. Reference clips, threshold choices, per-source split IDs and all scores are saved under `results/flowse_<steps>_seed_<seed>/policy.json`.

## Comparisons and workload

Each setting saves the 159 test mixture decisions and a summary for:

- noisy and FlowSE detectors without review, and an equal average of their normal-calibrated score percentiles;
- the agreement rule, which has its own observed workload;
- denoised-score uncertainty, noisy-score uncertainty, disagreement-priority, and random review with thresholds fitted **only** on the separate normal validation-policy sources;
- fixed-review-count *offline batch* comparisons for those same rules, which sort the 159 **unlabeled** test scores and select exactly the specified number for review. These batch policies are transductive evaluation controls, not streaming inference thresholds. They let different rankings be compared at the same actual count; ties are resolved deterministically by pair ID. The exact fault labels and clean target are never used to rank, fit a threshold, or decide whether to review.

Validation-calibrated methods target review fractions on normal validation mixtures, **not** fixed overall test workload. Their actual overall and class-specific test review fractions can differ substantially and are reported. Denoised-score, noisy-score, disagreement-priority and random baselines use the same FlowSE-only binary decision for unreviewed samples, isolating referral rankings. The empirical percentile distance to the 95th-percentile boundary is only a heuristic, not calibrated confidence. In the disagreement-priority rule, raw/FlowSE alarm disagreement has first priority and denoised-score proximity breaks ties. `aggregate.py` additionally simulates 2,000 random unlabeled review allocations per offline budget; these are algorithmic randomization summaries on the same test clips, not confidence intervals across machines.

`summary.csv` includes actual reviews, reviews of faults/normals, automatic false alarms, missed faults over all and automatically handled faults, coverage, and automatic error rate. `decisions.csv` records every view's score and output. `results/all_settings.csv` combines split seeds 7/42/123 for 24-step FlowSE and seed 42 for 8-step FlowSE; `offline_random_review_distribution.csv` describes the random baselines. These seeds split normal validation sources, not independent model-training runs. The 159 IDMT test mixtures originate from only 55 source clips and a few underlying recordings. Each motor condition is associated with a different engine group. Noise files and source clips are disjoint across the recorded train/validation/test manifest, but physical-machine and recording-session independence is not established. The IDMT test was inspected repeatedly before this study. Any conclusions are limited to this exploratory synthetic-noise setup; the implementation itself does not establish novelty or publication acceptance.

## Running and inference

From the repository root in the `pyramid` environment:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/flowse_reliability_pipeline/pipeline.py --steps 24 --split-seed 42
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/flowse_reliability_pipeline/pipeline.py --steps 24 --split-seed 7
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/flowse_reliability_pipeline/pipeline.py --steps 24 --split-seed 123
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/flowse_reliability_pipeline/pipeline.py --steps 8 --split-seed 42
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/flowse_reliability_pipeline/aggregate.py
```

For a new three-second waveform on a CUDA GPU:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/flowse_reliability_pipeline/infer.py --waveform path/to/noisy.wav --detector mel_cosine_1nn --steps 24 --split-seed 42 --pair-id 0
```

The script loads the frozen adapted FlowSE checkpoint, IDMT normalization, detector and validation thresholds; resamples to 44.1 kHz and pads or truncates to 3 seconds. FlowSE starts from a Gaussian seeded by `60000 + pair-id`, which the caller can fix for repeatability. A prepared normalized `--noisy-mel` plus `--denoised-mel` pair can instead be provided; both must have shape 128-by-259. The inference script outputs the raw scores, thresholds, branch alarms and `normal`/`anomaly`/`review`. No clean reference recording or true condition label is supplied to inference. This is a research prototype, not a machine-safety system.

## Current seed-42 IDMT result

With 24 steps and the mel cosine detector, raw-only missed 19/57 broken mixtures and had 5/102 false alarms. FlowSE-only missed 0 and had 14 false alarms. Equal-score fusion missed 0 and had 6 false alarms without reviews. The agreement rule referred 38/159 mixtures (19 faulty, 19 normal), automatically detected 38/57 faults, missed 0 faults among automatic decisions, and had 0 false alarms; the 19 referred faults were **not automatically detected**. In an offline fixed-16-review comparison, denoised-score uncertainty referred 16 normal mixtures, missed 0 faults and had 0 false alarms; disagreement-priority referred 2 faults and 14 normals, missed 0 faults and had 0 false alarms. Thus the agreement result alone does not show an advantage over a simpler matched-budget rule.

For the supervised CNN, the agreement rule referred 72/159 mixtures, including 56/57 faulty mixtures; the remaining fault was missed, and no faults were automatically detected. This is an unusable automatic alarm policy despite zero false alarms, illustrating why review workload matters. The three calibration splits and the 8-step setting change the counts; consult the full results rather than picking the best split. These are not previously unseen test outcomes and not a safety or publication claim.

## Verification

All mixtures and source groups were checked for duplicates or overlap; the pair-id grouping was cross-checked against the saved original source paths, and noise-source paths do not overlap across train/validation/test. Saved inference decisions matched cached evaluation for two examples from each condition for both detectors. A synthetic accounting check verified reviewed faults do not count as missed or detected. Slurm job 54945 checked the full WAV→FlowSE→detector→agreement decision for one IDMT test input per detector against cached outputs. These are smoke checks, not external validation.

In the seed-42 mel 1-NN result, all 19 reviewed fault mixtures were scored **normal on noisy input and anomalous after FlowSE**. They are not examples where FlowSE visibly removed an existing raw alarm. Likewise, the supervised CNN's 56 reviewed fault mixtures were raw-normal/FlowSE-anomalous under its saturated raw threshold. Thus these particular disagreements do not demonstrate detection of fault evidence removed by denoising; the detector and thresholds also influence which direction of disagreement appears.
