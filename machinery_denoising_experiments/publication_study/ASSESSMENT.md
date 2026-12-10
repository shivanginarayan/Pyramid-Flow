# Research options and current decision

Status: exploratory, not yet ready for submission. The cross-domain, three-model comparison is complete; a fresh benchmark remains outstanding. This document must be updated after results, not treated as a promise that the results will support a paper.

## Option 1: comparative study of reconstruction and diagnosis

Most promising of the options because it can publish careful evidence even if three-stage PF loses. Existing common-IDMT 24-call MSE: three-stage PF 0.472, single-scale PF 0.414, adapted FlowSE 0.116. IDMT splits share long recordings and confound machine and class. Architecture, initialization and training differ. Existing BLDC and MaFaulDa external studies concern single-scale PF. The new comparison exports all three models on the same external pairs and includes clean/noisy controls, two detector training regimes on MaFaulDa, three classifier seeds, SNR grouping, confusion counts and fixed dual-view averaging. BLDC has one held-out motor; MaFaulDa has one rig. These datasets were previously examined. Add an untouched domain-generalization benchmark with a predeclared split and stronger detector before claiming broad reliability. Equal calls do not establish equal compute. A study may still fail to be sufficiently compelling if results do not replicate or baselines are weak.

## Option 2: noisy/denoised dual-view framework

Past learned feature fusion did not outperform the denoised-only control on IDMT for any tested split seed, and Ottawa transfer was poor with proxy labels. A simple fixed average is now evaluated as an additional baseline. On cached MaFaulDa eight-step results, it is unstable across seeds and detector training mode. In one clean-trained seed the noisy/FlowSE average improves balanced accuracy relative to both single branches, while in other seeds and especially noise-trained detectors it does not consistently improve or has high false-alarm rates. The six classifiers and 48 mixtures are not independent machines. This is insufficient for a framework claim; threshold and fusion weights must not be selected on these test outcomes. Fusion and enhancement plus anomaly detection are established ideas.

## Option 3: adaptive compute and routing

Prior validation-selected budget and condition-aware routing did not consistently improve on fixed-budget controls. On MaFaulDa, prior routing delivered poor fault/false-alarm trade-offs. Conservative conformal-style experiments referred nearly every input and did not meet assumptions for new-machine coverage. Avoid an effectiveness or coverage claim. Any future follow-up needs a genuine held-out calibration set, strong fixed and random compute controls, measured end-to-end latency, and independent evaluation.

## Option 4: fault-guided continuation

Three continuation seeds for each of FlowSE and single-scale PF exist. FlowSE guidance improves the guiding CNN relative to the matched flow-only continuation in the inspected IDMT set, but changes reconstruction and increases average 1-NN false alarms. Its starting checkpoint was already very strong. PF guidance produces a small guiding-CNN change and no improvement in noisy-CNN accuracy or 1-NN classification. Guidance and evaluation share training sources; machine identity is confounded with the target. Ottawa proxy-label transfer failed, and does not isolate denoiser from detector. These results do not establish fault preservation. A meaningful new method would need a separate independent diagnostic evaluator and unseen machine/session tests.

## Literature overlap

Separation plus anomaly detection and detection loss under filtering already appear in Burli et al., DCASE 2025, https://dcase.community/documents/workshop2025/proceedings/DCASE2025Workshop_Burli_4.pdf. Diffusion reconstruction and anomaly filtering are used in ASD-Diffusion, https://arxiv.org/abs/2409.15957. Audio removal for machine anomaly detection is used in https://www.merl.com/publications/docs/TR2026-162.pdf. Thus no blanket first claim is justified. A narrow comparative contribution and reproducible protocol require a renewed comprehensive literature search before submission.

## Decision gate

1. Verify the three-stage sampler against the ten saved IDMT predictions; stop if it fails.
2. Finish all three frozen-model exports on the same external mixtures and inspect every detector, condition, SNR and confusion count, including failures.
3. Add a separate untouched benchmark with a defensible machine/session split and modern, strong detector baselines. Freeze model settings and comparison criteria before final test access.
4. Decide whether the evidence is compelling and the venue appropriate. If not, report the negative outcome rather than claiming a contribution.

## Completed matched external evaluation (2026-11-18)

The eight-step-per-stage pyramid reproduced all ten saved IDMT predictions exactly on the GPU (maximum per-bin difference 0). Slurm job 54788 exported all three methods. The new result tables' MSEs were independently recomputed from saved arrays and targets: all six method/dataset comparisons matched the exporter within 1e-5 for each of 48 test mixtures. MaFaulDa exports also include 36 validation mixtures. Three-stage and single-scale PF are pretrained video checkpoints, while FlowSE is an adapted randomly initialized and IDMT-trained model. This is an exploratory comparison of frozen systems, not an isolated pyramid ablation.

| Dataset | Noisy | Three-stage PF | Single-scale PF | FlowSE |
| --- | ---: | ---: | ---: | ---: |
| BLDC M2 mean normalized Mel MSE | 0.950 | 2.332 | 1.261 | 7.389 |
| MaFaulDa mean normalized Mel MSE | 1.120 | 0.965 | 1.481 | 0.798 |

MaFaulDa three-stage MSE was 0.767/0.967/1.162 at -6/0/+6 dB, versus noisy 2.021/0.958/0.380. These numbers do not establish which aspect of the domain shift caused the errors. The BLDC audio is 16 kHz bandwidth-limited and then resampled to the IDMT frontend's 44.1 kHz; no waveform-quality conclusion follows.

Mean across the three frozen clean-trained classifier seeds on BLDC: noisy balanced accuracy 0.785 with 0.583 fault recall and 0.014 false-alarm rate; three-stage PF 0.590/0.181/0.000; single-scale PF 0.528/0.056/0.000; FlowSE 0.500/1.000/1.000. On MaFaulDa, the analogous values for noisy were 0.535/1.000/0.931, and for three-stage PF 0.507/0.014/0.000. Thus noisy and enhanced inputs fail in different ways; clean-trained models also perform poorly on clean references. These are means over training seeds, not independent machines. Noise-trained MaFaulDa results differ and are in the full table; no reliable detector emerges. Simple normal-reference cosine 1-NN is also weak on MaFaulDa, and its reference/test representation mismatch must be acknowledged. Fixed 50/50 score averages vary substantially by seed and detector training; they cannot be claimed as a reliable solution.

The comparison remains the best candidate direction, **not submission-ready**: one held-out BLDC motor, one MaFaulDa rig, tiny and previously inspected tests, limited detectors, synthetic noise, confounded splits and unequal model training. A stronger, predeclared external evaluation is necessary before considering an empirical paper. The repository has the fan portion of DCASE 2026 Task 2, but one machine type alone cannot substantiate multi-machine claims; inspect data and licensing/split semantics before selecting an independent benchmark.

## Four-machine DCASE external evaluation

The previously planned DCASE 2025 development evaluation was completed with three-stage PF, single-scale PF, FlowSE, matched normal references, two unsupervised diagnostic controls, fixed dual-view averages and a separate pretrained BEATs waveform baseline. The predeclared gate was not met by any enhanced or fusion branch under either matched-feature detector. Full figures, reproducibility checks and limitations are in `dcase2025/RESULTS.md`. This weakens the case for an immediate positive framework paper. A negative comparative paper remains possible but is not yet recommended as submission-ready because diagnostic controls are weak on several domains, evaluation is restricted to three-second crops and four public machine types, and physical-machine independence is not established.
