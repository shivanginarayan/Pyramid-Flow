# AEGAN-AD on IDMT

This folder contains the authors' [official AEGAN-AD code](https://github.com/jianganbai/AEGAN-AD)
at commit `8b10b1b39b301fc0b44270e1f0b9ab354440e5f5`. The paper is
*Unsupervised Anomaly Detection and Localization of Machine Audio: A GAN-based
Approach* (Jiang et al., 2023). Unlike the training-free ASDKit raw_spec
experiment, AEGAN-AD **trains a generator and discriminator** on normal
audio. There are no frozen IDMT-specific weights to apply directly.

`run_idmt.py` uses the authors' network classes, WGAN-GP loss, reconstruction
and discriminator-feature-matching losses, 2048-point FFT/512 hop/128 Mel
frontend, and 60 epochs. It trains on the **161 distinct clean normal IDMT
training clips** (good + heavy load) and evaluates the same frozen final-epoch
model on clean, noisy and PF audio. The two score choices are fixed in advance:
the paper's generator reconstruction score `G_x_2_sum` and discriminator
feature `D_knn` score. The 95th-percentile cutoffs come only from normal
validation clips; no broken clip or test label selects the epoch or score.

Necessary IDMT adaptations are explicit in `run_idmt.py`: 3-second 44.1-kHz
clips rather than DCASE recordings; patch stride 16 instead of the authors'
stride 1; batch 64 instead of 512; and the generic electric-engine network
variant because the authors supply no engine-specific configuration. The
authors' DCASE runner selects a scoring metric using labeled test AUC; we do
not reproduce that selection because it would leak IDMT test labels. This
experiment should be described as an **IDMT adaptation of AEGAN-AD**, not an
exact reproduction of its DCASE result.

GPU job 51343 completed 60 epochs and evaluated both prespecified scores.
The frozen final-epoch checkpoint is `aegan_final.pt`; detailed results and
per-pair predictions are in `results/idmt_broken_only/`.

| Score | Test input | AUROC | Accuracy | Broken detected | False alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| Generator reconstruction (`G_x_2_sum`) | Clean | 1.0000 | 96.86% | 57/57 | 5/102 |
| Generator reconstruction (`G_x_2_sum`) | Noisy | 0.4336 | 60.38% | 0/57 | 6/102 |
| Generator reconstruction (`G_x_2_sum`) | PF | 0.9929 | 94.97% | 50/57 | 1/102 |
| Discriminator kNN (`D_knn`) | Clean | 1.0000 | 98.11% | 57/57 | 3/102 |
| Discriminator kNN (`D_knn`) | Noisy | 0.8483 | 74.84% | 22/57 | 5/102 |
| Discriminator kNN (`D_knn`) | PF | 0.9840 | 86.16% | 37/57 | 2/102 |

At the 55-source-clip level, `G_x_2_sum` AUROC is 0.5000 for noisy and
1.0000 for PF; `D_knn` is 0.8816 for noisy and 0.9751 for PF. This supports
a gain on this split, but does not establish generalization to independent
machines or sessions. The clean-trained AEGAN-AD protocol also differs from
the ASDKit/local-density experiments, which build separate normal reference
sets for each input modality, so accuracy values should not be interpreted as
an architecture-only comparison.

To re-evaluate the completed checkpoint, or rerun training if no checkpoint
exists, submit from this folder:

```bash
sbatch run_gpu.slurm
```
