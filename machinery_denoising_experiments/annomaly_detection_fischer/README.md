# Frozen FISHER representations on IDMT

This folder contains the authors' [FISHER code](https://github.com/jianganbai/FISHER)
at commit `60dd0c8392b06a1e5ce337a92eb6785070fc1e06` and their released
`jiangab/FISHER-tiny-0723` checkpoint. Our `run_idmt.py` follows their
44.1-kHz waveform-to-STFT preprocessing and freezes the model. **FISHER
produces embeddings, not anomaly classifications.** Our declared adaptation
uses cosine 1-nearest-neighbor distance to the 453 normal train mixtures
(good + heavy load), then sets a 95th-percentile cutoff using 101 normal
validation mixtures. It evaluates the same 159 held-out test mixtures as the
ASDKit experiment.

| Input | AUROC | Accuracy | Broken detected | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Clean control | 1.0000 | 58.49% | 57/57 | 66/102 |
| Noisy | 0.8283 | 66.67% | 13/57 | 9/102 |
| PF | 0.3550 | 62.89% | 1/57 | 3/102 |

The PF outcome is **worse than noisy** for this frozen representation and
scoring adapter. It is important to retain this result when comparing
detectors. The FISHER paper does not prescribe this IDMT 1-NN head, so these
are not official FISHER benchmark numbers. Source-clip variants and physical
machine/session independence remain limitations.
When scores are averaged across each source clip's three noise variants,
AUROC is 0.8436 for noisy and 0.3523 for PF; the poor PF ranking is not
caused only by treating correlated variants as separate test items.

Results and per-pair predictions are in `results/idmt_broken_only/`. GPU job
51342 completed the evaluation. Cached embeddings are in `embedding_cache/`.
To repeat it in the `pyramid` environment, submit from this folder:

```bash
sbatch run_gpu.slurm
```
