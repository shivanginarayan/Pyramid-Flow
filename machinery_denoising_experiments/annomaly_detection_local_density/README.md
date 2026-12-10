# Local-density anomaly-score normalization on IDMT

This folder contains the authors' [official implementation](https://github.com/merlresearch/anomaly-score-normalization)
at commit `b9998bd73d3ab376eb373f4ce79876eb4f586986`, and our separate
`run_idmt.py` adapter. The paper is *Local Density-Based Anomaly Score
Normalization for Domain Generalization* (Wilkinghoff et al., 2025).

This is **score normalization applied to the existing ASDKit raw_spec
embeddings**, not a third independently trained anomaly detector. We use the
authors' published `ratio` formula with `K=1`: each test-to-reference cosine
distance is divided by that reference's nearest-other-reference distance,
then the minimum is taken. Their default configuration specifies `ratio` and
`norm_param: 1`. We also report the raw 1-NN cosine-distance control.

We reuse the exact IDMT split from `../annomaly_detection_dcase_asd_toolkit/`:
453 normal train mixtures (good + heavy load), 101 normal validation mixtures,
and 159 test mixtures (102 normal, 57 broken). The clean-control train rows
contain three identical copies of each source waveform, so that control uses
161 distinct source waveforms as references; otherwise the local-density
denominator is zero. No anomaly label enters reference construction or
threshold selection. A 95th-percentile normal-validation cutoff is used for
accuracy, matching the ASDKit operating point.

| Input | Score | AUROC | Accuracy | Broken detected | False alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| Noisy | Raw cosine 1-NN | 0.9527 | 83.02% | 34/57 | 4/102 |
| Noisy | Local-density ratio, K=1 | 0.9572 | 85.53% | 39/57 | 5/102 |
| PF | Raw cosine 1-NN | 1.0000 | 98.74% | 57/57 | 2/102 |
| PF | Local-density ratio, K=1 | 1.0000 | 98.11% | 57/57 | 3/102 |

The paper studies multiple machine domains, including domain shift. IDMT has
no corresponding source/target-domain labels here, so this result only tests
the normalization formula on our single IDMT protocol. It must not be
presented as a reproduction of the paper's domain-generalization benchmark.
At the 55-source-clip level, noisy and PF both attain AUROC 1.0000 with or
without the normalization, so the mixture-level improvement is narrow.
See `results/idmt_broken_only/` for per-pair predictions and full metrics.

Run in the existing `pyramid` environment:

```bash
python run_idmt.py
```
