# IDMT anomaly detection with ASDKit raw_spec

The public [ASDKit repository](https://github.com/TakuyaFujimura/dcase-asd-toolkit)
is cloned in `dcase-asd-toolkit/` at commit `7601d673ef2ed5a2424965cac755365cf7112c5f`.
The accompanying [ASDKit paper](https://arxiv.org/abs/2507.10264) describes a
toolkit of multiple methods, not one frozen detector. This pilot uses its
**`raw_spec`** recipe: a fixed spectrogram frontend and a normal-reference
k-nearest-neighbor score. No neural network weights are downloaded, trained,
or fine-tuned. The alternative `raw_beats` recipe does use frozen pretrained
BEATs weights, but requires a separate checkpoint and a compatible Python
environment; it is **not** the method reported here.

`run_raw_spec_idmt.py` loads ASDKit's original STFT class directly from the
clone. It adapts IDMT file paths and labels, then implements ASDKit's
`time_mean` pooling and cosine 1-nearest-neighbor distance formula because
ASDKit's DCASE-specific runner expects its own directory layout and Python
3.10+, while the existing PF environment uses Python 3.8. The upstream clone
is unchanged. This is an **IDMT adaptation of the raw_spec recipe**, not an
official DCASE challenge score.

## Current definition: good + heavy load are normal

`broken` is the only anomaly label. The frozen PF checkpoint denoised **219
good** and **234 heavy-load** existing training mixtures from **161 distinct
source clips**. ASDKit raw_spec built its normal kNN reference from these 453
waveforms. All 159 held-out mixtures remain evaluation data: 48 good and 54
heavy load are normal, while 57 broken are anomalous. The same groups and
feature settings are used for the clean and noisy controls. No new noise was
mixed, and no ASD frontend was trained. GPU job 50954 exported the additional
heavy-load references and completed the scoring.

| Input | Normal (good + heavy load) vs broken AUROC | Good vs broken AUROC | Heavy load vs broken AUROC |
| --- | ---: | ---: | ---: |
| Clean control | 1.0000 | 1.0000 | 1.0000 |
| Noisy mixtures | 0.9527 | 0.9463 | 0.9584 |
| PF reconstructed waveforms | 1.0000 | 1.0000 | 1.0000 |

The first metric is the main result. The other columns show each normal
operating state separately using the **same combined normal reference set**.
AUROC describes ranking across possible score thresholds; it is not
classification accuracy. For an explicit accuracy measurement, we exported
the existing **101 normal validation mixtures** (good or heavy load, from 35
source clips) through the same frozen PF checkpoint. Separately for clean,
noisy and PF inputs, the anomaly cutoff was the **95th percentile of the
normal validation scores** (using the higher observed quantile). A test score
strictly above that cutoff was classified as broken. This nominal 5% normal
validation false-alarm setting is our choice, not an ASDKit-prescribed
threshold; no test label was used to choose it.

| Test input | Accuracy | Correct / 159 | Broken detected / 57 | Normal correctly accepted / 102 | False alarms | Missed broken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean control | 87.42% | 139 | 57 | 82 | 20 | 0 |
| Noisy mixtures | 83.02% | 132 | 34 | 98 | 4 | 23 |
| PF reconstructed waveforms | 98.74% | 157 | 57 | 100 | 2 | 0 |

All rows evaluate the **same 159 held-out mixtures** (102 normal, 57 broken)
against the same type of train-split normal reference. The threshold is
calibrated separately for each input type, using disjoint validation sources.
This operating-point result shows a large improvement over noisy input on
these mixtures, but the split does not establish independence across physical
machines or recording sessions. Three mixtures per source share a clean clip.
The threshold results, predictions and calibration scores are in
`results/raw_spec_idmt_broken_only_thresholded/`. GPU job 50959 completed the
validation PF export; the cached predictions are in `pf_validation_normals/`.
To repeat export and scoring, run `sbatch export_pf_validation_normals_gpu.slurm`
from this folder. To re-score cached data alone, run
`python run_thresholded_idmt.py` in the `pyramid` environment.

When anomaly scores are averaged over each source clip's noise variants
before evaluation, noisy and PF inputs both reach **source-level AUROC
1.0000**. The mixture-level gain therefore should not be described as a
demonstrated gain across independent sources or machines. The clean control
also saturates at 1.0000, showing how separable these IDMT states are.

Results are in `results/raw_spec_idmt_broken_only/`, including `summary.csv`,
`summary_by_source.csv`, per-pair scores, split manifest and provenance.
`pf_train_normals/` and `pf_train_heavyload/` contain the frozen-PF normal
reference exports. To repeat the additional heavy-load export and scoring,
submit from this folder:

```bash
sbatch export_pf_heavyload_gpu.slurm
```

The new script resumes matching cached predictions. An ASDKit re-score alone
can be run with `python run_broken_only_idmt.py` in the `pyramid` environment.

## Previous definition: only good was normal

The frozen PF checkpoint denoises **219 existing normal training mixtures**
from **73 original good-condition source clips**. The existing 159 held-out PF
test waveforms are reserved for evaluation: 48 good, 57 broken, and 54
heavy-load mixtures. This uses the original paired split and generates no new
noise. Job 50950 completed the export and anomaly evaluation. The cached
normal-reference waveforms and manifest are in `pf_train_normals/`; detailed
scores are in `results/raw_spec_idmt_train_reference_seed42/`.

| Input to ASDKit raw_spec | Good vs broken AUROC | Good vs heavy-load AUROC | Good vs both AUROC |
| --- | ---: | ---: | ---: |
| Clean control | 1.0000 | 1.0000 | 1.0000 |
| Noisy mixtures | 0.9682 | 0.9626 | 0.9655 |
| PF reconstructed waveforms | 1.0000 | 0.9992 | 0.9996 |

When the three noise variants of each evaluation source clip are averaged
first, **both noisy and PF inputs score AUROC 1.0000** for all three
comparisons. Thus PF improves the mixture-level number here, but this
experiment does not demonstrate a source-level anomaly-detection gain. The
clean control also reaches 1.0000, indicating that this particular condition
split is already easy. Heavy load should be reported as an operating-state
shift, not automatically as a fault.

To reproduce the main experiment, submit the GPU job from this folder:

```bash
sbatch export_pf_train_normals_gpu.slurm
```

The exporter resumes matching saved predictions and produces a manifest when
all 219 normal mixtures are complete. The Slurm script then runs the CPU
`raw_spec` adapter using `--reference-manifest pf_train_normals/manifest.csv`.
The model weights remain frozen throughout; only the normal kNN reference
index is built. No network training occurs in the ASDKit step.

## Earlier pilot: split the available test normals

- Use the **existing** 159 IDMT–DataSEC test mixtures and PF reconstructed
  waveform files from `../imcra-issa/pf_waveform_snr/`. The reconstruction is
  inverse Mel with noisy STFT phase. There is no new mixing or PF inference.
- The 48 good-condition mixtures come from 16 original good source clips, each
  represented at three noise levels. A deterministic seed-42 hash assigns
  **8 entire good source clips (24 mixtures)** to the normal reference set and
  **8 disjoint good source clips (24 mixtures)** to evaluation. All 57 broken
  and 54 heavy-load mixtures are evaluation items. No anomalous example enters
  the reference set. `results/raw_spec_idmt_seed42/split_manifest.csv` records
  every assignment.
- Resample each 44.1-kHz waveform to 16 kHz for ASDKit's raw-spectrogram
  frontend. Use its 1024-point FFT, 512 hop, 128 Mel bands, magnitude power=1,
  0–8 kHz range and time-mean pooling. The backend L2-normalizes the features
  and assigns half the Euclidean distance to the nearest normal reference.
  These follow the cloned `raw_spec` and `Knn` source settings.
- Score the **same split** for clean, noisy and PF-reconstructed waveforms.
  Report AUROC separately for `broken` and `heavyload`; the latter is an
  operating-state shift, not a confirmed mechanical fault. The combined AUROC
  is a convenience summary. AUROC uses only evaluation normals and anomalies;
  no threshold is selected on test labels.

Run from the repository root in the existing `pyramid` environment:

```bash
python machinery_denoising_experiments/annomaly_detection_dcase_asd_toolkit/run_raw_spec_idmt.py --check
python machinery_denoising_experiments/annomaly_detection_dcase_asd_toolkit/run_raw_spec_idmt.py
```

## Seed-42 pilot results

| Input to ASDKit raw_spec | Good vs broken AUROC | Good vs heavy-load AUROC | Good vs both AUROC |
| --- | ---: | ---: | ---: |
| Clean control | 1.000 | 1.000 | 1.000 |
| Noisy mixtures | 0.905 | 0.917 | 0.911 |
| PF reconstructed waveforms | 1.000 | 1.000 | 1.000 |

At the **source-clip level**, scores are averaged over each clip's noise
variants before AUROC: noisy gives 1.000/0.994/0.997 for broken/heavy-load/
both, while PF gives 1.000 for all three. This shows that the apparent
mixture-level PF gain is smaller when correlated variants are grouped. The
result is exploratory: the normal reference set itself comes from held-out PF
test clips because PF-denoised training normals have not yet been exported.
The 16 normal sources, the anomaly sources, and the previous PF training split
do not establish independence across physical machines or recording sessions.
The clean-control result also shows these operating states are easy to separate
on this particular dataset. More seeds and genuinely independent naturally
noisy machines would be needed for a paper-level anomaly-detection claim.

Outputs: `per_pair_scores.csv`, `summary.csv`, `summary_by_source.csv`,
`split_manifest.csv` and `config.json` under `results/raw_spec_idmt_seed42/`.
