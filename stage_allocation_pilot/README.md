# PF stage allocation pilot

Tests uniform, coarse-emphasized and fine-emphasized spatial-stage inference at calibrated compute budgets. Existing PF model code and checkpoints are used unchanged by this pilot. No training or new downloads required. Novelty is unresolved; this is a small diagnostic study.

- `code/`: calibration/generation, diagnostics, blinded review export, tests and Slurm entrypoint.
- `protocol/`: frozen design, stop/continue criteria and prior work.
- `outputs/`: generated PNG frames and per-video metadata (ignored by git).
- `results/`: timing calibration, hashes, incremental manifest, metrics, report and blinded review.
- `logs/`: Slurm output (ignored by git).

Requires the existing pyramid conda environment, local pretrained PF model and tracking_pilot DAVIS extraction. Data provenance and research-use terms remain in `../tracking_pilot/data/SOURCES.md`. No dataset is redistributed here.

Run from the repository root:
```bash
/Users/920002990/miniconda3/envs/pyramid/bin/python stage_allocation_pilot/code/test_pilot.py
sbatch stage_allocation_pilot/code/run.slurm
```

The job performs three calibration generations then 24 paired videos, followed by metrics and review export. It refuses to overwrite an existing run. A failed generation leaves incremental metadata and completed frames for inspection; create a new experiment folder for a clean rerun. Analysis may be rerun after all 24 videos complete and preserves an existing ratings.csv.

After completion open `results/REPORT.md` and `results/review/index.html`; fill the blinded `results/review/ratings.csv` before opening `results/blind_key.csv`. Then run `python stage_allocation_pilot/code/evaluate_ratings.py` in the pyramid environment to apply the frozen continuation gate. Smoothness/sharpness/motion proxies alone cannot establish quality. Measured runtime may miss the matching tolerance; those results are explicitly flagged. This pilot is not submission-ready evidence.

Job 54819 completed successfully in 35m35s. All 24 videos and automated diagnostics are available. Every alternative comparison met the runtime tolerance. The independent human-rating gate is pending. See `results/ASSISTANT_VISUAL_ASSESSMENT.md` for a separate, nonblind assistant contact-sheet inspection and its limitations.

The offline review page now includes synchronized playback controls, per-video rating fields, browser-local saving where supported, and CSV export. Score all clips and download ratings.csv, then place that file in results/review/ and run the evaluation command above. Do not overwrite human ratings with assistant judgments. To rebuild review artifacts after rerunning analysis, run `code/export_review_sheets.py` and `code/build_rating_form.py` in the pyramid environment.
