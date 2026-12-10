# One noisy variant per source: three-seed comparison

This folder contains independent CNN training and evaluation runs for seeds
7, 42, and 123. Each seed selects one existing -6, 0, or +6 dB IDMT +
DataSEC mixture per original IDMT source, once before training: 248 training
sources and 54 validation sources. The same architecture, log-Mel frontend,
normalization, 50-epoch limit, patience 8, batch size 16, and learning rate
0.001 are used for each run. The 55 original test sources are held out, and
every classifier is evaluated against the same 159 PF-compatible test pair
IDs. No new audio is mixed.

From this folder, run `sbatch run_seeds.slurm`. Slurm creates one GPU array
task per seed. Logs are `seed_<SEED>_job_<ARRAY_JOB_ID>.out/.err`, and each
task writes its own `seed_<SEED>_job_<TASK_JOB_ID>/` directory containing the
chosen pairs, training history, checkpoint, and `all_existing_methods`
evaluation. Once all three evaluation directories are complete, run
`python summarize.py` here. This writes `per_seed.csv` and `aggregate.csv`
and checks that each run has the expected source counts, methods, and test
pair identities.

`aggregate.csv` gives mean and sample standard deviation across the three
seeds, plus the previously completed 711-noisy-pair classifier as a reference.
The three seeds change both which SNR variant is selected and CNN
initialization/training order. Therefore this is overall seed sensitivity,
not a clean isolation of SNR selection alone. Three runs also cannot establish
a reliable confidence interval for generalization to other engines or sessions.
