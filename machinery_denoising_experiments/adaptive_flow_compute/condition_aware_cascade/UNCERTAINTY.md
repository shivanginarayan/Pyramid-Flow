# Calibrated uncertainty with a review outcome

`uncertainty.py` adds a prediction-set layer after a 3/8-step PF cascade. It reports a condition automatically only when the set has one class. Empty and multi-class sets return `uncertain`, with candidate conditions for review. Referral is an unresolved decision, not a correct diagnosis.

The existing validation clips are split into three disjoint sets of original three-second source clips, stratified by condition with seed 42. All SNR variants of a clip stay together. Eighteen clips select the route threshold; eighteen fit a scalar temperature to the final CNN probabilities; eighteen determine a conformal-style threshold. The calibration score for a source is the worst `1 - probability(true_class)` across its noise variants. With alpha 0.10 the finite-sample quantile rank is 18 of 18 sources, making this small-sample rule conservative. The route rule is selected only on its development partition, so it differs from the earlier full-validation cascade. This is a separate experiment, not a replacement for the earlier results.

Temperature scaling follows [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html). Prediction sets use the split-conformal construction described by [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511), with our source-group maximum score. Their coverage theory requires exchangeable calibration/test units and a predictor independent of calibration labels. The base neural checkpoints here were already selected on the full validation set, the test set has informed method development, and the source clips share long recordings and machines. Therefore **we make no formal coverage guarantee or new-machine generalization claim** for these retrospective results.

Run from the repository root in the pyramid environment:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/uncertainty.py
```

Results are in `../results/single_scale_pf/condition_aware_cascade/uncertainty/`:

- `policy.json`: routing threshold, temperature and prediction-set quantile.
- `validation_roles.csv`: every source's role, so reuse across calibration stages can be checked.
- `exploratory_test_decisions.csv`: label, candidate set, confidence and model calls for every test mixture.
- `exploratory_test_summary.csv`: accepted errors, automatic decisions, referrals, and broken outcomes, with denominators.
- `long_recording_split_audit.csv`: original IDMT clean clip split by engine/state and its long recording.

The fitted temperature was approximately 6.00 and the group-score threshold approximately 0.997. The selective layer referred **159/159 test mixtures**. Automatic coverage is 0%, so automatic accuracy is undefined. It did not automatically detect any broken mixtures. The forced-label version of this separately selected cascade had 91.19% accuracy; fixed-eight had 94.97%. These results show that conservative uncertainty handling is feasible, but this setting is not operationally useful on the current data. Increasing alpha after looking at this test would be exploratory tuning; alpha must instead reflect the application and be fixed before final testing.

`infer(noisy, pair_id, model, prompt, classifier, device, policy)` provides the deployment path for one normalized noisy Mel and returns the output Mel, decision, candidate conditions and actual model-call count. Load the original single-scale PF and frozen clean classifier once, and load this experiment's `policy.json`. The API accepts no clean target or true label. The cached study uses the same inference decisions but is not a new measured GPU runtime benchmark for this uncertainty layer.

## Independent-data requirements

The selected IDMT clean set has one long `pure.wav` recording per engine/state. Train, validation and test contain three-second excerpts from those same long recordings. Thus 55 held-out test clips do not represent 55 independent recording sessions or motors, and motor identity is confounded with the condition label. A new random clip split cannot resolve this.

For final validation, obtain multiple independently recorded motors/sessions with repeated normal and fault conditions per motor and explicit machine/session/original-recording identifiers. Keep entire machines/sessions apart for denoiser training, route development, temperature fitting, prediction-set calibration, and final testing as appropriate to the generalization claim. Use paired clean targets if reconstruction quality is measured. Naturally noisy labeled recordings can test diagnosis without paired targets, but cannot provide paired reconstruction MSE. Fix noise types, SNRs, splits, alpha, seeds, comparison budgets and acceptance criteria before accessing final labels. Report the noisy-input baseline, fixed budgets, routing without uncertainty, uncertainty coverage/error tradeoffs, fault recall, referral counts, and measured computation. The existing local files cannot supply this independent-machine test.
