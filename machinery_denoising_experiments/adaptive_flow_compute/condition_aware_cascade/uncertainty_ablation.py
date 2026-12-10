"""Fixed-8 uncertainty control using the same calibration partitions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from uncertainty import (OUT, CLASSES, dataset, decide, probabilities,
                         load_classifier, rescale, summarize)


def main():
    torch.set_num_threads(4)
    existing = json.loads((OUT / "policy.json").read_text())
    roles = pd.read_csv(OUT / "validation_roles.csv").set_index("pair_id")
    ids, states, groups = dataset("validation")
    if set(ids) != set(roles.index):
        raise ValueError("Calibration roles and manifest differ")
    split_roles = roles.loc[ids, "role"].to_numpy()
    temps = split_roles == "temperature_fit"
    cal = split_roles == "conformal_calibration"
    if set(groups[temps]) & set(groups[cal]):
        raise ValueError("Temperature and calibration sources overlap")
    net = load_classifier()
    p = probabilities("validation", ids, net)[:, 1]
    true = np.array([CLASSES.index(s) for s in states])
    def nll(log_t):
        scaled = rescale(p[temps], np.exp(log_t))
        return float(-np.log(np.maximum(scaled[np.arange(temps.sum()), true[temps]], 1e-15)).mean())
    fit = minimize_scalar(nll, bounds=(-3, 4), method="bounded")
    if not fit.success:
        raise RuntimeError("Temperature fit failed")
    temperature = float(np.exp(fit.x))
    scaled = rescale(p[cal], temperature)
    score = 1 - scaled[np.arange(cal.sum()), true[cal]]
    cal_groups = groups[cal]
    grouped = np.array([score[cal_groups == g].max() for g in np.unique(cal_groups)])
    rank = int(np.ceil((len(grouped) + 1) * (1 - existing["alpha"])))
    q = float(np.sort(grouped)[rank-1]) if rank <= len(grouped) else 1.0
    test_ids, test_states, test_groups = dataset("test")
    test_p = probabilities("test", test_ids, net)[:, 1]
    labels, sets, scaled = decide(test_p, temperature, q)
    result = summarize("fixed_8_calibrated_uncertainty", test_states, labels, sets, test_groups)
    prior = pd.read_csv(OUT / "exploratory_test_summary.csv")
    pd.concat([prior, pd.DataFrame([result])], ignore_index=True).to_csv(OUT / "ablation_test_summary.csv", index=False)
    pd.DataFrame(dict(pair_id=test_ids, source_id=test_groups, state=test_states, prediction=labels,
        prediction_set=["|".join(np.asarray(CLASSES)[mask]) for mask in sets],
        set_size=sets.sum(axis=1), calibrated_confidence=scaled.max(axis=1))).to_csv(
            OUT / "fixed8_test_decisions.csv", index=False)
    (OUT / "fixed8_policy.json").write_text(json.dumps(dict(alpha=existing["alpha"], temperature=temperature,
        nonconformity_quantile=q, calibration_sources=len(grouped), quantile_rank=rank,
        caveat="exploratory; shared prior validation, same machine and source recordings"), indent=2) + "\n")
    print(pd.DataFrame([result]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
