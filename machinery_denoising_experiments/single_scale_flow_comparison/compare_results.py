"""Join the original PF and two new models on the same 159 test pair IDs."""

import pandas as pd

from experiment_common import REPO_ROOT, RESULTS_DIR, split_rows


def load_results():
    sources = {
        "three_stage_pf": (
            REPO_ROOT / "eval_idmt_directmel/test_results.csv",
            {"baseline_mse": "noisy_mse", "predicted_mse": "denoised_mse"},
        ),
        "single_scale_pf": (
            RESULTS_DIR / "single_scale_pf/steps_24/per_sample.csv",
            {},
        ),
        "flowse_idmt_adapted": (
            RESULTS_DIR / "flowse/steps_24/per_sample.csv",
            {},
        ),
    }
    return {name: pd.read_csv(path).rename(columns=rename) for name, (path, rename) in sources.items()}


def main():
    expected = set(split_rows("test")["pair_id"].astype(int))
    if len(expected) != 159:
        raise RuntimeError(f"Unexpected test set size: {len(expected)}")
    results = load_results()
    table = []
    all_pairs = []
    for method, frame in results.items():
        frame = frame[["pair_id", "noisy_mse", "denoised_mse"]].copy()
        ids = frame["pair_id"].astype(int)
        if ids.duplicated().any() or set(ids) != expected:
            raise RuntimeError(f"{method} does not contain each of the 159 held-out test pairs exactly once")
        frame["method"] = method
        all_pairs.append(frame)
        noisy = frame["noisy_mse"].mean()
        denoised = frame["denoised_mse"].mean()
        table.append({
            "method": method,
            "n": len(frame),
            "noisy_mse": noisy,
            "denoised_mse": denoised,
            "error_reduction_pct": 100 * (1 - denoised / noisy),
            "samples_improved": int((frame["denoised_mse"] < frame["noisy_mse"]).sum()),
        })
    if max(row["noisy_mse"] for row in table) - min(row["noisy_mse"] for row in table) > 1e-4:
        raise RuntimeError("Noisy-input MSE differs across methods; check preprocessing and pair alignment")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(all_pairs).to_csv(RESULTS_DIR / "comparison_per_sample.csv", index=False)
    summary = pd.DataFrame(table)
    summary.to_csv(RESULTS_DIR / "comparison_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
