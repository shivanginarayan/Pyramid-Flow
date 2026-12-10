"""Collect both trained models' adaptive-budget results in the parent folder."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent / "results"
frames = []
for model in ("single_scale_pf", "flowse"):
    frame = pd.read_csv(ROOT / model / "summary.csv")
    frame.insert(0, "model", model)
    frames.append(frame)
combined = pd.concat(frames, ignore_index=True)
combined.to_csv(ROOT / "comparison_summary.csv", index=False)
print(combined.to_string(index=False))
