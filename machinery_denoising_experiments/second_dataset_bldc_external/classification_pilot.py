"""Small cross-motor healthy/propeller classification pilot, no test tuning."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2d_cnn_classifier"))
from model import StateCNN  # noqa: E402

OUT = HERE / "classification"
SEEDS = (7, 42, 123)
VAL_SPEEDS = {"1450", "1850"}
CLASSES = ("Healthy", "Propeller")


def make_model():
    model = StateCNN()
    model.head = nn.Linear(64, 2)
    return model


def validation_metrics(net, x, y):
    with torch.inference_mode():
        logits = net(x)
        loss = float(nn.functional.cross_entropy(logits, y))
        pred = logits.argmax(1).numpy()
    return f1_score(y.numpy(), pred, labels=[0, 1], average="macro", zero_division=0), loss


def train():
    m = pd.read_csv(HERE / "manifest.csv", dtype={"speed_label": str})
    # One reference per original recording; +6 dB's stored paired target
    # carries that pair's documented common gain and no added noise.
    m = m[(m.motor == "M1") & m.condition.isin(CLASSES) & (m.snr_db == 6)]
    tr = m[~m.speed_label.isin(VAL_SPEEDS)]
    val = m[m.speed_label.isin(VAL_SPEEDS)]
    if len(tr) != 10 or len(val) != 4 or set(tr.source_id) & set(val.source_id):
        raise ValueError("Unexpected cross-motor training/validation split")
    def stack(rows):
        arr = [torch.load(p, map_location="cpu")["clean"] for p in rows.tensor_path]
        return torch.stack(arr)[:, None], torch.tensor([CLASSES.index(v) for v in rows.condition])
    x, y = stack(tr)
    vx, vy = stack(val)
    OUT.mkdir(exist_ok=True)
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = make_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        best, saved = None, None
        for epoch in range(1, 51):
            model.train()
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            model.eval()
            score, val_loss = validation_metrics(model, vx, vy)
            candidate = (score, -val_loss)
            if best is None or candidate > best:
                best = candidate
                saved = dict(model=copy.deepcopy(model.state_dict()), seed=seed, epoch=epoch,
                             validation_macro_f1=score, validation_loss=val_loss,
                             train_source_ids=tr.source_id.tolist(), validation_source_ids=val.source_id.tolist())
        torch.save(saved, OUT / f"clean_seed_{seed}.pt")
        results.append({k: v for k, v in saved.items() if k != "model"})
        print(f"Seed {seed}: epoch {saved['epoch']}, validation macro-F1 {saved['validation_macro_f1']:.3f}", flush=True)
    (OUT / "training_metadata.json").write_text(json.dumps(results, indent=2) + "\n")


def evaluate():
    m = pd.read_csv(HERE / "manifest.csv", dtype={"speed_label": str})
    m = m[(m.motor == "M2") & m.condition.isin(CLASSES)].reset_index(drop=True)
    if len(m) != 48 or m.source_id.nunique() != 16:
        raise ValueError("Expected 48 mixtures from 16 held-out M2 recordings")
    inputs = {key: [] for key in ("clean", "noisy", "pf_3", "pf_8")}
    for row in m.itertuples(index=False):
        pair = torch.load(row.tensor_path, map_location="cpu")
        inputs["clean"].append(pair["clean"])
        inputs["noisy"].append(pair["noisy"])
        for budget in (3, 8):
            p = HERE / f"results/predictions/steps_{budget}/{row.pair_id:04d}.npy"
            arr = np.load(p)
            if arr.shape != (128, 259) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid PF output {p}")
            inputs[f"pf_{budget}"].append(torch.from_numpy(arr).float())
    inputs = {key: torch.stack(value)[:, None] for key, value in inputs.items()}
    y = np.array([CLASSES.index(s) for s in m.condition])
    all_predictions, metrics = [], []
    for seed in SEEDS:
        checkpoint = torch.load(OUT / f"clean_seed_{seed}.pt", map_location="cpu")
        if set(checkpoint["train_source_ids"] + checkpoint["validation_source_ids"]) & set(m.source_id):
            raise ValueError("Training and test sources overlap")
        model = make_model().eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        with torch.inference_mode():
            for method, x in inputs.items():
                pred = model(x).argmax(1).numpy()
                metrics.append(dict(seed=seed, input=method, n=len(y), source_recordings=m.source_id.nunique(),
                                    accuracy=accuracy_score(y, pred),
                                    macro_f1=f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0),
                                    fault_recall=recall_score(y, pred, pos_label=1, zero_division=0)))
                all_predictions.extend(dict(seed=seed, input=method, pair_id=int(row.pair_id),
                    source_id=int(row.source_id), true_condition=row.condition, snr_db=int(row.snr_db),
                    prediction=CLASSES[int(p)]) for row, p in zip(m.itertuples(index=False), pred))
    frame = pd.DataFrame(metrics)
    frame.to_csv(OUT / "test_summary.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(OUT / "test_predictions.csv", index=False)
    print(frame.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train() if args.action == "train" else evaluate()


if __name__ == "__main__":
    main()
