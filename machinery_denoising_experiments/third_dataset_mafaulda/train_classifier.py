"""Train clean- and noise-trained binary classifiers on development speeds."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2d_cnn_classifier"))
from model import StateCNN  # noqa: E402

LABELS = ("normal", "misalignment")
SEEDS = (7, 42, 123)


def model_factory():
    model = StateCNN()
    model.head = nn.Linear(64, 2)
    return model


def tensors(frame, mode):
    if mode == "clean":
        frame = frame[frame.snr_db == 6]
    values = [torch.load(path, map_location="cpu")[mode] for path in frame.tensor_path]
    if not values:
        raise ValueError("Empty classifier split")
    x = torch.stack(values)[:, None]
    y = torch.tensor([LABELS.index(value) for value in frame.condition], dtype=torch.long)
    return x, y


def main():
    torch.set_num_threads(4)
    manifest = pd.read_csv(HERE / "manifest.csv")
    train = manifest[manifest.role == "train"]
    val = manifest[manifest.role == "validation"]
    if set(train.speed_bin) & set(val.speed_bin):
        raise ValueError("Training and validation speed bands overlap")
    output = HERE / "classifiers"
    output.mkdir(exist_ok=True)
    summary = []
    for mode in ("clean", "noisy"):
        x, y = tensors(train, mode)
        vx, vy = tensors(val, mode)
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = model_factory()
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            best, saved, stale = None, None, 0
            for epoch in range(1, 51):
                net.train()
                for idx in torch.randperm(len(x)).split(16):
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.inference_mode():
                    logits = net(vx)
                    val_loss = float(nn.functional.cross_entropy(logits, vy))
                    pred = logits.argmax(1).numpy()
                score = float(f1_score(vy.numpy(), pred, labels=[0, 1], average="macro", zero_division=0))
                key = (score, -val_loss)
                if best is None or key > best:
                    best, stale = key, 0
                    saved = dict(model=copy.deepcopy(net.state_dict()), seed=seed, training_input=mode,
                                 epoch=epoch, validation_macro_f1=score, validation_loss=val_loss,
                                 train_source_ids=sorted(map(int, train.source_id.unique())),
                                 validation_source_ids=sorted(map(int, val.source_id.unique())))
                else:
                    stale += 1
                    if stale >= 8:
                        break
            torch.save(saved, output / f"{mode}_seed_{seed}.pt")
            summary.append({key: value for key, value in saved.items() if key != "model"})
            print(f"{mode}, seed {seed}: epoch {saved['epoch']}, val macro-F1={saved['validation_macro_f1']:.4f}", flush=True)
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
