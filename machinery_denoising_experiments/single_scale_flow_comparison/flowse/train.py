"""Train the official FlowSE architecture on the same stored IDMT pairs."""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from flowse_idmt import HERE, MelPairs, as_flowse_input, build_model, no_transcript


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=7.5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=22)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--max-train", type=int, default=0, help="Smoke test limit; zero uses all 711")
    parser.add_argument("--max-val", type=int, default=0, help="Smoke test limit; zero uses all 158")
    parser.add_argument("--output-dir", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--max-runtime-seconds", type=int, default=0, help="Stop training cleanly before the Slurm wall-time limit")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Submit this training job to a GPU node")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    train_set = MelPairs("train")
    val_set = MelPairs("validation")
    if args.max_train:
        train_set = torch.utils.data.Subset(train_set, range(min(args.max_train, len(train_set))))
    if args.max_val:
        val_set = torch.utils.data.Subset(val_set, range(min(args.max_val, len(val_set))))
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    print(f"FlowSE architecture, initialized from scratch: 128 Mel bins, 44.1 kHz", flush=True)
    print(f"Train={len(train_set)} validation={len(val_set)} test=untouched", flush=True)

    model = build_model(args.dim, args.depth, args.heads, checkpoint_activations=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    stale = 0
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()

    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        time_limited = False
        for index, batch in enumerate(train_loader):
            noisy = as_flowse_input(batch["noisy"], device)
            clean = as_flowse_input(batch["clean"], device)
            text = no_transcript(noisy.shape[0], device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _, _ = model(noisy, clean, text)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch={epoch + 1}, item={index}")
            (loss / 3).backward()
            train_losses.append(float(loss.detach()))
            if (index + 1) % 3 == 0 or index + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (index + 1) % 30 == 0:
                print(f"Epoch {epoch + 1} train {index + 1}/{len(train_loader)} loss={train_losses[-1]:.6f}", flush=True)
            if args.max_runtime_seconds and (index + 1) % 3 == 0 and time.monotonic() - started >= args.max_runtime_seconds:
                time_limited = True
                print(f"Reached training time budget after {index + 1} pairs in epoch {epoch + 1}; validating before exit", flush=True)
                break

        model.eval()
        val_losses = []
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                torch.manual_seed(50000 + index)
                torch.cuda.manual_seed_all(50000 + index)
                noisy = as_flowse_input(batch["noisy"], device)
                clean = as_flowse_input(batch["clean"], device)
                text = no_transcript(noisy.shape[0], device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _, _ = model(noisy, clean, text)
                val_losses.append(float(loss))
        val_loss = sum(val_losses) / len(val_losses)
        print(f"Epoch {epoch + 1}: train_loss={sum(train_losses)/len(train_losses):.6f}, val_loss={val_loss:.6f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "architecture": {"dim": args.dim, "depth": args.depth, "heads": args.heads, "mel_dim": 128},
                "initialization": "random; official 24 kHz/100-Mel speech weights are incompatible",
                "seed": args.seed,
                "train_count": len(train_set),
                "val_count": len(val_set),
                "train_pairs_this_epoch": len(train_losses),
                "time_limited": time_limited,
                "elapsed_training_seconds": time.monotonic() - started,
            }, output_dir / "best.pt")
            print(f"Saved {output_dir / 'best.pt'}", flush=True)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Stopped after {args.patience} epochs without validation improvement", flush=True)
                break
        if time_limited:
            print("Training stopped cleanly at the six-hour job budget", flush=True)
            break


if __name__ == "__main__":
    main()
