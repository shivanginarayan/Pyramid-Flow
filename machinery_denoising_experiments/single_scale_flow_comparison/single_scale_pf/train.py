"""Fine-tune the ORIGINAL PF DiT on one full-resolution noisy-to-clean flow."""

import argparse
import sys
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment_common import EXPERIMENT_DIR, MelPairs, REPO_ROOT, pack, pack_mask  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))
from pyramid_dit import PyramidDiTForAudioGeneration  # noqa: E402


def make_model(gradient_checkpointing):
    snapshot = HERE / "original_pf_snapshot"
    if not (snapshot / "diffusion_transformer_768p/diffusion_pytorch_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing original PF weight copy in {snapshot}")
    model = PyramidDiTForAudioGeneration(
        model_path=str(snapshot),
        model_dtype="bf16",
        model_name="pyramid_flux",
        use_gradient_checkpointing=gradient_checkpointing,
        load_text_encoder=True,
        use_video_encoder=False,
        use_temporal_causal=True,
        sample_ratios=[1],
        stages=[1],
        stage_range=[0, 1],
    )
    if model.scheduler.start_sigmas[0] != 1.0 or model.scheduler.end_sigmas[0] != 0.0:
        raise RuntimeError("The single flow must cover noisy (sigma=1) to clean (sigma=0)")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=0, help="Smoke test limit; zero uses all 711")
    parser.add_argument("--max-val", type=int, default=0, help="Smoke test limit; zero uses all 158")
    parser.add_argument("--output-dir", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--max-runtime-seconds", type=int, default=0, help="Stop training cleanly before the Slurm wall-time limit")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Submit this training job to a GPU node")
    if args.epochs < 1:
        raise ValueError("epochs must be positive")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    accelerator = Accelerator(mixed_precision="bf16")
    train_set = MelPairs("train")
    val_set = MelPairs("validation")
    if args.max_train:
        train_set = torch.utils.data.Subset(train_set, range(min(args.max_train, len(train_set))))
    if args.max_val:
        val_set = torch.utils.data.Subset(val_set, range(min(args.max_val, len(val_set))))
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    print(f"Original PF snapshot: {HERE / 'original_pf_snapshot'}", flush=True)
    print(f"Train={len(train_set)} validation={len(val_set)} test=untouched", flush=True)

    model = make_model(gradient_checkpointing=True)
    model.dit.to(accelerator.device)
    model.text_encoder.to(accelerator.device)
    model.text_encoder.eval()
    for parameter in model.text_encoder.parameters():
        parameter.requires_grad_(False)
    optimizer = AdamW(model.dit.parameters(), lr=args.lr, weight_decay=1e-2)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()

    for epoch in range(args.epochs):
        model.dit.train()
        train_losses = []
        time_limited = False
        for index, batch in enumerate(train_loader):
            clean = pack(batch["clean"].to(accelerator.device))
            noisy = pack(batch["noisy"].to(accelerator.device))
            mask = pack_mask(clean.shape[0], accelerator.device)
            loss, _ = model(
                packed_audio=clean,
                noisy_packed_audio=noisy,
                text=["machinery audio"],
                packed_audio_mask=mask,
                use_temporal_pyramid=False,
                accelerator=accelerator,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch={epoch + 1}, item={index}")
            accelerator.backward(loss / 3)
            train_losses.append(float(loss.detach()))
            if (index + 1) % 3 == 0 or index + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.dit.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (index + 1) % 30 == 0:
                print(f"Epoch {epoch + 1} train {index + 1}/{len(train_loader)} loss={train_losses[-1]:.6f}", flush=True)
            if args.max_runtime_seconds and (index + 1) % 3 == 0 and time.monotonic() - started >= args.max_runtime_seconds:
                time_limited = True
                print(f"Reached training time budget after {index + 1} pairs in epoch {epoch + 1}; validating before exit", flush=True)
                break

        model.dit.eval()
        val_losses = []
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                torch.manual_seed(50000 + index)
                torch.cuda.manual_seed_all(50000 + index)
                clean = pack(batch["clean"].to(accelerator.device))
                noisy = pack(batch["noisy"].to(accelerator.device))
                loss, _ = model(
                    packed_audio=clean,
                    noisy_packed_audio=noisy,
                    text=["machinery audio"],
                    packed_audio_mask=pack_mask(1, accelerator.device),
                    use_temporal_pyramid=False,
                    accelerator=accelerator,
                )
                val_losses.append(float(loss))
        val_loss = sum(val_losses) / len(val_losses)
        print(f"Epoch {epoch + 1}: train_loss={sum(train_losses)/len(train_losses):.6f}, val_loss={val_loss:.6f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "dit": model.dit.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "base": "original PF pretrained diffusion_transformer_768p; no IDMT fine-tuned weights",
                "stages": [1],
                "stage_range": [0, 1],
                "seed": args.seed,
                "train_count": len(train_set),
                "val_count": len(val_set),
                "train_pairs_this_epoch": len(train_losses),
                "time_limited": time_limited,
                "elapsed_training_seconds": time.monotonic() - started,
            }, output_dir / "best.pt")
            print(f"Saved {output_dir / 'best.pt'}", flush=True)
        if time_limited:
            print("Training stopped cleanly at the six-hour job budget", flush=True)
            break


if __name__ == "__main__":
    main()
