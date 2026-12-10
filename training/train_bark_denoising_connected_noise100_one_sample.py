# ============================================================
# Bark denoising PF training
#
# Task:
# noisy bark mel-VAE timechunk latent -> clean bark mel-VAE timechunk latent
# ============================================================

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from torch.optim import AdamW

from audio_denoising_dataset import BarkDenoisingDataset
from pyramid_dit import PyramidDiTForAudioGeneration
from trainer_misc import init_distributed_mode, init_sequence_parallel_group


SMOKE_TEST = False
SMOKE_TEST_SIZE = (32, 48)

NUM_EPOCHS = 300
LR = 1e-5
SAVE_EVERY_STEPS = 100

# CHECKPOINT_DIR = repo_root / "audio_checkpoints_bark_denoising_connected_one_sample"
# RESUME_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"
# CHECKPOINT_DIR = repo_root / "audio_checkpoints_bark_denoising_connected_one_sample"
# RESUME_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"
CHECKPOINT_DIR = repo_root / "audio_checkpoints_bark_denoising_connected_noise100_one_sample"
RESUME_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"

# JSONL_PATH = repo_root / "finetune_data/bark/debug/bark_denoising_connected_one_sample.jsonl"
JSONL_PATH = repo_root / "finetune_data/bark/debug/bark_denoising_connected_noise100_one_sample.jsonl"


def collate_fn(batch):
    clean_packed_audio = torch.cat(
        [item["clean_packed_audio"] for item in batch],
        dim=0,
    )
    noisy_packed_audio = torch.cat(
        [item["noisy_packed_audio"] for item in batch],
        dim=0,
    )
    packed_audio_mask = torch.cat(
        [item["packed_audio_mask"] for item in batch],
        dim=0,
    )
    text = [item["text"] for item in batch]
    sample_ids = [item["sample_id"] for item in batch]

    return {
        "clean_packed_audio": clean_packed_audio,
        "noisy_packed_audio": noisy_packed_audio,
        "packed_audio_mask": packed_audio_mask,
        "text": text,
        "sample_id": sample_ids,
    }


def main():
    class Args:
        pass

    args = Args()
    args.rank = 0
    args.world_size = 1
    args.gpu = 0
    args.dist_url = "env://"
    args.dist_backend = "nccl"
    args.distributed = False
    args.use_sequence_parallel = False
    args.sp_group_size = 1
    args.sp_proc_num = -1

    init_distributed_mode(args, init_pytorch_ddp=True)

    if args.world_size > 1:
        args.use_sequence_parallel = True
        args.sp_group_size = args.world_size
        init_sequence_parallel_group(args)
        print(f"[INFO] Sequence parallel enabled with size {args.sp_group_size}")

    accelerator = Accelerator(mixed_precision="bf16")

    dataset = BarkDenoisingDataset(
        str(JSONL_PATH),
        smoke_test_downsample=SMOKE_TEST,
        smoke_test_size=SMOKE_TEST_SIZE,
    )

    if SMOKE_TEST:
        print("\n[INFO] Running denoising in SMOKE TEST mode")
        batch_size = 1
        sample_ratios = [1]
        stages = [1]
        model_dtype = "bf16"
    else:
        print("\n[INFO] Running denoising in FULL mode")
        # Must be divisible by sum(sample_ratios)=3
        batch_size = 3
        sample_ratios = [1, 1, 1]
        stages = [1, 2, 4]
        model_dtype = "bf16"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    print(
        f"[INFO] Dataset size: {len(dataset)}, "
        f"batch size: {batch_size}, "
        f"loader batches per epoch: {len(loader)}",
        flush=True,
    )

    if len(loader) == 0:
        raise RuntimeError(
            "DataLoader has zero batches. "
            "Check dataset size, batch_size, and drop_last."
        )

    model = PyramidDiTForAudioGeneration(
        model_path=str(repo_root / "pyramid_flow_model"),
        model_dtype=model_dtype,
        model_name="pyramid_flux",
        use_gradient_checkpointing=True,
        load_text_encoder=True,
        use_video_encoder=False,
        use_temporal_causal=True,
        sample_ratios=sample_ratios,
        stages=stages,
    )

    model.dit.train()

    optimizer = AdamW(
        model.dit.parameters(),
        lr=LR,
        weight_decay=1e-2,
    )

    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")

    model.dit.to(device)

    if model.text_encoder is not None:
        model.text_encoder.to(device)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0

    if RESUME_CHECKPOINT.exists():
        ckpt = torch.load(RESUME_CHECKPOINT, map_location="cpu")
        model.dit.load_state_dict(ckpt["dit"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        print(
            f"[INFO] Resumed from {RESUME_CHECKPOINT} "
            f"at epoch={start_epoch}, step={global_step}"
        )

    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\n[INFO] Starting epoch {epoch + 1}/{NUM_EPOCHS}", flush=True)

        for batch in loader:
            clean_packed_audio = batch["clean_packed_audio"].to(device)
            noisy_packed_audio = batch["noisy_packed_audio"].to(device)
            packed_audio_mask = batch["packed_audio_mask"].to(device)
            text = batch["text"]

            optimizer.zero_grad(set_to_none=True)

            # Deterministic diagnostic:
            # use the same timesteps and stochastic choices
            # on every optimizer step.
            torch.manual_seed(12345 + global_step)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(12345 + global_step)

            loss, log = model(
                packed_audio=clean_packed_audio,
                noisy_packed_audio=noisy_packed_audio,
                text=text,
                packed_audio_mask=packed_audio_mask,
                use_temporal_pyramid=False,
                accelerator=accelerator,
            )

            if not torch.isfinite(loss):
                print(
                    f"[WARN] Non-finite loss at step={global_step + 1}: "
                    f"{loss.item()}. Skipping update."
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.dit.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1

            print(
                f"[DENOISE TRAIN] epoch={epoch + 1} step={global_step} "
                f"loss={loss.item():.6f} "
                f"grad_norm={float(grad_norm):.6f} "
                f"samples={batch['sample_id']}",
                flush=True,
            )

            checkpoint = {
                "dit": model.dit.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
            }

            if global_step % SAVE_EVERY_STEPS == 0:
                ckpt_path = CHECKPOINT_DIR / f"step_{global_step}.pt"
                torch.save(checkpoint, ckpt_path)
                torch.save(checkpoint, RESUME_CHECKPOINT)
                print(f"[INFO] Saved checkpoint: {ckpt_path}", flush=True)

    final_checkpoint = {
        "dit": model.dit.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": NUM_EPOCHS - 1,
        "global_step": global_step,
    }

    torch.save(final_checkpoint, RESUME_CHECKPOINT)
    print(f"[INFO] Saved final latest checkpoint: {RESUME_CHECKPOINT}", flush=True)
    print("[INFO] Denoising training complete.", flush=True)


if __name__ == "__main__":
    main()
