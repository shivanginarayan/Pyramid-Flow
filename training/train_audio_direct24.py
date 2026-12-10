# ============================================================
# SMOKE TEST SWITCH
# Set to True for a low-memory end-to-end pipeline check.
# Set to False to restore the original packed-audio resolution
# and full multi-stage configuration for real training.
# ============================================================
SMOKE_TEST = False
SMOKE_TEST_SIZE = (32, 48)

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator

from audio_packed_dataset_direct24 import PackedAudioTextDataset
from pyramid_dit import PyramidDiTForAudioGeneration
from trainer_misc import init_distributed_mode, init_sequence_parallel_group

from torch.optim import AdamW

NUM_EPOCHS = 20
LR = 1e-7
SAVE_EVERY_STEPS = 100
CHECKPOINT_DIR = repo_root / "audio_checkpoints_melvae_timechunk16_qwen"
RESUME_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"


def collate_fn(batch):
    packed_audio = torch.cat([item["packed_audio"] for item in batch], dim=0)
    packed_audio_mask = torch.cat([item["packed_audio_mask"] for item in batch], dim=0)
    text = [item["text"] for item in batch]
    sample_ids = [item["sample_id"] for item in batch]
    return {
        "packed_audio": packed_audio,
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
        
    accelerator = Accelerator(mixed_precision="bf16") #change to bf16 for real training

    dataset = PackedAudioTextDataset(
        str(repo_root / "finetune_data/bark/bark_text_packed_audio_training_melvae_timechunk16.jsonl"),
        smoke_test_downsample=SMOKE_TEST,
        smoke_test_size=SMOKE_TEST_SIZE,
    )

    # NOTE:
    # This is the single control point for smoke-test vs full-scale behavior.
    # - SMOKE_TEST=True  -> downsample packed audio, use one coarse stage, batch size 1
    # - SMOKE_TEST=False -> original packed resolution, full multi-stage setup, batch size 3
    if SMOKE_TEST:
        print("\n[INFO] Running in SMOKE TEST mode (reduced resolution, single stage)")

        # Only 1 sample needed
        batch_size = 1

        # Only coarse stage
        sample_ratios = [1]
        stages = [1]

        # Use smaller dtype for memory
        model_dtype = "bf16"

    else:
        print("\n[INFO] Running in FULL mode (multi-stage, full resolution)")

        # Must be divisible by len(sample_ratios)=3
        batch_size = 3 # change to 3 for real training

        # Full pyramid
        sample_ratios = [1,1,1] # change to [1, 1, 1] for real training
        stages = [1,2,4] # change to [1, 2, 4] for real training

        # Restore the original multi-stage PF setup for real training / quality experiments.
        # This requires substantially more GPU memory than smoke-test mode.

        # Smoke test uses a reduced stage setup and, through the dataset flag, a smaller
        # packed-audio spatial size. Flip SMOKE_TEST above to switch back to full-scale mode.
        model_dtype = "bf16" #change to bf16 for real training


    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=True,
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

    # Move model components to the GPU assigned to this torchrun process.
    # This is needed for sequence-parallel / multi-GPU runs.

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
        print(f"[INFO] Resumed from {RESUME_CHECKPOINT} at epoch={start_epoch}, step={global_step}")

    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\n[INFO] Starting epoch {epoch + 1}/{NUM_EPOCHS}", flush=True)

        for batch in loader:
            packed_audio = batch["packed_audio"].to(device)
            packed_audio_mask = batch["packed_audio_mask"].to(device)
            text = batch["text"]

            optimizer.zero_grad(set_to_none=True)

            loss, log = model(
                packed_audio=packed_audio,
                text=text,
                packed_audio_mask=packed_audio_mask,
                use_temporal_pyramid=False,
                accelerator=accelerator,
            )

            if not torch.isfinite(loss):
                print(f"[WARN] Non-finite loss at step={global_step + 1}: {loss.item()}. Skipping update.")
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.dit.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1

            print(
                f"[TRAIN] epoch={epoch + 1} step={global_step} "
                f"loss={loss.item():.6f} samples={batch['sample_id']}",
                flush=True,
            )

            checkpoint = {
                "dit": model.dit.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
            }

            # torch.save(checkpoint, RESUME_CHECKPOINT)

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
    print("[INFO] Training complete.", flush=True)


if __name__ == "__main__":
    main()