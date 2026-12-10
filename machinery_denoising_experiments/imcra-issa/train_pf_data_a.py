"""Train the existing direct-log-Mel PF setup on our Data A 3 s benchmark.

This starts from the original PF model weights. The held-out test pairs are
excluded from both training and validation-based checkpoint selection.
"""

from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from torch.optim import AdamW
from accelerate import Accelerator

from pyramid_dit import PyramidDiTForAudioGeneration


# ============================================================
# CONFIG
# ============================================================

experiment_dir = Path(__file__).resolve().parent
repo_root = experiment_dir.parent.parent

manifest_path = experiment_dir / "dataset_a_pf_44k" / "mel_pairs_manifest.csv"

NUM_EPOCHS = 10
BATCH_SIZE = 3
LR = 1e-5

checkpoint_dir = experiment_dir / "runs" / "pf_data_a_44k_seed42"

checkpoint_dir.mkdir(
    parents=True,
    exist_ok=True,
)

ORIGINAL_FREQ = 128
ORIGINAL_TIME = 259

PADDED_TIME = 288
PACK_FACTOR = 4

sample_ratios = [1, 1, 1]
stages = [1, 2, 4]


# ============================================================
# LOSSLESS DIRECT-MEL PACKING
# ============================================================

def pack_mel(mel):

    if tuple(mel.shape) != (
        ORIGINAL_FREQ,
        ORIGINAL_TIME,
    ):
        raise ValueError(
            f"Unexpected mel shape: {tuple(mel.shape)}"
        )

    # [128,259]
    x = mel.unsqueeze(0).unsqueeze(0)

    # [1,1,128,259]

    x = F.pad(
        x,
        (
            0,
            PADDED_TIME - ORIGINAL_TIME,
            0,
            0,
        ),
        value=0.0,
    )

    # [1,1,128,288]

    x = F.pixel_unshuffle(
        x,
        PACK_FACTOR,
    )

    # [1,16,32,72]

    x = x.unsqueeze(2)

    # [1,16,1,32,72]

    return x


def make_mask():

    mask = torch.ones(
        (
            1,
            1,
            ORIGINAL_FREQ,
            ORIGINAL_TIME,
        ),
        dtype=torch.float32,
    )

    mask = F.pad(
        mask,
        (
            0,
            PADDED_TIME - ORIGINAL_TIME,
            0,
            0,
        ),
        value=0.0,
    )

    mask = F.pixel_unshuffle(
        mask,
        PACK_FACTOR,
    )

    mask = mask.unsqueeze(2)

    return mask


# ============================================================
# DATASET
# ============================================================

from torch.utils.data import Dataset, DataLoader


class DirectMelDataset(Dataset):

    def __init__(
        self,
        dataframe,
    ):
        self.df = dataframe.reset_index(
            drop=True
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        obj = torch.load(
            row["tensor_path"],
            map_location="cpu",
        )

        clean = obj["clean"].float()
        noisy = obj["noisy"].float()

        clean_packed = pack_mel(clean)
        noisy_packed = pack_mel(noisy)

        mask = make_mask()

        return {
            "clean": clean_packed.squeeze(0),
            "noisy": noisy_packed.squeeze(0),
            "mask": mask.squeeze(0),
            "text": "machinery audio",
            "pair_id": int(
                obj["pair_id"]
            ),
        }


# ============================================================
# LOAD MANIFEST
# ============================================================

df = pd.read_csv(
    manifest_path
)

train_df = df[
    df["split"] == "train"
].reset_index(drop=True)

val_df = df[
    df["split"] == "validation"
].reset_index(drop=True)

test_df = df[df["split"] == "test"]
if (len(train_df), len(val_df), len(test_df)) != (585, 135, 90):
    raise ValueError("Unexpected Data A split counts")
if set(train_df["clip_id"]) & set(val_df["clip_id"]):
    raise ValueError("Training/validation clip overlap")
if (set(train_df["clip_id"]) | set(val_df["clip_id"])) & set(test_df["clip_id"]):
    raise ValueError("Test clip overlap")


print(
    "[INFO] Train pairs:",
    len(train_df),
)

print(
    "[INFO] Validation pairs:",
    len(val_df),
)


train_dataset = DirectMelDataset(
    train_df
)

val_dataset = DirectMelDataset(
    val_df
)


# drop_last=True matters because PF expects
# batch divisible by sum([1,1,1]) = 3.

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    drop_last=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    drop_last=True,
)


print(
    "[INFO] Train batches:",
    len(train_loader),
)

print(
    "[INFO] Validation batches:",
    len(val_loader),
)

# ============================================================
# MODEL
# ============================================================

accelerator = Accelerator(
    mixed_precision="bf16"
)

model = PyramidDiTForAudioGeneration(
    model_path=str(
        repo_root / "pyramid_flow_model"
    ),
    model_dtype="bf16",
    model_name="pyramid_flux",
    use_gradient_checkpointing=True,
    load_text_encoder=True,
    use_video_encoder=False,
    use_temporal_causal=True,
    sample_ratios=sample_ratios,
    stages=stages,
)

device = accelerator.device

model.dit.to(device)

if model.text_encoder is not None:
    model.text_encoder.to(device)

optimizer = AdamW(
    model.dit.parameters(),
    lr=LR,
    weight_decay=1e-2,
)


# ============================================================
# TRAIN + VALIDATION
# ============================================================

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

best_val_loss = float("inf")
global_step = 0


for epoch in range(NUM_EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.dit.train()

    train_loss_sum = 0.0
    train_batches = 0

    print()
    print(
        f"[INFO] Epoch "
        f"{epoch + 1}/{NUM_EPOCHS}"
    )

    for batch_idx, batch in enumerate(
        train_loader
    ):

        clean_packed = batch[
            "clean"
        ].to(device)

        noisy_packed = batch[
            "noisy"
        ].to(device)

        mask = batch[
            "mask"
        ].to(device)

        text = batch["text"]


        optimizer.zero_grad(
            set_to_none=True
        )


        loss, log = model(
            packed_audio=clean_packed,
            noisy_packed_audio=noisy_packed,
            text=text,
            packed_audio_mask=mask,
            use_temporal_pyramid=False,
            accelerator=accelerator,
        )


        if not torch.isfinite(loss):

            print(
                f"[WARN] Non-finite "
                f"training loss at "
                f"epoch={epoch + 1}, "
                f"batch={batch_idx + 1}"
            )

            continue


        accelerator.backward(loss)

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.dit.parameters(),
                max_norm=1.0,
            )
        )

        optimizer.step()


        value = (
            loss.detach()
            .float()
            .item()
        )

        train_loss_sum += value
        train_batches += 1
        global_step += 1


        if (
            batch_idx == 0
            or (batch_idx + 1) % 20 == 0
        ):

            print(
                f"[TRAIN] "
                f"epoch={epoch + 1} "
                f"batch={batch_idx + 1}/"
                f"{len(train_loader)} "
                f"loss={value:.6f} "
                f"grad={float(grad_norm):.4f}",
                flush=True,
            )


    train_loss = (
        train_loss_sum
        / max(train_batches, 1)
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.dit.eval()

    val_loss_sum = 0.0
    val_batches = 0


    with torch.no_grad():

        for val_batch_idx, batch in enumerate(val_loader):

            torch.manual_seed(
                50000 + val_batch_idx
            )

            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(
                    50000 + val_batch_idx
                )

            clean_packed = batch[
                "clean"
            ].to(device)

            noisy_packed = batch[
                "noisy"
            ].to(device)

            mask = batch[
                "mask"
            ].to(device)

            text = batch["text"]


            loss, log = model(
                packed_audio=clean_packed,
                noisy_packed_audio=noisy_packed,
                text=text,
                packed_audio_mask=mask,
                use_temporal_pyramid=False,
                accelerator=accelerator,
            )


            if not torch.isfinite(loss):
                continue


            val_loss_sum += (
                loss.detach()
                .float()
                .item()
            )

            val_batches += 1


    val_loss = (
        val_loss_sum
        / max(val_batches, 1)
    )


    print()
    print(
        f"[EPOCH {epoch + 1}] "
        f"train_loss={train_loss:.6f} "
        f"val_loss={val_loss:.6f}"
    )


    # --------------------------------------------------------
    # SAVE LATEST
    # --------------------------------------------------------

    latest_checkpoint = {
        "dit": model.dit.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "representation": (
            "direct_normalized_logmel_"
            "pixel_unshuffle4"
        ),
        "pf_shape": (
            16,
            1,
            32,
            72,
        ),
        "padded_time": PADDED_TIME,
        "experiment": "Data A five-condition 3 s Gaussian-noise benchmark at 44.1 kHz",
        "dataset_manifest": str(manifest_path),
        "training_seed": 42,
    }


    latest_path = (
        checkpoint_dir
        / "latest.pt"
    )

    torch.save(
        latest_checkpoint,
        latest_path,
    )


    # --------------------------------------------------------
    # SAVE BEST VALIDATION MODEL
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_checkpoint = {
            **latest_checkpoint,
            "best_val_loss": (
                best_val_loss
            ),
        }

        best_path = (
            checkpoint_dir
            / "best.pt"
        )

        torch.save(
            best_checkpoint,
            best_path,
        )

        print(
            "[INFO] New best "
            f"validation checkpoint: "
            f"{best_val_loss:.6f}"
        )


print()
print("[INFO] Training finished.")

print(
    "[INFO] Best validation loss:",
    best_val_loss,
)
