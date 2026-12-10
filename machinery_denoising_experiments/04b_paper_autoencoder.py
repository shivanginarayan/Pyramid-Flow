import os
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from common import (
    load_pairs,
    find_col,
    resolve_path,
    load_audio,
    waveform_to_norm_logmel,
    mse,
    snr_db,
    CLEAN_COLS,
    NOISY_COLS,
)

from config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
)


# ============================================================
# CONFIG
# ============================================================

SEED = 20260828

EPOCHS = 10
BATCH_SIZE = 8

# Paper says Adam but does not report a learning rate.
# Keras Adam default learning rate is 0.001, so we use that.
LR = 1e-3

MAX_NORM = 2.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

ROOT = Path(
    "~/Pyramid-Flow"
).expanduser()

OUT = (
    ROOT
    / "results_machinery_audio"
    / "03b_paper_autoencoder"
)

CKPT_DIR = OUT / "checkpoint"
WAV_DIR = OUT / "wav"

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CKPT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

WAV_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


print("=" * 70)
print("PAPER-STYLE DENOISING AUTOENCODER")
print("=" * 70)
print("Seed:", SEED)
print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LR)
print("Max norm:", MAX_NORM)
print()


# ============================================================
# LOAD OUR EXISTING FIXED SPLITS
# ============================================================

train_df = load_pairs("train")
val_df = load_pairs("validation")
test_df = load_pairs("test")

print("Dataset:")
print("train:", len(train_df))
print("validation:", len(val_df))
print("test:", len(test_df))
print()


# ============================================================
# FIND TRAIN-ONLY GLOBAL MIN / MAX
#
# Paper:
#
# n_i = (y_i - min(y)) / (max(y) - min(y))
#
# We compute min/max ONLY from the training split to avoid
# leaking test-set information.
# ============================================================

train_clean_col = find_col(
    train_df,
    CLEAN_COLS,
)

train_noisy_col = find_col(
    train_df,
    NOISY_COLS,
)


global_min = np.inf
global_max = -np.inf


print("Scanning training waveforms for normalization min/max...")


for i, row in train_df.iterrows():

    for col in [
        train_clean_col,
        train_noisy_col,
    ]:

        y = load_audio(
            resolve_path(
                row[col]
            )
        )

        global_min = min(
            global_min,
            float(y.min()),
        )

        global_max = max(
            global_max,
            float(y.max()),
        )

    if (
        (i + 1) % 100 == 0
        or i + 1 == len(train_df)
    ):
        print(
            f"normalization scan "
            f"{i+1}/{len(train_df)}"
        )


global_range = (
    global_max - global_min
)

if global_range <= 0:
    raise RuntimeError(
        "Invalid waveform normalization range"
    )


print()
print("Training-set waveform normalization:")
print("min:", global_min)
print("max:", global_max)
print("range:", global_range)
print()


with (
    OUT / "waveform_normalization.json"
).open("w") as f:

    json.dump(
        {
            "minimum": global_min,
            "maximum": global_max,
            "range": global_range,
            "source": (
                "training clean + noisy "
                "waveforms only"
            ),
        },
        f,
        indent=2,
    )


def normalize_waveform(y):

    x = (
        np.asarray(
            y,
            dtype=np.float32,
        )
        - global_min
    ) / global_range

    # numerical safety for BCE
    return np.clip(
        x,
        0.0,
        1.0,
    ).astype(
        np.float32
    )


def denormalize_waveform(x):

    y = (
        np.asarray(
            x,
            dtype=np.float32,
        )
        * global_range
        + global_min
    )

    return y.astype(
        np.float32
    )


# ============================================================
# DATASET
# ============================================================

class WaveformPairs(Dataset):

    def __init__(
        self,
        df,
    ):

        self.df = (
            df.reset_index(
                drop=True
            )
        )

        self.clean_col = find_col(
            self.df,
            CLEAN_COLS,
        )

        self.noisy_col = find_col(
            self.df,
            NOISY_COLS,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(
        self,
        index,
    ):

        row = self.df.iloc[
            index
        ]

        clean = load_audio(
            resolve_path(
                row[
                    self.clean_col
                ]
            )
        )

        noisy = load_audio(
            resolve_path(
                row[
                    self.noisy_col
                ]
            )
        )

        clean = normalize_waveform(
            clean
        )

        noisy = normalize_waveform(
            noisy
        )

        # PyTorch Conv1D:
        # [channels, time]
        clean = torch.from_numpy(
            clean
        ).unsqueeze(0)

        noisy = torch.from_numpy(
            noisy
        ).unsqueeze(0)

        return noisy, clean


train_ds = WaveformPairs(
    train_df
)

val_ds = WaveformPairs(
    val_df
)


generator = torch.Generator()
generator.manual_seed(SEED)


train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False,
    num_workers=0,
    generator=generator,
)


val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False,
    num_workers=0,
)


print(
    "Train batches/epoch:",
    len(train_loader),
)

print(
    "Validation batches:",
    len(val_loader),
)

print()


# ============================================================
# PAPER ARCHITECTURE
#
# Keras figure:
#
# Encoder
# Conv1D 128, kernel=3, valid, ReLU
# Conv1D 32,  kernel=3, valid, ReLU
# Conv1D 16,  kernel=3, valid, ReLU
# Conv1D 8,   kernel=3, valid, ReLU
#
# Decoder
# Conv1DTranspose 8,   kernel=3, valid, ReLU
# Conv1DTranspose 16,  kernel=3, valid, ReLU
# Conv1DTranspose 32,  kernel=3, valid, ReLU
# Conv1DTranspose 128, kernel=3, valid, ReLU
#
# final:
# Conv1D 1, kernel=3, padding=same, sigmoid
#
# All kernels:
# he_uniform
# max_norm=2
# ============================================================

class PaperAutoencoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv1d(
                1,
                128,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.Conv1d(
                128,
                32,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.Conv1d(
                32,
                16,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.Conv1d(
                16,
                8,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(

            nn.ConvTranspose1d(
                8,
                8,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.ConvTranspose1d(
                8,
                16,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.ConvTranspose1d(
                16,
                32,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.ConvTranspose1d(
                32,
                128,
                kernel_size=3,
                padding=0,
            ),
            nn.ReLU(),

            nn.Conv1d(
                128,
                1,
                kernel_size=3,
                padding="same",
            ),

            nn.Sigmoid(),
        )

        self.apply(
            self._init_weights
        )

    @staticmethod
    def _init_weights(
        module,
    ):

        if isinstance(
            module,
            (
                nn.Conv1d,
                nn.ConvTranspose1d,
            ),
        ):

            nn.init.kaiming_uniform_(
                module.weight,
                mode="fan_in",
                nonlinearity="relu",
            )

            if module.bias is not None:
                nn.init.zeros_(
                    module.bias
                )

    def forward(
        self,
        x,
    ):

        x = self.encoder(x)
        x = self.decoder(x)

        return x


model = PaperAutoencoder().to(
    DEVICE
)


# ============================================================
# VERIFY LENGTH
# ============================================================

with torch.no_grad():

    dummy = torch.zeros(
        1,
        1,
        NUM_SAMPLES,
        device=DEVICE,
    )

    dummy_out = model(
        dummy
    )

print(
    "Model input shape:",
    tuple(dummy.shape),
)

print(
    "Model output shape:",
    tuple(dummy_out.shape),
)

if (
    dummy_out.shape
    != dummy.shape
):
    raise RuntimeError(
        "Paper AE did not reconstruct "
        "the original waveform length."
    )

del dummy
del dummy_out

if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ============================================================
# PAPER MAX-NORM CONSTRAINT
#
# Keras max_norm default axis=0.
# For Conv1D kernels, that corresponds to constraining
# each kernel vector across its kernel-size dimension.
# PyTorch stores kernel-size as the final dimension.
# ============================================================

@torch.no_grad()
def apply_max_norm(
    module,
    max_value=2.0,
):

    for layer in module.modules():

        if isinstance(
            layer,
            (
                nn.Conv1d,
                nn.ConvTranspose1d,
            ),
        ):

            w = layer.weight.data

            norm = torch.linalg.vector_norm(
                w,
                ord=2,
                dim=-1,
                keepdim=True,
            )

            desired = torch.clamp(
                norm,
                max=max_value,
            )

            w.mul_(
                desired
                / (
                    norm
                    + 1e-12
                )
            )


# ============================================================
# TRAINING
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
)

criterion = nn.BCELoss()


history = []

best_val = float(
    "inf"
)


print()
print("=" * 70)
print("TRAINING")
print("=" * 70)


for epoch in range(
    1,
    EPOCHS + 1,
):

    epoch_start = time.time()

    model.train()

    train_loss_sum = 0.0
    train_n = 0


    for batch_idx, (
        noisy,
        clean,
    ) in enumerate(
        train_loader,
        start=1,
    ):

        noisy = noisy.to(
            DEVICE,
            non_blocking=True,
        )

        clean = clean.to(
            DEVICE,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction = model(
            noisy
        )

        loss = criterion(
            prediction,
            clean,
        )

        loss.backward()

        optimizer.step()

        # Paper's max_norm constraint
        apply_max_norm(
            model,
            MAX_NORM,
        )

        batch_n = noisy.shape[0]

        train_loss_sum += (
            loss.item()
            * batch_n
        )

        train_n += batch_n


        if (
            batch_idx % 20 == 0
            or batch_idx
            == len(train_loader)
        ):

            print(
                f"epoch {epoch:02d} "
                f"batch "
                f"{batch_idx:03d}/"
                f"{len(train_loader):03d} "
                f"loss={loss.item():.6f}"
            )


    train_loss = (
        train_loss_sum
        / train_n
    )


    # --------------------------------------------------------
    # validation
    # --------------------------------------------------------

    model.eval()

    val_loss_sum = 0.0
    val_n = 0


    with torch.no_grad():

        for noisy, clean in val_loader:

            noisy = noisy.to(
                DEVICE,
                non_blocking=True,
            )

            clean = clean.to(
                DEVICE,
                non_blocking=True,
            )

            prediction = model(
                noisy
            )

            loss = criterion(
                prediction,
                clean,
            )

            batch_n = (
                noisy.shape[0]
            )

            val_loss_sum += (
                loss.item()
                * batch_n
            )

            val_n += batch_n


    val_loss = (
        val_loss_sum
        / val_n
    )


    elapsed = (
        time.time()
        - epoch_start
    )


    history.append(
        {
            "epoch": epoch,
            "train_bce": train_loss,
            "val_bce": val_loss,
            "seconds": elapsed,
        }
    )


    print()
    print(
        f"EPOCH {epoch:02d}/{EPOCHS} "
        f"train={train_loss:.6f} "
        f"val={val_loss:.6f} "
        f"time={elapsed:.1f}s"
    )
    print()


    # Paper uses 10 epochs.
    # We keep best-validation checkpoint for evaluation.
    if val_loss < best_val:

        best_val = val_loss

        torch.save(
            {
                "model": (
                    model.state_dict()
                ),
                "epoch": epoch,
                "train_bce":
                    train_loss,
                "val_bce":
                    val_loss,
                "best_val_bce":
                    best_val,
                "seed":
                    SEED,
                "epochs":
                    EPOCHS,
                "batch_size":
                    BATCH_SIZE,
                "learning_rate":
                    LR,
                "max_norm":
                    MAX_NORM,
                "waveform_min":
                    global_min,
                "waveform_max":
                    global_max,
            },
            CKPT_DIR / "best.pt",
        )


pd.DataFrame(
    history
).to_csv(
    OUT
    / "training_history.csv",
    index=False,
)


print()
print(
    "Best validation BCE:",
    best_val,
)


# ============================================================
# TEST USING BEST VALIDATION CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CKPT_DIR / "best.pt",
    map_location=DEVICE,
)

model.load_state_dict(
    checkpoint["model"]
)

model.eval()


print()
print("=" * 70)
print("TEST")
print("=" * 70)
print(
    "Best checkpoint epoch:",
    checkpoint["epoch"],
)
print()


test_clean_col = find_col(
    test_df,
    CLEAN_COLS,
)

test_noisy_col = find_col(
    test_df,
    NOISY_COLS,
)


rows = []


for i, row in test_df.iterrows():

    clean_path = resolve_path(
        row[test_clean_col]
    )

    noisy_path = resolve_path(
        row[test_noisy_col]
    )

    clean = load_audio(
        clean_path
    )

    noisy = load_audio(
        noisy_path
    )


    noisy_normalized = (
        normalize_waveform(
            noisy
        )
    )


    inp = torch.from_numpy(
        noisy_normalized
    ).view(
        1,
        1,
        -1,
    ).to(
        DEVICE
    )


    t0 = time.perf_counter()

    with torch.no_grad():

        pred_normalized = model(
            inp
        )

    runtime = (
        time.perf_counter()
        - t0
    )


    pred_normalized = (
        pred_normalized
        .squeeze()
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )


    prediction = (
        denormalize_waveform(
            pred_normalized
        )
    )


    # --------------------------------------------------------
    # SAME PF MEL EVALUATION FRONTEND
    # --------------------------------------------------------

    clean_mel = (
        waveform_to_norm_logmel(
            clean
        )
    )

    noisy_mel = (
        waveform_to_norm_logmel(
            noisy
        )
    )

    predicted_mel = (
        waveform_to_norm_logmel(
            prediction
        )
    )


    noisy_mel_mse = mse(
        noisy_mel,
        clean_mel,
    )

    predicted_mel_mse = mse(
        predicted_mel,
        clean_mel,
    )


    noisy_wave_snr = snr_db(
        clean,
        noisy,
    )

    predicted_wave_snr = snr_db(
        clean,
        prediction,
    )


    # --------------------------------------------------------
    # metadata
    # --------------------------------------------------------

    pair_id = (
        row["pair_id"]
        if "pair_id"
        in test_df.columns
        else i
    )

    snr_col = (
        "snr_db_requested"
        if "snr_db_requested"
        in test_df.columns
        else None
    )

    state_col = (
        "state"
        if "state"
        in test_df.columns
        else None
    )

    noise_class_col = (
        "noise_class"
        if "noise_class"
        in test_df.columns
        else None
    )


    # Save every predicted waveform.
    out_wav = (
        WAV_DIR
        / f"pair_{int(pair_id):04d}.wav"
    )

    sf.write(
        out_wav,
        prediction,
        SAMPLE_RATE,
    )


    rows.append(
        {
            "pair_id":
                pair_id,

            "snr_db":
                (
                    row[snr_col]
                    if snr_col
                    else np.nan
                ),

            "motor_state":
                (
                    row[state_col]
                    if state_col
                    else None
                ),

            "noise_class":
                (
                    row[
                        noise_class_col
                    ]
                    if noise_class_col
                    else None
                ),

            "clean_path":
                str(clean_path),

            "noisy_path":
                str(noisy_path),

            "output_wav":
                str(out_wav),

            "noisy_mel_mse":
                noisy_mel_mse,

            "denoised_mel_mse":
                predicted_mel_mse,

            "mse_improvement":
                (
                    noisy_mel_mse
                    - predicted_mel_mse
                ),

            "noisy_snr_db":
                noisy_wave_snr,

            "denoised_snr_db":
                predicted_wave_snr,

            "snr_improvement_db":
                (
                    predicted_wave_snr
                    - noisy_wave_snr
                ),

            "runtime_sec":
                runtime,
        }
    )


    if (
        (i + 1) % 20 == 0
        or i + 1
        == len(test_df)
    ):

        print(
            f"test {i+1}/"
            f"{len(test_df)}"
        )


results = pd.DataFrame(
    rows
)


results.to_csv(
    OUT / "results.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

noisy_mean = (
    results[
        "noisy_mel_mse"
    ].mean()
)

den_mean = (
    results[
        "denoised_mel_mse"
    ].mean()
)

reduction = (
    1.0
    - den_mean / noisy_mean
) * 100.0

improved = int(
    (
        results[
            "denoised_mel_mse"
        ]
        <
        results[
            "noisy_mel_mse"
        ]
    ).sum()
)


summary = []

summary.append(
    "PAPER-STYLE DENOISING AUTOENCODER"
)

summary.append(
    "Tran, Bader, Lundgren architecture"
)

summary.append("")

summary.append(
    "Adaptation:"
)

summary.append(
    "Paper architecture/training protocol "
    "applied to our existing IDMT+DataSEC "
    "train/validation/test benchmark."
)

summary.append("")

summary.append(
    f"Training pairs: {len(train_df)}"
)

summary.append(
    f"Validation pairs: {len(val_df)}"
)

summary.append(
    f"Test pairs: {len(test_df)}"
)

summary.append(
    f"Epochs: {EPOCHS}"
)

summary.append(
    f"Batch size: {BATCH_SIZE}"
)

summary.append(
    f"Best checkpoint epoch: "
    f"{checkpoint['epoch']}"
)

summary.append(
    f"Best validation BCE: "
    f"{checkpoint['best_val_bce']:.6f}"
)

summary.append("")

summary.append(
    f"Noisy normalized log-mel MSE: "
    f"{noisy_mean:.6f}"
)

summary.append(
    f"Denoised normalized log-mel MSE: "
    f"{den_mean:.6f}"
)

summary.append(
    f"Relative MSE reduction: "
    f"{reduction:.2f}%"
)

summary.append(
    f"Samples improved: "
    f"{improved}/{len(results)}"
)

summary.append(
    f"Percent improved: "
    f"{100*improved/len(results):.2f}%"
)

summary.append(
    f"Mean noisy waveform SNR: "
    f"{results['noisy_snr_db'].mean():.3f} dB"
)

summary.append(
    f"Mean denoised waveform SNR: "
    f"{results['denoised_snr_db'].mean():.3f} dB"
)

summary.append(
    f"Mean SNR improvement: "
    f"{results['snr_improvement_db'].mean():.3f} dB"
)

summary.append(
    f"Mean inference runtime/sample: "
    f"{results['runtime_sec'].mean():.6f} s"
)


summary_text = (
    "\n".join(summary)
    + "\n"
)


(
    OUT / "summary.txt"
).write_text(
    summary_text
)


print()
print("=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)
print(summary_text)


# ============================================================
# GROUPED RESULTS
# ============================================================

for col in [
    "snr_db",
    "motor_state",
    "noise_class",
]:

    if (
        col in results.columns
        and results[col]
        .notna()
        .any()
    ):

        grouped = (
            results.groupby(
                col
            )
            .agg(
                n=(
                    "pair_id",
                    "count",
                ),
                noisy_mse=(
                    "noisy_mel_mse",
                    "mean",
                ),
                denoised_mse=(
                    "denoised_mel_mse",
                    "mean",
                ),
                waveform_snr_gain=(
                    "snr_improvement_db",
                    "mean",
                ),
            )
            .reset_index()
        )

        grouped[
            "error_reduction_percent"
        ] = (
            1.0
            - grouped[
                "denoised_mse"
            ]
            / grouped[
                "noisy_mse"
            ]
        ) * 100.0

        grouped.to_csv(
            OUT
            / f"by_{col}.csv",
            index=False,
        )

        print()
        print(
            f"By {col}:"
        )

        print(
            grouped.to_string(
                index=False
            )
        )


print()
print(
    "Saved everything under:"
)

print(
    OUT
)
