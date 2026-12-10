import copy
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange

from pyramid_dit import PyramidDiTForAudioGeneration


# ============================================================
# CONFIG
# ============================================================

repo_root = Path.home() / "Pyramid-Flow"

MANIFEST_PATH = (
    repo_root
    / "finetune_data/idmt_datasec_mel_pairs"
    / "mel_pairs_manifest.csv"
)

CHECKPOINT_PATH = (
    repo_root
    / "audio_checkpoints_idmt_directmel_full"
    / "best.pt"
)

OUTPUT_DIR = (
    repo_root
    / "eval_idmt_directmel"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

NUM_INFERENCE_STEPS = int(
    os.environ.get(
        "IDMT_DENOISE_STEPS",
        "8",
    )
)

MAX_SAMPLES = int(
    os.environ.get(
        "IDMT_MAX_SAMPLES",
        "0",
    )
)

MODEL_DTYPE = "bf16"

SAMPLE_RATIOS = [1, 1, 1]
STAGES = [1, 2, 4]

ORIGINAL_FREQ = 128
ORIGINAL_TIME = 259

PADDED_TIME = 288
PACK_FACTOR = 4


# ============================================================
# PACK / UNPACK
# ============================================================

def pack_mel(mel):

    if tuple(mel.shape) != (
        ORIGINAL_FREQ,
        ORIGINAL_TIME,
    ):
        raise ValueError(
            f"Unexpected mel shape: "
            f"{tuple(mel.shape)}"
        )

    x = mel.unsqueeze(0).unsqueeze(0)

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

    x = F.pixel_unshuffle(
        x,
        PACK_FACTOR,
    )

    x = x.unsqueeze(2)

    return x


def unpack_pf(packed):

    # [B,16,1,32,72]
    x = packed.squeeze(2)

    # [B,16,32,72]
    x = F.pixel_shuffle(
        x,
        PACK_FACTOR,
    )

    # [B,1,128,288]

    x = x[
        :,
        :,
        :ORIGINAL_FREQ,
        :ORIGINAL_TIME,
    ]

    return x.squeeze(1)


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
# HELPERS
# ============================================================

def upsample_to(x, reference):

    temporal_length = x.shape[2]

    x_2d = rearrange(
        x,
        "b c t h w -> (b t) c h w",
    )

    x_2d = F.interpolate(
        x_2d,
        size=reference.shape[-2:],
        mode="nearest",
    )

    return rearrange(
        x_2d,
        "(b t) c h w -> b c t h w",
        t=temporal_length,
    )


def mse(a, b):

    return torch.mean(
        (
            a.float()
            - b.float()
        ) ** 2
    ).item()


# ============================================================
# LOAD TEST SET
# ============================================================

df = pd.read_csv(
    MANIFEST_PATH
)

test_df = df[
    df["split"] == "test"
].reset_index(drop=True)

if MAX_SAMPLES > 0:
    test_df = test_df.iloc[
        :MAX_SAMPLES
    ].copy()

print(
    "[INFO] Test samples:",
    len(test_df),
)

print(
    "[INFO] Inference steps per stage:",
    NUM_INFERENCE_STEPS,
)

print(
    "[INFO] Checkpoint:",
    CHECKPOINT_PATH,
)


# ============================================================
# MODEL
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = PyramidDiTForAudioGeneration(
    model_path=str(
        repo_root
        / "pyramid_flow_model"
    ),
    model_dtype=MODEL_DTYPE,
    model_name="pyramid_flux",
    use_gradient_checkpointing=False,
    load_text_encoder=True,
    use_video_encoder=False,
    use_temporal_causal=True,
    sample_ratios=SAMPLE_RATIOS,
    stages=STAGES,
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
)

model.dit.load_state_dict(
    checkpoint["dit"]
)

print(
    "[INFO] Loaded checkpoint epoch:",
    checkpoint.get("epoch"),
)

print(
    "[INFO] Checkpoint val loss:",
    checkpoint.get("val_loss"),
)

model.dit.to(device)
model.dit.eval()

if model.text_encoder is not None:
    model.text_encoder.to(device)
    model.text_encoder.eval()


# ============================================================
# STAGE SCHEDULERS
# ============================================================

stage_schedulers = []

for stage_index in range(
    len(STAGES)
):

    scheduler = copy.deepcopy(
        model.scheduler
    )

    scheduler.set_timesteps(
        num_inference_steps=(
            NUM_INFERENCE_STEPS
        ),
        stage_index=stage_index,
        device=device,
    )

    stage_schedulers.append(
        scheduler
    )


start_sigmas = (
    model.scheduler.start_sigmas
)

end_sigmas = (
    model.scheduler.end_sigmas
)


# ============================================================
# FIXED TEXT CONDITION
# ============================================================

text_batch = [
    "machinery audio"
]

rand_idx = torch.zeros(
    1,
    device=device,
    dtype=torch.bool,
)

with torch.no_grad():

    (
        prompt_embeds,
        prompt_attention_mask,
        pooled_prompt_embeds,
    ) = model.get_text_embeddings(
        text_batch,
        rand_idx,
        device,
    )


# ============================================================
# SINGLE-STAGE EULER INTEGRATION
# ============================================================

def integrate_stage(
    stage_index,
    start_latent,
):

    scheduler = (
        stage_schedulers[
            stage_index
        ]
    )

    scheduler._step_index = None

    current = (
        start_latent.clone()
    )

    for step_index in range(
        NUM_INFERENCE_STEPS
    ):

        scheduler_timestep = (
            scheduler.timesteps[
                step_index
            ]
        )

        timestep = (
            scheduler_timestep
            .reshape(1)
            .to(
                device=device,
                dtype=model.dtype,
            )
        )

        model_outputs = model.dit(
            sample=[[current]],
            timestep_ratio=timestep,
            encoder_hidden_states=(
                prompt_embeds
            ),
            encoder_attention_mask=(
                prompt_attention_mask
            ),
            pooled_projections=(
                pooled_prompt_embeds
            ),
        )

        if len(model_outputs) != 1:

            raise RuntimeError(
                "Expected exactly one "
                "stage output."
            )

        predicted_velocity = (
            model_outputs[0]
        )

        current = scheduler.step(
            model_output=(
                predicted_velocity
            ),
            timestep=(
                scheduler_timestep
            ),
            sample=current,
        ).prev_sample

    return current


# ============================================================
# TEST LOOP
# ============================================================

results = []


with torch.no_grad():

    for index, row in (
        test_df.iterrows()
    ):

        obj = torch.load(
            row["tensor_path"],
            map_location="cpu",
        )

        clean_mel = (
            obj["clean"]
            .float()
        )

        noisy_mel = (
            obj["noisy"]
            .float()
        )


        # --------------------------------------------
        # Full PF representations
        # --------------------------------------------

        clean_full = (
            pack_mel(clean_mel)
            .to(
                device=device,
                dtype=model.dtype,
            )
        )

        noisy_full = (
            pack_mel(noisy_mel)
            .to(
                device=device,
                dtype=model.dtype,
            )
        )


        # --------------------------------------------
        # ORIGINAL PF pyramid construction
        # --------------------------------------------

        noisy_pyramid = (
            model.get_pyramid_latent(
                noisy_full,
                len(STAGES) - 1,
            )
        )

        clean_pyramid = (
            model.get_pyramid_latent(
                clean_full,
                len(STAGES) - 1,
            )
        )


        # ============================================
        # STAGE 0
        # ============================================

        stage0_endpoint = (
            integrate_stage(
                0,
                noisy_pyramid[0],
            )
        )

        stage0_end_sigma = float(
            end_sigmas[0]
        )

        clean_low_hat = (
            stage0_endpoint
            - stage0_end_sigma
            * noisy_pyramid[0]
        ) / (
            1.0
            - stage0_end_sigma
        )


        # ============================================
        # STAGE 1
        # ============================================

        clean_low_up = upsample_to(
            clean_low_hat,
            noisy_pyramid[1],
        )

        stage1_start_sigma = float(
            start_sigmas[1]
        )

        stage1_start = (
            stage1_start_sigma
            * noisy_pyramid[1]
            + (
                1.0
                - stage1_start_sigma
            )
            * clean_low_up
        )

        stage1_endpoint = (
            integrate_stage(
                1,
                stage1_start,
            )
        )

        stage1_end_sigma = float(
            end_sigmas[1]
        )

        clean_medium_hat = (
            stage1_endpoint
            - stage1_end_sigma
            * noisy_pyramid[1]
        ) / (
            1.0
            - stage1_end_sigma
        )


        # ============================================
        # STAGE 2
        # ============================================

        clean_medium_up = (
            upsample_to(
                clean_medium_hat,
                noisy_pyramid[2],
            )
        )

        stage2_start_sigma = float(
            start_sigmas[2]
        )

        stage2_start = (
            stage2_start_sigma
            * noisy_pyramid[2]
            + (
                1.0
                - stage2_start_sigma
            )
            * clean_medium_up
        )

        predicted_clean_pf = (
            integrate_stage(
                2,
                stage2_start,
            )
        )


        # ============================================
        # UNPACK BACK TO MEL
        # ============================================

        predicted_mel = unpack_pf(
            predicted_clean_pf.float()
        )[0].cpu()


        # ============================================
        # METRICS
        # ============================================

        baseline_mse = mse(
            noisy_mel,
            clean_mel,
        )

        predicted_mse = mse(
            predicted_mel,
            clean_mel,
        )

        improvement = (
            baseline_mse
            - predicted_mse
        )

        improved = (
            predicted_mse
            < baseline_mse
        )


        result = {
            "pair_id": int(
                obj["pair_id"]
            ),
            "state": obj["state"],
            "noise_class": (
                obj["noise_class"]
            ),
            "snr_db": float(
                obj["snr_db"]
            ),
            "baseline_mse": (
                baseline_mse
            ),
            "predicted_mse": (
                predicted_mse
            ),
            "improvement": (
                improvement
            ),
            "improved": (
                improved
            ),
        }

        results.append(result)


        # Save a few predictions
        if index < 10:

            torch.save(
                {
                    "pair_id": (
                        obj["pair_id"]
                    ),
                    "clean_mel": (
                        clean_mel
                    ),
                    "noisy_mel": (
                        noisy_mel
                    ),
                    "predicted_mel": (
                        predicted_mel
                    ),
                    "state": (
                        obj["state"]
                    ),
                    "noise_class": (
                        obj[
                            "noise_class"
                        ]
                    ),
                    "snr_db": (
                        obj["snr_db"]
                    ),
                },
                OUTPUT_DIR
                / (
                    f"pair_"
                    f"{int(obj['pair_id']):06d}"
                    f"_prediction.pt"
                ),
            )


        print(
            f"[TEST] "
            f"{index + 1}/"
            f"{len(test_df)} "
            f"pair={obj['pair_id']} "
            f"baseline={baseline_mse:.6f} "
            f"PF={predicted_mse:.6f} "
            f"improved={improved}",
            flush=True,
        )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_path = (
    OUTPUT_DIR
    / "test_results.csv"
)

results_df.to_csv(
    results_path,
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("================================")
print("OVERALL TEST RESULTS")
print("================================")

print(
    "Samples:",
    len(results_df),
)

print(
    "Baseline mean MSE:",
    results_df[
        "baseline_mse"
    ].mean(),
)

print(
    "PF mean MSE:",
    results_df[
        "predicted_mse"
    ].mean(),
)

print(
    "Mean improvement:",
    results_df[
        "improvement"
    ].mean(),
)

print(
    "Improved samples:",
    results_df[
        "improved"
    ].sum(),
    "/",
    len(results_df),
)

print(
    "Percent improved:",
    100
    * results_df[
        "improved"
    ].mean(),
)


print()
print("================================")
print("BY SNR")
print("================================")

print(
    results_df.groupby(
        "snr_db"
    )[
        [
            "baseline_mse",
            "predicted_mse",
            "improvement",
        ]
    ].mean()
)


print()
print("================================")
print("BY MOTOR STATE")
print("================================")

print(
    results_df.groupby(
        "state"
    )[
        [
            "baseline_mse",
            "predicted_mse",
            "improvement",
        ]
    ].mean()
)


print()
print("================================")
print("BY NOISE CLASS")
print("================================")

print(
    results_df.groupby(
        "noise_class"
    )[
        [
            "baseline_mse",
            "predicted_mse",
            "improvement",
        ]
    ].mean()
)


print()
print(
    "[INFO] Saved:",
    results_path,
)
