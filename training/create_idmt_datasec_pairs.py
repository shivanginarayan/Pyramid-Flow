from pathlib import Path
import csv
import random

import pandas as pd
import torch
import torchaudio


# ============================================================
# Configuration
# ============================================================

SEED = 20260807

SNR_LEVELS = [
    6.0,
    0.0,
    -6.0,
]

TARGET_SAMPLE_RATE = 44100
TARGET_SECONDS = 3
TARGET_SAMPLES = (
    TARGET_SAMPLE_RATE
    * TARGET_SECONDS
)

PEAK_LIMIT = 0.99

repo_root = Path.home() / "Pyramid-Flow"

clean_manifest = (
    repo_root
    / "datasets/idmt_isa_electric_engine"
    / "electric_engine_clean_split.csv"
)

noise_manifest = (
    repo_root
    / "datasets/datasec_noise"
    / "datasec_workshop_noise_split.csv"
)

output_root = (
    repo_root
    / "finetune_data"
    / "idmt_datasec_pairs"
)

output_root.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Helpers
# ============================================================

def rms(audio):
    return torch.sqrt(
        torch.mean(audio.float() ** 2)
    )


def safe_name(text):
    return (
        str(text)
        .replace(" ", "_")
        .replace("/", "_")
    )


# ============================================================
# Load manifests
# ============================================================

clean_df = pd.read_csv(
    clean_manifest
)

noise_df = pd.read_csv(
    noise_manifest
)

rng = random.Random(SEED)

manifest_rows = []

pair_id = 0


# ============================================================
# Generate each split separately
# ============================================================

for split in [
    "train",
    "validation",
    "test",
]:

    print()
    print("=" * 70)
    print("Generating split:", split)
    print("=" * 70)

    clean_split = clean_df[
        clean_df["split"] == split
    ].copy()

    noise_split = noise_df[
        noise_df["split"] == split
    ].copy()

    noise_classes = sorted(
        noise_split[
            "noise_class"
        ].unique()
    )

    print(
        "Clean clips:",
        len(clean_split),
    )

    print(
        "Available noise files:",
        len(noise_split),
    )

    print(
        "Noise classes:",
        noise_classes,
    )

    split_root = (
        output_root / split
    )

    noisy_dir = (
        split_root / "noisy"
    )

    clean_dir = (
        split_root / "clean"
    )

    noise_debug_dir = (
        split_root / "noise"
    )

    noisy_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    clean_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    noise_debug_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # Keep clean clips ordered by engine + clip index.
    #
    # Noise CLASS assignment cycles through all five classes,
    # giving roughly balanced interference types.
    # --------------------------------------------------------

    clean_split = clean_split.sort_values(
        [
            "engine",
            "clip_index",
        ]
    ).reset_index(
        drop=True
    )


    for clean_position, clean_row in (
        clean_split.iterrows()
    ):

        clean_path = Path(
            clean_row["path"]
        )

        engine = str(
            clean_row["engine"]
        )

        state = str(
            clean_row["state"]
        )

        clip_index = int(
            clean_row["clip_index"]
        )


        # ----------------------------------------------------
        # Choose noise class in round-robin fashion.
        # ----------------------------------------------------

        noise_class = noise_classes[
            clean_position
            % len(noise_classes)
        ]

        class_noise_df = noise_split[
            noise_split[
                "noise_class"
            ] == noise_class
        ]

        noise_row = class_noise_df.iloc[
            rng.randrange(
                len(class_noise_df)
            )
        ]

        noise_path = Path(
            noise_row["path"]
        )


        # ----------------------------------------------------
        # Load clean audio.
        # ----------------------------------------------------

        clean, clean_sr = (
            torchaudio.load(
                str(clean_path)
            )
        )

        if clean_sr != TARGET_SAMPLE_RATE:
            raise RuntimeError(
                f"Unexpected clean sample rate: "
                f"{clean_sr} "
                f"for {clean_path}"
            )

        if clean.shape[0] != 1:
            raise RuntimeError(
                f"Clean audio is not mono: "
                f"{clean_path}"
            )

        if (
            clean.shape[-1]
            != TARGET_SAMPLES
        ):
            raise RuntimeError(
                f"Unexpected clean length "
                f"{clean.shape[-1]} "
                f"for {clean_path}"
            )


        # ----------------------------------------------------
        # Load workshop noise.
        # ----------------------------------------------------

        noise, noise_sr = (
            torchaudio.load(
                str(noise_path)
            )
        )

        if noise_sr != TARGET_SAMPLE_RATE:
            raise RuntimeError(
                f"Unexpected noise sample rate: "
                f"{noise_sr} "
                f"for {noise_path}"
            )

        if noise.shape[0] != 1:
            raise RuntimeError(
                f"Noise is not mono: "
                f"{noise_path}"
            )

        if (
            noise.shape[-1]
            < TARGET_SAMPLES
        ):
            raise RuntimeError(
                f"Noise file too short: "
                f"{noise_path}"
            )


        # ----------------------------------------------------
        # Random 3-second crop from the selected noise file.
        # SAME crop is used for all three SNR levels.
        # ----------------------------------------------------

        max_start = (
            noise.shape[-1]
            - TARGET_SAMPLES
        )

        if max_start == 0:
            crop_start = 0
        else:
            crop_start = rng.randint(
                0,
                max_start,
            )

        crop_end = (
            crop_start
            + TARGET_SAMPLES
        )

        noise_crop = noise[
            ...,
            crop_start:crop_end
        ].float()

        clean = clean.float()


        # ----------------------------------------------------
        # Reject nearly silent noise crops.
        # ----------------------------------------------------

        clean_rms = rms(clean)
        noise_rms = rms(noise_crop)

        if noise_rms < 1e-6:
            raise RuntimeError(
                f"Selected noise crop is "
                f"nearly silent: {noise_path}"
            )


        # ----------------------------------------------------
        # Create one common base name.
        # ----------------------------------------------------

        base_name = (
            f"{safe_name(engine)}"
            f"_pure_{clip_index:04d}"
            f"_{safe_name(noise_class)}"
        )


        # ----------------------------------------------------
        # Save the raw selected noise crop ONCE.
        #
        # This is diagnostic only.
        # It is NOT the scaled noise used for each SNR.
        # ----------------------------------------------------

        raw_noise_path = (
            noise_debug_dir
            / f"{base_name}_raw_noise.wav"
        )

        torchaudio.save(
            str(raw_noise_path),
            noise_crop,
            TARGET_SAMPLE_RATE,
            encoding="PCM_S",
            bits_per_sample=16,
        )


        # ----------------------------------------------------
        # Generate +6, 0, -6 dB versions.
        # ----------------------------------------------------

        for snr_db in SNR_LEVELS:

            desired_noise_rms = (
                clean_rms
                / (
                    10
                    ** (
                        snr_db
                        / 20.0
                    )
                )
            )

            noise_scale = (
                desired_noise_rms
                / noise_rms.clamp(
                    min=1e-12
                )
            )

            scaled_noise = (
                noise_crop
                * noise_scale
            )

            noisy = (
                clean
                + scaled_noise
            )


            # -----------------------------------------------
            # If necessary, apply ONE COMMON gain to:
            #
            # clean target
            # noisy mixture
            # scaled noise
            #
            # This preserves:
            # noisy = clean + noise
            # and preserves the requested SNR.
            # -----------------------------------------------

            combined_peak = torch.max(
                torch.stack(
                    [
                        clean.abs().max(),
                        noisy.abs().max(),
                        scaled_noise.abs().max(),
                    ]
                )
            )

            common_gain = 1.0

            if combined_peak > PEAK_LIMIT:
                common_gain = (
                    PEAK_LIMIT
                    / combined_peak
                ).item()

            clean_final = (
                clean
                * common_gain
            )

            noise_final = (
                scaled_noise
                * common_gain
            )

            noisy_final = (
                noisy
                * common_gain
            )


            # -----------------------------------------------
            # Verify exact additive relationship.
            # -----------------------------------------------

            reconstruction_error = (
                noisy_final
                - (
                    clean_final
                    + noise_final
                )
            ).abs().max().item()

            if reconstruction_error > 1e-6:
                raise RuntimeError(
                    "Additive pair relationship "
                    "was not preserved."
                )


            # -----------------------------------------------
            # Verify achieved SNR after common gain.
            # -----------------------------------------------

            clean_final_rms = rms(
                clean_final
            )

            noise_final_rms = rms(
                noise_final
            )

            achieved_snr_db = (
                20
                * torch.log10(
                    clean_final_rms
                    / noise_final_rms.clamp(
                        min=1e-12
                    )
                )
            ).item()


            # -----------------------------------------------
            # File naming.
            # -----------------------------------------------

            snr_label = (
                f"p{int(snr_db)}"
                if snr_db >= 0
                else f"m{abs(int(snr_db))}"
            )

            pair_name = (
                f"{base_name}"
                f"_snr_{snr_label}"
                f"_pair_{pair_id:06d}"
            )

            noisy_output = (
                noisy_dir
                / f"{pair_name}_noisy.wav"
            )

            clean_output = (
                clean_dir
                / f"{pair_name}_clean.wav"
            )


            # -----------------------------------------------
            # Save paired WAVs.
            # -----------------------------------------------

            torchaudio.save(
                str(noisy_output),
                noisy_final,
                TARGET_SAMPLE_RATE,
                encoding="PCM_S",
                bits_per_sample=16,
            )

            torchaudio.save(
                str(clean_output),
                clean_final,
                TARGET_SAMPLE_RATE,
                encoding="PCM_S",
                bits_per_sample=16,
            )


            # -----------------------------------------------
            # Metadata.
            # -----------------------------------------------

            manifest_rows.append(
                {
                    "pair_id": pair_id,
                    "split": split,
                    "engine": engine,
                    "state": state,
                    "clean_clip_index": (
                        clip_index
                    ),
                    "noise_class": (
                        noise_class
                    ),
                    "snr_db_requested": (
                        snr_db
                    ),
                    "snr_db_achieved": (
                        achieved_snr_db
                    ),
                    "clean_source_path": (
                        str(clean_path)
                    ),
                    "noise_source_path": (
                        str(noise_path)
                    ),
                    "noise_crop_start_sample": (
                        crop_start
                    ),
                    "noise_crop_start_seconds": (
                        crop_start
                        / TARGET_SAMPLE_RATE
                    ),
                    "noise_scale_before_gain": (
                        float(
                            noise_scale.item()
                        )
                    ),
                    "common_gain": (
                        common_gain
                    ),
                    "clean_rms_before_mix": (
                        float(
                            clean_rms.item()
                        )
                    ),
                    "noise_rms_before_scale": (
                        float(
                            noise_rms.item()
                        )
                    ),
                    "clean_output_path": (
                        str(
                            clean_output.resolve()
                        )
                    ),
                    "noisy_output_path": (
                        str(
                            noisy_output.resolve()
                        )
                    ),
                }
            )

            pair_id += 1


# ============================================================
# Save master manifest.
# ============================================================

manifest_path = (
    output_root
    / "pairs_manifest.csv"
)

with manifest_path.open(
    "w",
    newline="",
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=list(
            manifest_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        manifest_rows
    )


# ============================================================
# Summary
# ============================================================

print()
print("=" * 70)
print("FINISHED")
print("=" * 70)

print(
    "Total pairs:",
    len(manifest_rows),
)

print(
    "Manifest:",
    manifest_path,
)

print(
    "Output root:",
    output_root,
)
