from pathlib import Path
import pandas as pd

ROOT = Path(
    "~/Pyramid-Flow/results_machinery_audio"
).expanduser()

rows = []


def summarize_waveform_method(name, csv_path):
    df = pd.read_csv(csv_path)

    noisy = df["noisy_mel_mse"].mean()
    den = df["denoised_mel_mse"].mean()

    improved = int(
        (
            df["denoised_mel_mse"]
            < df["noisy_mel_mse"]
        ).sum()
    )

    return {
        "Method": name,
        "N": len(df),
        "Noisy MSE": noisy,
        "Denoised MSE": den,
        "Error reduction %": (
            1 - den / noisy
        ) * 100,
        "Samples improved": improved,
        "Percent improved": (
            improved / len(df)
        ) * 100,
    }


# ------------------------------------------------------------
# 1. Spectral subtraction
# ------------------------------------------------------------

rows.append(
    summarize_waveform_method(
        "Spectral subtraction",
        ROOT
        / "01_spectral_subtraction"
        / "results.csv",
    )
)


# ------------------------------------------------------------
# 2. Iterative Wiener
# ------------------------------------------------------------

rows.append(
    summarize_waveform_method(
        "Iterative Wiener",
        ROOT
        / "02_iterative_wiener"
        / "results.csv",
    )
)


# ------------------------------------------------------------
# 3. Existing 50-epoch learned denoiser
# ------------------------------------------------------------

rows.append(
    summarize_waveform_method(
        "50-epoch CNN denoiser",
        ROOT
        / "03_autoencoder"
        / "results.csv",
    )
)


# ------------------------------------------------------------
# 4. Paper-style autoencoder
# ------------------------------------------------------------

rows.append(
    summarize_waveform_method(
        "Paper-style autoencoder",
        ROOT
        / "03b_paper_autoencoder"
        / "results.csv",
    )
)


# ------------------------------------------------------------
# 5. Pyramidal Flow
# ------------------------------------------------------------

pf = pd.read_csv(
    ROOT
    / "04_pyramidal_flow"
    / "test_results.csv"
)

pf_noisy = pf["baseline_mse"].mean()
pf_den = pf["predicted_mse"].mean()

pf_improved = int(
    pf["improved"].sum()
)

rows.append(
    {
        "Method": "Pyramidal Flow",
        "N": len(pf),
        "Noisy MSE": pf_noisy,
        "Denoised MSE": pf_den,
        "Error reduction %": (
            1 - pf_den / pf_noisy
        ) * 100,
        "Samples improved": pf_improved,
        "Percent improved": (
            pf_improved / len(pf)
        ) * 100,
    }
)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

comparison = pd.DataFrame(rows)

csv_path = (
    ROOT
    / "06_comparison"
    / "final_comparison.csv"
)

txt_path = (
    ROOT
    / "06_comparison"
    / "final_comparison.txt"
)

comparison.to_csv(
    csv_path,
    index=False,
)


display = comparison.copy()

for col in [
    "Noisy MSE",
    "Denoised MSE",
    "Error reduction %",
    "Percent improved",
]:
    display[col] = display[col].map(
        lambda x: f"{x:.3f}"
    )


table = display.to_string(
    index=False
)


header = """MACHINERY AUDIO DENOISING
FINAL TEST COMPARISON

Same 159 test samples.
Same TorchAudio normalized log-mel evaluation frontend.
Same normalization statistics.

Notes:
- "50-epoch CNN denoiser" is our earlier learned baseline.
- "Paper-style autoencoder" follows the literature architecture/training protocol
  adapted to our IDMT + DataSEC benchmark.
- Lower denoised MSE is better.
- Error reduction is relative reduction from the same noisy baseline.

"""

txt_path.write_text(
    header
    + table
    + "\n"
)


print(header)
print(table)
print()
print("Saved:")
print(csv_path)
print(txt_path)
