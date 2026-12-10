import subprocess
from pathlib import Path


pred_dir = Path("finetune_data/bark/predicted_clean_bark_latents")
out_dir = Path("outputs/denoised_bark_outputs")
out_dir.mkdir(parents=True, exist_ok=True)

mel_vae_ckpt = "outputs/small_mel_vae_folder.pt"
decoder_script = "training/decode_melvae_timechunk_to_audio.py"

pred_files = sorted(pred_dir.glob("*_predicted_clean.pt"))

print(f"Found predicted files: {len(pred_files)}")

if len(pred_files) == 0:
    raise RuntimeError(f"No predicted files found in {pred_dir}")

for pred_file in pred_files:
    sample_id = pred_file.name.replace("_predicted_clean.pt", "")
    out_wav = out_dir / f"{sample_id}_denoised.wav"

    cmd = [
        "python",
        decoder_script,
        "--packed_pt",
        str(pred_file),
        "--mel_vae_ckpt",
        mel_vae_ckpt,
        "--output_wav",
        str(out_wav),
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

print("Done decoding denoised bark outputs.")
