import argparse
import json
from pathlib import Path


def get_sample_id_from_latent_name(path: Path):
    """
    The clean and noisy packed latent filenames should match because
    noisy WAVs were saved using the same original WAV filenames.

    Example:
    abc_123_melvae_timechunk.pt

    We remove the known suffix to get the sample id.
    """
    name = path.name

    suffix = "_melvae_timechunk.pt"
    if name.endswith(suffix):
        return name[: -len(suffix)]

    # fallback
    return path.stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_latent_dir", required=True)
    parser.add_argument("--noisy_latent_dir", required=True)
    parser.add_argument("--out_jsonl", required=True)
    args = parser.parse_args()

    clean_latent_dir = Path(args.clean_latent_dir)
    noisy_latent_dir = Path(args.noisy_latent_dir)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    clean_files = sorted(clean_latent_dir.glob("*.pt"))
    noisy_files = sorted(noisy_latent_dir.glob("*.pt"))

    clean_by_name = {p.name: p for p in clean_files}
    noisy_by_name = {p.name: p for p in noisy_files}

    common_names = sorted(set(clean_by_name.keys()) & set(noisy_by_name.keys()))

    print(f"Clean latent files: {len(clean_files)}")
    print(f"Noisy latent files: {len(noisy_files)}")
    print(f"Matched files: {len(common_names)}")

    if len(common_names) == 0:
        raise RuntimeError(
            "No matching clean/noisy latent filenames found. "
            "Check that noisy WAVs kept the same filenames as clean WAVs."
        )

    rows = []

    for name in common_names:
        clean_path = clean_by_name[name]
        noisy_path = noisy_by_name[name]
        sample_id = get_sample_id_from_latent_name(clean_path)

        rows.append(
            {
                "sample_id": sample_id,
                "clean_packed_audio_latent": str(clean_path),
                "noisy_packed_audio_latent": str(noisy_path),
                "text": "Denoise the dog bark audio and recover the clean sound.",
            }
        )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"wrote: {out_jsonl}")
    print(f"num rows: {len(rows)}")


if __name__ == "__main__":
    main()
