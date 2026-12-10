import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old_jsonl", required=True)
    parser.add_argument("--packed_dir", required=True)
    parser.add_argument("--out_jsonl", required=True)
    args = parser.parse_args()

    old_jsonl = Path(args.old_jsonl)
    packed_dir = Path(args.packed_dir)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    packed_files = list(packed_dir.glob("*.pt"))

    if len(packed_files) == 0:
        raise ValueError(f"No .pt files found in {packed_dir}")

    with open(old_jsonl, "r") as f_in, open(out_jsonl, "w") as f_out:
        count = 0

        for line in f_in:
            row = json.loads(line)
            sample_id = row["sample_id"]

            matches = [p for p in packed_files if sample_id in p.name]

            if len(matches) == 0:
                print(f"[WARN] no packed file found for sample_id={sample_id}")
                continue

            packed_path = matches[0]

            new_row = {
                "sample_id": sample_id,
                "packed_audio_latent": str(packed_path),
                "packed_audio_mask": str(packed_path),
                "text": row["text"],
            }

            f_out.write(json.dumps(new_row) + "\n")
            count += 1

    print("wrote:", out_jsonl)
    print("num rows:", count)


if __name__ == "__main__":
    main()