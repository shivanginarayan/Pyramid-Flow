import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed_dir", required=True)
    parser.add_argument("--caption_jsonl", required=True)
    parser.add_argument("--out_jsonl", required=True)
    args = parser.parse_args()

    packed_dir = Path(args.packed_dir)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Load captions by matching original stem prefix
    captions = {}
    with open(args.caption_jsonl, "r") as f:
        for line in f:
            row = json.loads(line)
            audio_path = Path(row.get("audio_path", row.get("wav_path", row.get("source_audio", ""))))
            caption = row.get("caption", row.get("text", "dog bark"))
            captions[audio_path.stem] = caption

    packed_files = sorted(packed_dir.glob("*.pt"))

    with open(out_jsonl, "w") as f:
        for pt in packed_files:
            stem = pt.stem.replace("_melvae_timechunk", "")

            caption = "dog bark"
            for k, v in captions.items():
                if k in stem or stem in k:
                    caption = v
                    break

            row = {
                "packed_audio_path": str(pt),
                "caption": caption,
            }
            f.write(json.dumps(row) + "\n")

    print("wrote:", out_jsonl)
    print("num files:", len(packed_files))


if __name__ == "__main__":
    main()