import json
from pathlib import Path


bark_root = Path(__file__).resolve().parent.parent / "finetune_data" / "bark"

# packed_jsonl = bark_root / "bark_audio_packed_for_pyramidal" / "packed_audio_metadata.jsonl"
packed_jsonl = bark_root / "bark_audio_packed_direct_24x40" / "packed_audio_metadata.jsonl"
# out_jsonl = bark_root / "bark_text_packed_audio_training.jsonl"
out_jsonl = bark_root / "bark_text_packed_audio_training_direct24.jsonl"

candidate_text_files = [
    bark_root / "annotations" / "bark_qwen_audio_captions.jsonl",
    bark_root / "annotations" / "bark_text_audio_latents.jsonl",
    bark_root / "annotations" / "bark_text_audio_latents.json",
    bark_root / "annotations" / "bark_paired_latents.jsonl",
    bark_root / "annotations" / "bark_text_annotations.jsonl",
    bark_root / "annotations" / "bark_annotations.jsonl",
]

text_file = bark_root / "annotations" / "bark_qwen_audio_captions.jsonl"
for path in candidate_text_files:
    if path.exists():
        text_file = path
        break

if text_file is None:
    raise FileNotFoundError(
        "Could not find a text annotation file. Checked:\\n" +
        "\\n".join(str(p) for p in candidate_text_files)
    )

print(f"Using text file: {text_file}")
print(f"Using packed metadata: {packed_jsonl}")

text_map = {}

def infer_sample_id(row):
    sample_id = row.get("sample_id")
    if sample_id:
        return sample_id.replace("_dacvae_latent", "")
    if "audio_latent" in row:
        return Path(row["audio_latent"]).stem.replace("_dacvae_latent", "")
    if "video_latent" in row:
        return Path(row["video_latent"]).stem
    if "packed_audio_latent" in row:
        return Path(row["packed_audio_latent"]).stem.replace("_packed_pf", "").replace("_dacvae_latent", "")
    return None

# read text annotations
if text_file.suffix == ".jsonl":
    with text_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = infer_sample_id(row)
            if sample_id is None:
                continue
            sample_id = sample_id.replace("_dacvae_latent", "")
            text = row.get("text") or row.get("caption") or row.get("prompt") or "dog bark"
            text_map[sample_id] = text
else:
    with text_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        for row in data:
            sample_id = infer_sample_id(row)
            if sample_id is None:
                continue
            sample_id = sample_id.replace("_dacvae_latent", "")
            text = row.get("text") or row.get("caption") or row.get("prompt") or "dog bark"
            text_map[sample_id] = text
    elif isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                text = value.get("text") or value.get("caption") or value.get("prompt") or "dog bark"
            else:
                text = str(value)
            text_map[key.replace("_dacvae_latent", "")] = text

rows = []
with packed_jsonl.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sample_id = row["sample_id"].replace("_dacvae_latent", "")

        rows.append({
            "sample_id": sample_id,
            "packed_audio_latent": row["packed_pf"],
            "packed_audio_mask": row["mask"],
            "text": text_map.get(sample_id, "dog bark"),
        })

out_jsonl.parent.mkdir(parents=True, exist_ok=True)
with out_jsonl.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print(f"Saved training jsonl: {out_jsonl}")
print(f"Total rows: {len(rows)}")
