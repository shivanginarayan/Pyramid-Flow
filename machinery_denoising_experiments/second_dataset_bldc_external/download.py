"""Download CC-BY 4.0 Mendeley BLDC audio using saved public metadata."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
FOLDER_IDS = {
    "4a696c1e-0164-4694-bcb6-68f97c375f6d": ("Healthy", "M1"),
    "72d0ccc2-b03f-4a22-a92a-2a7b8f0c9bf5": ("Healthy", "M2"),
    "109cabda-d5d8-4ae2-ad8e-10c6de88b9d5": ("Healthy", "M3"),
    "21a95dba-1bdb-4c4e-97ae-21b78149dd24": ("Bearing", "M4"),
    "24820057-4c77-4603-919d-dad30bdf8083": ("Propeller", "M1"),
    "24a10afe-255a-4cbe-9c8c-508e19546283": ("Propeller", "M2"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    count = 0
    for folder_id, (condition, motor) in FOLDER_IDS.items():
        data = json.loads((HERE / "metadata" / f"bldc_{folder_id}.json").read_text())
        for item in data:
            name = item["filename"]
            if Path(name).name != name or not name.lower().endswith(".wav"):
                raise ValueError(f"Unexpected filename: {name}")
            details = item["content_details"]
            url = details["download_url"]
            if not url.startswith("https://data.mendeley.com/public-files/datasets/j4yr5fmhv4/files/"):
                raise ValueError("Unexpected download host")
            target = HERE / "recordings" / condition / motor / name
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = details["sha256_hash"]
            if not target.exists() or digest(target) != expected:
                tmp = target.with_suffix(".wav.part")
                try:
                    with urlopen(Request(url, headers={"User-Agent": "motor-research/1.0"}), timeout=60) as response:
                        tmp.write_bytes(response.read())
                    if digest(tmp) != expected:
                        raise ValueError(f"Checksum mismatch for {target}")
                    os.replace(str(tmp), str(target))
                finally:
                    if tmp.exists():
                        tmp.unlink()
            count += 1
            print(f"{count}: {condition}/{motor}/{name}", flush=True)
    if count != 43:
        raise ValueError(f"Expected 43 recordings, found {count}")
    print("All 43 original recording checksums match Mendeley metadata.")


if __name__ == "__main__":
    main()
