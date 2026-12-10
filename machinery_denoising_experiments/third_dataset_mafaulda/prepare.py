"""Select speed-disjoint MaFaulDa sources and create workshop-noise mixtures."""
import csv
import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOISE_MANIFEST = ROOT / "finetune_data/idmt_datasec_pairs/pairs_manifest.csv"
STATS = ROOT / "finetune_data/idmt_datasec_pairs/mel_normalization_stats.json"
ARCHIVES = {"normal": HERE / "archives/normal.tgz",
            "misalignment": HERE / "archives/horizontal-misalignment.tgz"}
ROLE_BINS = {"train": {2, 5, 8, 11}, "validation": {3, 7},
             "calibration": {4, 9}, "test": {6, 10, 12}}
NOISE_CLASSES = ("air compressor", "drill", "grinder", "jackhammer", "saw")
SNRS = (-6, 0, 6)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ranked(value):
    return digest(("mafaulda-seed-42:" + value).encode())


def role_for_bin(speed_bin):
    return next((role for role, bins in ROLE_BINS.items() if speed_bin in bins), None)


def select_sources():
    """Use at most three recordings per class and five-Hz speed band."""
    buckets = defaultdict(list)
    for label, archive in ARCHIVES.items():
        with tarfile.open(archive, "r:gz") as tar:
            seen_fault_group = False
            for member in tar:
                # The official archive orders the 1.5 mm group first. The
                # narrow fixed-severity pilot needs no later fault groups.
                if label == "misalignment":
                    in_group = member.name.startswith("horizontal-misalignment/1.5mm/")
                    if seen_fault_group and not in_group:
                        break
                    if not in_group:
                        continue
                if not member.isfile() or not member.name.lower().endswith(".csv"):
                    continue
                if label == "misalignment":
                    seen_fault_group = True
                try:
                    hz = float(Path(member.name).stem)
                except ValueError as exc:
                    raise ValueError(f"Unexpected filename {member.name}") from exc
                bin_id = int(hz // 5)
                role = role_for_bin(bin_id)
                if role is not None:
                    buckets[(label, bin_id)].append((ranked(member.name), member.name, hz, role))
    chosen = {}
    for (label, bin_id), entries in sorted(buckets.items()):
        for _, member_name, hz, role in sorted(entries)[:3]:
            chosen[(label, member_name)] = dict(condition=label, member=member_name,
                                               frequency_hz=hz, speed_bin=bin_id, role=role)
    for role in ROLE_BINS:
        for label in ARCHIVES:
            count = sum(item["role"] == role and item["condition"] == label for item in chosen.values())
            if count < 3:
                raise ValueError(f"Too few {label} recordings for {role}: {count}")
    return chosen


def noise_choices():
    table = pd.read_csv(NOISE_MANIFEST)
    options = {}
    for kind in NOISE_CLASSES:
        train = sorted(table[(table.split == "train") & (table.noise_class == kind)].noise_source_path.unique())
        validation = sorted(table[(table.split == "validation") & (table.noise_class == kind)].noise_source_path.unique())
        test = sorted(table[(table.split == "test") & (table.noise_class == kind)].noise_source_path.unique())
        options[kind] = dict(train=train, validation=validation[::2], calibration=validation[1::2], test=test)
        if any(not value for value in options[kind].values()):
            raise ValueError(f"Insufficient disjoint noise files for {kind}")
        seen = [set(value) for value in options[kind].values()]
        if any(seen[i] & seen[j] for i in range(4) for j in range(i + 1, 4)):
            raise ValueError(f"Noise sources overlap roles for {kind}")
    return options


def main():
    torch.set_num_threads(4)
    chosen = select_sources()
    options = noise_choices()
    norm = json.loads(STATS.read_text())
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=44100, n_fft=2048,
                                                hop_length=512, n_mels=128, power=2)
    rng = np.random.RandomState(42)
    noise_cache = {}
    noise_hash = {}
    out = HERE / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    index = 0
    for label, archive in ARCHIVES.items():
        remaining = {key for key in chosen if key[0] == label}
        # Stream members, never extract file paths from the archive to disk.
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                key = (label, member.name)
                if key not in remaining:
                    continue
                info = chosen[key]
                blob = tar.extractfile(member).read()
                values = np.loadtxt(io.BytesIO(blob), delimiter=",", usecols=(7,),
                                    max_rows=150000, dtype=np.float32)
                if len(values) != 150000 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid microphone data in {member.name}")
                clean = torchaudio.functional.resample(torch.from_numpy(values), 50000, 44100)
                kind = NOISE_CLASSES[int(rng.randint(len(NOISE_CLASSES)))]
                available = options[kind][info["role"]]
                noise_path = available[int(rng.randint(len(available)))]
                if noise_path not in noise_cache:
                    sound, rate = torchaudio.load(noise_path)
                    sound = sound.mean(0)
                    if rate != 44100:
                        sound = torchaudio.functional.resample(sound, rate, 44100)
                    noise_cache[noise_path] = sound
                    noise_hash[noise_path] = digest(Path(noise_path).read_bytes())
                noise = noise_cache[noise_path]
                if len(noise) < len(clean):
                    raise ValueError(f"Noise too short {noise_path}")
                start = int(rng.randint(len(noise) - len(clean) + 1))
                noise = noise[start:start + len(clean)]
                signal_rms = clean.square().mean().sqrt()
                noise_rms = noise.square().mean().sqrt()
                if min(float(signal_rms), float(noise_rms)) < 1e-8:
                    raise ValueError(f"Silent source or noise: {member.name}")
                for snr in SNRS:
                    scaled = noise * (signal_rms / (noise_rms * (10 ** (snr / 20))))
                    mixture = clean + scaled
                    peak = max(float(clean.abs().max()), float(mixture.abs().max()))
                    gain = min(1.0, 0.99 / max(peak, 1e-8))
                    def encode(signal):
                        z = (torch.log(mel(signal) + 1e-6) - norm["global_mean"]) / norm["global_std"]
                        if z.shape != (128, 259) or not torch.isfinite(z).all():
                            raise ValueError(f"Invalid Mel for {member.name}")
                        return z
                    pair_id = len(rows)
                    tensor_path = out / f"pair_{pair_id:04d}.pt"
                    torch.save(dict(clean=encode(clean * gain), noisy=encode(mixture * gain)), tensor_path)
                    rows.append(dict(pair_id=pair_id, source_id=index, condition=label, role=info["role"],
                        archive=archive.name, member=member.name, original_sha256=digest(blob),
                        frequency_hz=info["frequency_hz"], speed_bin=info["speed_bin"],
                        noise_class=kind, noise_source_path=noise_path,
                        noise_source_sha256=noise_hash[noise_path], noise_start_sample=start,
                        snr_db=snr, common_gain=gain, tensor_path=str(tensor_path)))
                index += 1
                remaining.remove(key)
                print(f"Prepared {index}/{len(chosen)} source recordings", flush=True)
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Archive incomplete: {len(remaining)} selected sources missing")
    if index != len(chosen):
        raise ValueError("Archive missing selected recordings")
    with (HERE / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(pd.DataFrame(rows).groupby(["role", "condition"]).source_id.nunique().to_string(), flush=True)


if __name__ == "__main__":
    main()
