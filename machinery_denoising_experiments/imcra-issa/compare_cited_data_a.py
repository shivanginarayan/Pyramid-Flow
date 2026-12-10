"""Score the source-informed IMCRA-ISSA variants on the fixed Data A split."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from compare_data_a_snr import (DATA, OUTPUT as LEGACY_OUTPUT, RUN, SAMPLE_RATE,
                                MelCodec, read_audio, segmental_snr, waveform_snr)
from imcra_issa_cited import Settings, denoise


OUTPUT = RUN / "data_a_cited_imcra_comparison"
VARIANTS = {
    "imcra_issa_cited_adaptive_s5": Settings(),
    "imcra_issa_cited_fixed_alpha5": replace(Settings(), alpha_mode="fixed"),
}


def main():
    torch.set_num_threads(1)
    manifest = pd.read_csv(DATA / "mel_pairs_manifest.csv")
    test = manifest[manifest.split == "test"].sort_values("pair_id")
    legacy = pd.read_csv(LEGACY_OUTPUT / "per_pair.csv")
    assert len(test) == 90 and test.pair_id.nunique() == 90
    assert set(test.pair_id) == set(legacy.pair_id)
    stats = json.loads((DATA / "mel_normalization_stats.json").read_text())
    codec = MelCodec(stats["global_mean"], stats["global_std"])
    OUTPUT.mkdir(exist_ok=True)
    rows = [legacy]
    for method, settings in VARIANTS.items():
        wav_dir = OUTPUT / method
        wav_dir.mkdir(exist_ok=True)
        variant_rows = []
        with torch.inference_mode():
            for index, row in enumerate(test.itertuples(), 1):
                pair_id = int(row.pair_id)
                clean, noisy = read_audio(row.clean_wav), read_audio(row.noisy_wav)
                estimate = denoise(noisy, settings)
                wav_path = wav_dir / f"pair_{pair_id:06d}.wav"
                sf.write(wav_path, estimate, SAMPLE_RATE, subtype="FLOAT")
                variant_rows.append(dict(
                    pair_id=pair_id, clip_id=row.clip_id, state=row.state,
                    target_snr_db=float(row.snr_db), method=method,
                    waveform_snr_db=waveform_snr(clean, estimate),
                    segmental_snr_db=segmental_snr(clean, estimate),
                    normalized_logmel_mse=float(torch.mean(
                        (codec.encode(estimate) - codec.encode(clean)) ** 2)),
                    direct_pf_logmel_mse=np.nan,
                    noisy_mel_roundtrip_snr_db=np.nan,
                    clean_mel_roundtrip_snr_db=np.nan,
                    clean_wav=row.clean_wav, noisy_wav=row.noisy_wav,
                    output_wav=str(wav_path),
                ))
                if index % 10 == 0:
                    print(f"{method}: {index}/90", flush=True)
        rows.append(pd.DataFrame(variant_rows))
    results = pd.concat(rows, ignore_index=True)
    if results.groupby("method").pair_id.nunique().ne(90).any():
        raise ValueError("Incomplete same-pair comparison")
    results.to_csv(OUTPUT / "per_pair.csv", index=False)
    fields = dict(n=("pair_id", "size"), waveform_snr_db=("waveform_snr_db", "mean"),
                  segmental_snr_db=("segmental_snr_db", "mean"),
                  normalized_logmel_mse=("normalized_logmel_mse", "mean"))
    summary = results.groupby("method", as_index=False).agg(**fields)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    results.groupby(["target_snr_db", "method"], as_index=False).agg(**fields).to_csv(
        OUTPUT / "by_snr.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "manifest_sha256": hashlib.sha256((DATA / "mel_pairs_manifest.csv").read_bytes()).hexdigest(),
        "comparison": "90 identical held-out 3-second Data A Gaussian-noise mixtures",
        "legacy_rows": str(LEGACY_OUTPUT / "per_pair.csv"),
        "variants": {name: asdict(value) for name, value in VARIANTS.items()},
        "metrics": "Same waveform, 1024-sample segmental, and normalized log-Mel metrics as compare_data_a_snr.py",
        "warning": "Source-informed reproduction, not the authors' code or excerpts; two variants are exploratory sensitivity analyses, not test-selected winners.",
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
