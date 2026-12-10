"""Extract a declared first-18.75-second approximation of Liu et al.'s Data A."""

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import loadmat


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dataset_a_acoustic"
OUTPUT = HERE / "dataset_a_first_18_75s"
SAMPLE_RATE = 51200
SECONDS = 18.75
COUNT = int(SAMPLE_RATE * SECONDS)
FILES = (
    "0Nm_Normal.mat",
    "0Nm_BPFI_03.mat",
    "0Nm_BPFI_10.mat",
    "0Nm_BPFO_03.mat",
    "0Nm_BPFO_10.mat",
)


def main():
    if set(path.name for path in SOURCE.glob("*.mat")) != set(FILES):
        raise ValueError("Expected the five no-load acoustic files in the official acoustic archive")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    items = []
    for name in FILES:
        source = SOURCE / name
        signal = loadmat(source, squeeze_me=True, struct_as_record=False)["Signal"]
        values = np.asarray(signal.y_values.values, dtype=np.float64).reshape(-1)
        time_step = float(signal.x_values.increment)
        if len(values) != 3072000 or not np.isclose(time_step, 1 / SAMPLE_RATE, atol=1e-12, rtol=0):
            raise ValueError(f"Unexpected duration or sample rate: {source}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite acoustic samples: {source}")
        chosen = values[:COUNT].astype(np.float32)
        output = OUTPUT / source.with_suffix(".wav").name
        sf.write(output, chosen, SAMPLE_RATE, subtype="FLOAT")
        items.append(dict(
            source=str(source.resolve()), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source_samples=len(values), source_duration_seconds=len(values) / SAMPLE_RATE,
            source_first_timestamp_seconds=float(signal.x_values.start_value),
            selected_start_sample_inclusive=0, selected_end_sample_exclusive=COUNT,
            selected_duration_seconds=SECONDS, output=str(output.resolve()),
            output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        ))
        print(f"{name}: samples [0, {COUNT}) -> {output}")
    (OUTPUT / "selection.json").write_text(json.dumps({
        "source_dataset": "Jung et al., Mendeley Data v6, DOI 10.17632/ztmf3m7h5x.6",
        "selection_status": "Our declared approximation; authors' exact start and end points are unknown",
        "selection_rule": "First 18.75 seconds from each 60-second no-load acoustic recording",
        "sample_rate_hz": SAMPLE_RATE, "output_format": "32-bit floating-point WAV, original Pa values without normalization",
        "items": items,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
