"""Run OSA and MCRA-OSA on the existing 159 paired IDMT test mixtures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import evaluate_waveform_method, load_pairs
from paper_comparators import denoise


def main():
    pairs = load_pairs("test")
    if len(pairs) != 159:
        raise RuntimeError(f"Expected 159 existing test mixtures, found {len(pairs)}")
    for method in ("osa", "mcra_osa"):
        print(f"Evaluating {method} on {len(pairs)} existing test pairs", flush=True)
        evaluate_waveform_method(
            pairs, f"imcra-issa/{method}",
            lambda noisy, method=method: denoise(noisy, method),
        )


if __name__ == "__main__":
    main()
