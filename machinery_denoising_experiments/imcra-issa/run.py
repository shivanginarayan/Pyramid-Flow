"""Evaluate IMCRA-ISSA on the existing held-out IDMT/DataSEC pairs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import evaluate_waveform_method, load_pairs
from imcra_issa import denoise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Run only the first N test mixtures; outputs go to imcra-issa/smoke.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    pairs = load_pairs("test")
    if len(pairs) != 159:
        raise RuntimeError(f"Expected 159 existing test mixtures, found {len(pairs)}")
    method = "imcra-issa"
    if args.limit is not None:
        pairs = pairs.head(args.limit).copy()
        method += "/smoke"
    print(f"Evaluating {len(pairs)} existing test pairs; no model training or noise mixing.")
    evaluate_waveform_method(pairs, method, denoise)


if __name__ == "__main__":
    main()
