"""
Experiment 2: iterative-Wiener library baseline.

Caution: pyroomacoustics' implementation is based on Lim & Oppenheim (1978)
and uses LPC / speech-vs-noise activity logic. Report it as a published
library baseline, not a machinery-specialized Wiener filter.
"""
from pyroomacoustics.denoise.iterative_wiener import apply_iterative_wiener
from config import (
    WIENER_FRAME_LEN,WIENER_LPC_ORDER,WIENER_ITERATIONS,
    WIENER_ALPHA,WIENER_THRESH
)
from common import load_pairs,evaluate_waveform_method

df = load_pairs('test')

def denoise(y):
    return apply_iterative_wiener(
        y,
        frame_len=WIENER_FRAME_LEN,
        lpc_order=WIENER_LPC_ORDER,
        iterations=WIENER_ITERATIONS,
        alpha=WIENER_ALPHA,
        thresh=WIENER_THRESH,
    )

evaluate_waveform_method(df,'02_iterative_wiener',denoise)
