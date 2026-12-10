"""Experiment 1: standard spectral-subtraction DSP baseline."""
from pyroomacoustics.denoise.spectral_subtraction import apply_spectral_sub
from config import (
    SPECTRAL_SUB_NFFT,SPECTRAL_SUB_DB_REDUC,SPECTRAL_SUB_LOOKBACK,
    SPECTRAL_SUB_BETA,SPECTRAL_SUB_ALPHA
)
from common import load_pairs,evaluate_waveform_method

df = load_pairs('test')

def denoise(y):
    return apply_spectral_sub(
        y,
        nfft=SPECTRAL_SUB_NFFT,
        db_reduc=SPECTRAL_SUB_DB_REDUC,
        lookback=SPECTRAL_SUB_LOOKBACK,
        beta=SPECTRAL_SUB_BETA,
        alpha=SPECTRAL_SUB_ALPHA,
    )

evaluate_waveform_method(df,'01_spectral_subtraction',denoise)
