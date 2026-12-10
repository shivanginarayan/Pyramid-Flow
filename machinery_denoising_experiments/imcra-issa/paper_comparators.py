"""Documented OSA and MCRA-OSA reproductions for the paper comparison.

The Liu et al. paper names these methods but does not provide complete
baseline settings. See README.md before interpreting the results.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d, minimum_filter1d
from scipy.signal import istft, stft


@dataclass(frozen=True)
class Settings:
    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 512
    alpha: float = 5.0
    beta: float = 0.0001
    noise_quantile: float = 0.20
    frequency_smoothing_bins: int = 5
    temporal_smoothing: float = 0.8
    minimum_window_seconds: float = 1.0
    minimum_bias: float = 1.5
    presence_threshold: float = 3.0
    presence_smoothing: float = 0.2
    noise_smoothing: float = 0.8


def _mcra_noise_power(power: np.ndarray, settings: Settings, eps: float) -> np.ndarray:
    """One-pass MCRA with minimum-ratio signal-presence control."""
    weights = np.hamming(settings.frequency_smoothing_bins).astype(np.float64)
    weights /= weights.sum()
    frequency_smoothed = convolve1d(power, weights, axis=0, mode="nearest")
    smoothed = np.empty_like(power)
    smoothed[:, 0] = frequency_smoothed[:, 0]
    for t in range(1, power.shape[1]):
        smoothed[:, t] = (
            settings.temporal_smoothing * smoothed[:, t - 1]
            + (1 - settings.temporal_smoothing) * frequency_smoothed[:, t]
        )

    min_frames = int(round(
        settings.minimum_window_seconds * settings.sample_rate / settings.hop_length
    ))
    size = max(3, 2 * (min_frames // 2) + 1)
    minimum = minimum_filter1d(
        smoothed, size=size, axis=1, origin=size // 2, mode="nearest"
    )
    present = (smoothed / (settings.minimum_bias * np.maximum(minimum, eps))) > settings.presence_threshold

    noise = np.empty_like(power)
    noise[:, 0] = np.maximum(frequency_smoothed[:, 0], eps)
    presence_probability = np.zeros(power.shape[0], dtype=np.float64)
    for t in range(1, power.shape[1]):
        presence_probability = (
            settings.presence_smoothing * presence_probability
            + (1 - settings.presence_smoothing) * present[:, t]
        )
        smoothing = (
            settings.noise_smoothing
            + (1 - settings.noise_smoothing) * presence_probability
        )
        noise[:, t] = np.maximum(
            smoothing * noise[:, t - 1]
            + (1 - smoothing) * power[:, t], eps
        )
    return noise


def denoise(waveform: np.ndarray, method: str, settings: Settings = Settings()) -> np.ndarray:
    """Apply OSA or MCRA-OSA to one noisy mono waveform."""
    if method not in {"osa", "mcra_osa"}:
        raise ValueError(f"Unknown method: {method}")
    y = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(y)):
        raise ValueError("Waveform contains non-finite values")
    if len(y) == 0:
        return np.empty(0, dtype=np.float32)
    if not np.any(y):
        return np.zeros(len(y), dtype=np.float32)
    if settings.frequency_smoothing_bins < 3 or settings.frequency_smoothing_bins % 2 != 1:
        raise ValueError("frequency_smoothing_bins must be odd and at least 3")

    _, _, spectrum = stft(
        y, fs=settings.sample_rate, window="hann",
        nperseg=settings.n_fft,
        noverlap=settings.n_fft - settings.hop_length,
        nfft=settings.n_fft, boundary="zeros", padded=True,
    )
    power = np.abs(spectrum) ** 2
    eps = max(1e-12 * float(np.max(power)), 1e-20)

    if method == "osa":
        # Fixed estimate from low-energy frames of this noisy clip only.
        noise_power = np.maximum(
            np.quantile(power, settings.noise_quantile, axis=1, keepdims=True), eps
        )
    else:
        noise_power = _mcra_noise_power(power, settings, eps)

    enhanced_power = np.maximum(
        power - settings.alpha * noise_power,
        settings.beta * noise_power,
    )
    enhanced = np.sqrt(enhanced_power) * np.exp(1j * np.angle(spectrum))
    _, reconstructed = istft(
        enhanced, fs=settings.sample_rate, window="hann",
        nperseg=settings.n_fft,
        noverlap=settings.n_fft - settings.hop_length,
        nfft=settings.n_fft, input_onesided=True, boundary=True,
    )
    result = np.zeros(len(y), dtype=np.float32)
    count = min(len(y), len(reconstructed))
    result[:count] = reconstructed[:count].astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ArithmeticError("Denoiser produced non-finite samples")
    return result
