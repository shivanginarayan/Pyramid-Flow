"""Documented reproduction of Liu et al.'s IMCRA-ISSA waveform denoiser.

This is a reproduction, not the authors' implementation. See README.md for
paper-specified choices, required assumptions, and the ambiguity in Eq. (12).
No clean reference or separate noise recording is used by ``denoise``.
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
    frequency_smoothing_bins: int = 5
    temporal_smoothing: float = 0.8
    minimum_window_seconds: float = 1.0
    minimum_bias: float = 1.5
    gamma_0: float = 4.6
    xi_0: float = 1.67
    gamma_1: float = 3.0
    noise_smoothing: float = 0.8
    prior_smoothing: float = 0.98
    alpha_0: float = 5.0
    alpha_snr_slope: float = 20.0
    alpha_min: float = 1.0
    alpha_max: float = 6.0
    beta: float = 0.0001


def _causal_smooth(values: np.ndarray, coefficient: float) -> np.ndarray:
    result = np.empty_like(values)
    result[:, 0] = values[:, 0]
    for t in range(1, values.shape[1]):
        result[:, t] = coefficient * result[:, t - 1] + (1 - coefficient) * values[:, t]
    return result


def _causal_minimum(values: np.ndarray, frames: int) -> np.ndarray:
    # Odd-size filter centered ``origin`` frames in the past is causal.
    size = max(3, 2 * (frames // 2) + 1)
    return minimum_filter1d(
        values, size=size, axis=1, origin=size // 2, mode="nearest"
    )


def denoise(waveform: np.ndarray, settings: Settings = Settings()) -> np.ndarray:
    """Denoise one mono waveform, retaining its sample count and sample scale."""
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
        y,
        fs=settings.sample_rate,
        window="hann",
        nperseg=settings.n_fft,
        noverlap=settings.n_fft - settings.hop_length,
        nfft=settings.n_fft,
        boundary="zeros",
        padded=True,
    )
    power = np.abs(spectrum) ** 2
    eps = max(1e-12 * float(np.max(power)), 1e-20)

    # Paper Eqs. (2)-(6): first frequency/time smoothing, then minimum tracking.
    weights = np.hamming(settings.frequency_smoothing_bins).astype(np.float64)
    weights /= weights.sum()
    first_frequency = convolve1d(power, weights, axis=0, mode="nearest")
    first_smooth = _causal_smooth(first_frequency, settings.temporal_smoothing)
    min_frames = int(round(settings.minimum_window_seconds * settings.sample_rate / settings.hop_length))
    first_min = _causal_minimum(first_smooth, min_frames)
    first_denominator = settings.minimum_bias * np.maximum(first_min, eps)
    gamma_min = power / first_denominator
    xi_min = first_smooth / first_denominator
    noise_absent = (gamma_min < settings.gamma_0) & (xi_min < settings.xi_0)

    # Paper Eqs. (7)-(11): exclude bins carrying likely machinery signal.
    weighted_power = convolve1d(power * noise_absent, weights, axis=0, mode="nearest")
    weighted_mask = convolve1d(noise_absent.astype(np.float64), weights, axis=0, mode="nearest")
    second_frequency = np.empty_like(power)
    for t in range(power.shape[1]):
        fallback = first_frequency[:, 0] if t == 0 else second_frequency[:, t - 1]
        second_frequency[:, t] = np.divide(
            weighted_power[:, t], weighted_mask[:, t],
            out=fallback.copy(), where=weighted_mask[:, t] > eps,
        )
    second_smooth = _causal_smooth(second_frequency, settings.temporal_smoothing)
    second_min = _causal_minimum(second_smooth, min_frames)
    second_denominator = settings.minimum_bias * np.maximum(second_min, eps)
    second_gamma = power / second_denominator
    second_xi = second_smooth / second_denominator

    q_absent = np.zeros_like(power)
    eligible = second_xi < settings.xi_0
    q_absent[eligible & (second_gamma <= 1)] = 1.0
    intermediate = eligible & (second_gamma > 1) & (second_gamma < settings.gamma_1)
    q_absent[intermediate] = (
        (settings.gamma_1 - second_gamma[intermediate]) / (settings.gamma_1 - 1)
    )

    # The paper refers to the IMCRA signal-presence probability and adaptive
    # noise smoothing, but omits their formulas. Here we use the standard
    # Bayesian complex-Gaussian probability and a decision-directed prior.
    noise_power = np.maximum(first_frequency[:, 0], eps)
    previous_clean_power = np.zeros_like(noise_power)
    enhanced = np.empty_like(spectrum)
    for t in range(power.shape[1]):
        noisy_power = power[:, t]
        posterior_snr = noisy_power / np.maximum(noise_power, eps)
        prior_snr = (
            settings.prior_smoothing * previous_clean_power / np.maximum(noise_power, eps)
            + (1 - settings.prior_smoothing) * np.maximum(posterior_snr - 1, 0)
        )
        prior_snr = np.maximum(prior_snr, 1e-6)
        likelihood_ratio = np.exp(
            np.clip(posterior_snr * prior_snr / (1 + prior_snr), 0, 60)
        ) / (1 + prior_snr)
        q = q_absent[:, t]
        presence = (1 - q) * likelihood_ratio / (
            q + (1 - q) * likelihood_ratio + eps
        )
        smoothing = settings.noise_smoothing + (1 - settings.noise_smoothing) * presence
        noise_power = np.maximum(
            smoothing * noise_power + (1 - smoothing) * noisy_power, eps
        )

        # Paper Eq. (14): alpha = alpha_0 - SNR / slope. The paper reports
        # alpha=5, but gives no slope or clamping range; see README.md.
        frame_snr = 10 * np.log10(
            max(float(np.sum(noisy_power) / np.sum(noise_power) - 1), 1e-6)
        )
        frame_snr = float(np.clip(frame_snr, -20, 20))
        alpha = float(np.clip(
            settings.alpha_0 - frame_snr / settings.alpha_snr_slope,
            settings.alpha_min, settings.alpha_max,
        ))

        # Paper Eq. (12) prints a branch order that would produce negative
        # power. Use the standard nonnegative spectral floor instead.
        clean_power = np.maximum(noisy_power - alpha * noise_power, settings.beta * noise_power)
        previous_clean_power = clean_power
        enhanced[:, t] = np.sqrt(clean_power) * np.exp(1j * np.angle(spectrum[:, t]))

    _, reconstructed = istft(
        enhanced,
        fs=settings.sample_rate,
        window="hann",
        nperseg=settings.n_fft,
        noverlap=settings.n_fft - settings.hop_length,
        nfft=settings.n_fft,
        input_onesided=True,
        boundary=True,
    )
    result = np.zeros(len(y), dtype=np.float32)
    count = min(len(y), len(reconstructed))
    result[:count] = reconstructed[:count].astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ArithmeticError("Denoiser produced non-finite samples")
    return result
