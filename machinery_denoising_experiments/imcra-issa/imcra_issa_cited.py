"""Source-informed IMCRA noise estimation followed by Liu et al. ISSA.

This is an independent implementation, not the authors' released code. See
paper_informed/README.md for the origin and limits of every setting.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import istft, stft
from scipy.special import exp1


@dataclass(frozen=True)
class Settings:
    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 512
    first_smoothing: float = 0.9
    noise_smoothing: float = 0.85
    prior_smoothing: float = 0.92
    subwindows: int = 8
    frames_per_subwindow: int = 11
    minimum_bias: float = 1.66
    noise_bias: float = 1.47
    gamma_0: float = 4.6
    xi_0: float = 1.67
    gamma_1: float = 3.0
    alpha_0: float = 5.0
    alpha_snr_slope: float = 5.0
    alpha_mode: str = "adaptive"  # "fixed" is an explicit sensitivity run.
    alpha_min: float = 1.0
    alpha_max: float = 6.0
    spectral_floor: float = 0.0001


class _MinimumTracker:
    """Causal current-subwindow and completed-subwindow minima."""

    def __init__(self, first, subwindows, frames_per_subwindow):
        self.completed = []
        self.current = first.copy()
        self.frames = 0
        self.subwindows = subwindows
        self.frames_per_subwindow = frames_per_subwindow

    def update(self, frame):
        self.current = np.minimum(self.current, frame)
        self.frames += 1
        if self.frames >= self.frames_per_subwindow:
            self.completed.append(self.current.copy())
            self.completed = (self.completed[-(self.subwindows - 1):]
                              if self.subwindows > 1 else [])
            self.current = frame.copy()
            self.frames = 0
        candidates = self.completed + [self.current]
        return np.minimum.reduce(candidates)


def _smooth_frequency(power):
    # Three-bin raised-cosine weights; boundary replication is our choice.
    return convolve1d(power, np.array([0.25, 0.5, 0.25]), mode="nearest")


def _prior_absence(gamma, xi, settings):
    q = np.zeros_like(gamma)
    eligible = xi < settings.xi_0
    q[eligible & (gamma <= 1)] = 1
    middle = eligible & (gamma > 1) & (gamma < settings.gamma_1)
    q[middle] = (settings.gamma_1 - gamma[middle]) / (settings.gamma_1 - 1)
    return q


def denoise(waveform, settings=Settings()):
    y = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite input")
    if not len(y) or not np.any(y):
        return np.zeros(len(y), dtype=np.float32)
    if settings.alpha_mode not in ("adaptive", "fixed"):
        raise ValueError("alpha_mode must be adaptive or fixed")
    if settings.subwindows < 1 or settings.frames_per_subwindow < 1:
        raise ValueError("Invalid minimum-tracking windows")

    _, _, spectrum = stft(
        y, fs=settings.sample_rate, window="hann", nperseg=settings.n_fft,
        noverlap=settings.n_fft - settings.hop_length, nfft=settings.n_fft,
        boundary="zeros", padded=True,
    )
    power = np.abs(spectrum) ** 2
    eps = max(1e-12 * float(power.max()), 1e-20)
    first_smoothed = _smooth_frequency(power[:, 0])
    second_smoothed = first_smoothed.copy()
    first_minima = _MinimumTracker(first_smoothed, settings.subwindows,
                                   settings.frames_per_subwindow)
    second_minima = _MinimumTracker(second_smoothed, settings.subwindows,
                                    settings.frames_per_subwindow)
    # Cohen's bias correction applies to the recursive noise estimate; Liu's
    # 0.0001 is the independent floor of the subsequent power subtraction.
    recursive_noise = np.maximum(power[:, 0], eps)
    noise_estimate = recursive_noise.copy()
    previous_gain = np.ones_like(recursive_noise)
    previous_posterior = np.ones_like(recursive_noise)
    enhanced = np.empty_like(spectrum)

    for t in range(power.shape[1]):
        noisy_power = power[:, t]
        # Cohen's Fig. 1 computes the posterior/prior SNR from the noise
        # estimate available at the start of the frame.
        posterior = noisy_power / np.maximum(noise_estimate, eps)
        prior = (settings.prior_smoothing * previous_gain ** 2 * previous_posterior
                 + (1 - settings.prior_smoothing) * np.maximum(posterior - 1, 0))
        prior = np.maximum(prior, 1e-6)
        v = posterior * prior / (1 + prior)
        likelihood = np.exp(np.clip(v - np.log1p(prior), -60, 60))
        first_frequency = _smooth_frequency(noisy_power)
        first_smoothed = (settings.first_smoothing * first_smoothed
                          + (1 - settings.first_smoothing) * first_frequency)
        first_min = first_minima.update(first_smoothed)
        first_denom = settings.minimum_bias * np.maximum(first_min, eps)
        gamma_first = noisy_power / first_denom
        xi_first = first_smoothed / first_denom
        noise_only = (gamma_first < settings.gamma_0) & (xi_first < settings.xi_0)

        weighted = _smooth_frequency(noisy_power * noise_only)
        weights = _smooth_frequency(noise_only.astype(np.float64))
        # Cohen Eq. (26): when no noise-classified neighbor exists, reuse the
        # previous smoothed spectrum, rather than the previous raw spectrum.
        second_frequency = np.divide(weighted, weights,
                                     out=second_smoothed.copy(), where=weights > 0)
        second_smoothed = (settings.first_smoothing * second_smoothed
                           + (1 - settings.first_smoothing) * second_frequency)
        second_min = second_minima.update(second_smoothed)
        second_denom = settings.minimum_bias * np.maximum(second_min, eps)
        gamma_second = noisy_power / second_denom
        xi_second = second_smoothed / second_denom
        q = _prior_absence(gamma_second, xi_second, settings)

        presence = (1 - q) * likelihood / (q + (1 - q) * likelihood + eps)
        smoothing = settings.noise_smoothing + (1 - settings.noise_smoothing) * presence
        recursive_noise = np.maximum(
            smoothing * recursive_noise + (1 - smoothing) * noisy_power, eps
        )
        noise_estimate = settings.noise_bias * recursive_noise
        previous_gain = np.clip(prior / (1 + prior)
                                * np.exp(0.5 * exp1(np.maximum(v, 1e-12))), 0, 100)
        previous_posterior = posterior

        if settings.alpha_mode == "fixed":
            alpha = settings.alpha_0
        else:
            # Liu gives alpha_0=5 and alpha=alpha_0-SNR/s, but omits s and
            # how SNR is estimated. s=5 reaches alpha=1 at +20 dB.
            frame_snr = 10 * np.log10(max(
                float(noisy_power.sum() / max(noise_estimate.sum(), eps) - 1), 1e-6))
            alpha = float(np.clip(settings.alpha_0 - frame_snr / settings.alpha_snr_slope,
                                  settings.alpha_min, settings.alpha_max))
        estimated_power = np.maximum(noisy_power - alpha * noise_estimate,
                                     settings.spectral_floor * noise_estimate)
        enhanced[:, t] = np.sqrt(estimated_power) * np.exp(1j * np.angle(spectrum[:, t]))

    _, reconstructed = istft(
        enhanced, fs=settings.sample_rate, window="hann", nperseg=settings.n_fft,
        noverlap=settings.n_fft - settings.hop_length, nfft=settings.n_fft,
        input_onesided=True, boundary=True,
    )
    result = reconstructed[:len(y)].astype(np.float32)
    if result.shape != y.shape or not np.isfinite(result).all():
        raise ArithmeticError("Invalid reconstruction")
    return result
