"""
Acoustic Quality Features for the Adaptive Multimodal Scam Detection and Intelligence System.

Provides modular, standalone functions to compute physical acoustic signal quality
descriptors directly from audio waveforms:
  1. High-frequency energy ratio (detects narrowband telephony cutoff at 3.4 kHz)
  2. Spectral bandwidth (spread of frequency components around the centroid)
  3. Spectral roll-off (frequency below which a specified fraction of energy resides)
  4. Spectral flatness (whiteness/tonality of the acoustic spectrum)
  5. Estimated Signal-to-Noise Ratio (SNR based on speech vs. noise floor percentiles)

These descriptors are strictly label-agnostic: they quantify physical channel fidelity,
bandwidth truncation, and environmental acoustic quality without accessing class labels.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple, Union

import librosa
import numpy as np

logger = logging.getLogger("audio_quality_features")


def validate_and_sanitize_audio(
    y: Union[np.ndarray, list],
    expected_sr: int = 16000,
) -> Tuple[np.ndarray, bool]:
    """
    Sanitize and validate an input audio array.

    Args:
        y: Audio signal as a 1D or 2D numpy array or list.
        expected_sr: Expected sample rate (default: 16,000 Hz).

    Returns:
        Tuple of (sanitized_1d_float32_array, is_valid_boolean).
    """
    if not isinstance(y, np.ndarray):
        try:
            y = np.asarray(y, dtype=np.float32)
        except Exception:
            return np.zeros(expected_sr, dtype=np.float32), False

    # Check for empty array
    if y.size == 0:
        return np.zeros(expected_sr, dtype=np.float32), False

    # Multi-channel downmixing (average channels to mono)
    if y.ndim > 1:
        if y.ndim == 2:
            # If shape is [channels, samples] or [samples, channels]
            if y.shape[0] < y.shape[1]:
                y = np.mean(y, axis=0)
            else:
                y = np.mean(y, axis=1)
        else:
            y = np.mean(y, axis=tuple(range(y.ndim - 1)))

    # Ensure float32
    if y.dtype != np.float32:
        y = y.astype(np.float32)

    # Check for non-finite values (NaNs, Infs)
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)

    # Check for extreme silence or zero energy
    max_amp = float(np.max(np.abs(y)))
    if max_amp < 1e-7:
        return y, False

    return y, True


def compute_high_frequency_energy_ratio(
    y: np.ndarray,
    sr: int = 16000,
    cutoff_hz: float = 3400.0,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> float:
    """
    Compute the ratio of high-frequency energy (>= cutoff_hz) to total spectral energy.

    Standard cellular telephony (AMR-NB, G.712) cuts off frequency components sharply
    above 3,400 Hz. In wideband audio (Nyquist = 8,000 Hz), natural human speech produces
    consistent high-frequency acoustic components (fricatives, breath, sibilants).

    Args:
        y: Audio time-series (1D float32 array).
        sr: Sampling rate in Hz.
        cutoff_hz: Lower boundary frequency in Hz for high-frequency band.
        n_fft: FFT window size.
        hop_length: Hop length between successive STFT frames.

    Returns:
        High-frequency energy ratio in range [0.0, 1.0].
    """
    y, is_valid = validate_and_sanitize_audio(y, expected_sr=sr)
    if not is_valid or len(y) < 64:
        return 0.0

    # Ensure n_fft does not exceed signal length
    actual_fft = min(n_fft, int(2 ** np.floor(np.log2(len(y)))))
    actual_fft = max(actual_fft, 32)
    actual_hop = min(hop_length, actual_fft // 2)

    # Compute STFT magnitude
    stft = np.abs(librosa.stft(y, n_fft=actual_fft, hop_length=actual_hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=actual_fft)

    hf_mask = freqs >= cutoff_hz
    if not np.any(hf_mask):
        return 0.0

    hf_energy = float(np.sum(stft[hf_mask, :] ** 2))
    total_energy = float(np.sum(stft ** 2)) + 1e-12

    ratio = hf_energy / total_energy
    return float(np.clip(ratio, 0.0, 1.0))


def compute_spectral_bandwidth(
    y: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> float:
    """
    Compute the p=2 spectral bandwidth (spectral spread around the centroid) in Hz.

    Wideband clean speech typically exhibits bandwidths between 1,500 Hz and 3,500 Hz,
    whereas narrowband telephone speech exhibits significantly lower bandwidth (< 1,200 Hz).

    Args:
        y: Audio time-series.
        sr: Sampling rate in Hz.
        n_fft: FFT window size.
        hop_length: Hop length between successive STFT frames.

    Returns:
        Mean spectral bandwidth across active frames in Hz.
    """
    y, is_valid = validate_and_sanitize_audio(y, expected_sr=sr)
    if not is_valid or len(y) < 64:
        return 0.0

    actual_fft = min(n_fft, int(2 ** np.floor(np.log2(len(y)))))
    actual_fft = max(actual_fft, 32)
    actual_hop = min(hop_length, actual_fft // 2)

    bw = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=actual_fft, hop_length=actual_hop, p=2
    )

    if bw.size == 0:
        return 0.0

    mean_bw = float(np.mean(bw))
    return float(np.clip(mean_bw, 0.0, sr / 2.0))


def compute_spectral_rolloff(
    y: np.ndarray,
    sr: int = 16000,
    roll_percent: float = 0.85,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> float:
    """
    Compute the spectral roll-off frequency in Hz.

    The frequency below which roll_percent (e.g. 85%) of total spectral energy lies.
    For 8 kHz telephone audio, 85% roll-off occurs between 1,800 Hz and 2,300 Hz.
    For wideband audio, roll-off typically extends between 2,500 Hz and 4,500 Hz.

    Args:
        y: Audio time-series.
        sr: Sampling rate in Hz.
        roll_percent: Percentage of energy threshold (default: 0.85).
        n_fft: FFT window size.
        hop_length: Hop length between successive STFT frames.

    Returns:
        Mean spectral roll-off frequency in Hz.
    """
    y, is_valid = validate_and_sanitize_audio(y, expected_sr=sr)
    if not is_valid or len(y) < 64:
        return 0.0

    actual_fft = min(n_fft, int(2 ** np.floor(np.log2(len(y)))))
    actual_fft = max(actual_fft, 32)
    actual_hop = min(hop_length, actual_fft // 2)

    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, roll_percent=roll_percent, n_fft=actual_fft, hop_length=actual_hop
    )

    if rolloff.size == 0:
        return 0.0

    mean_ro = float(np.mean(rolloff))
    return float(np.clip(mean_ro, 0.0, sr / 2.0))


def compute_spectral_flatness(
    y: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> float:
    """
    Compute the spectral flatness (Wiener entropy) of the audio spectrum.

    Measures whether the spectrum is tone-like (voiced speech, low flatness near 0.01)
    or noise-like (white/cellular noise, high flatness approaching 1.0).

    Args:
        y: Audio time-series.
        n_fft: FFT window size.
        hop_length: Hop length between successive STFT frames.

    Returns:
        Mean spectral flatness in range [0.0, 1.0].
    """
    y, is_valid = validate_and_sanitize_audio(y)
    if not is_valid or len(y) < 64:
        return 1.0  # Silent/flat default

    actual_fft = min(n_fft, int(2 ** np.floor(np.log2(len(y)))))
    actual_fft = max(actual_fft, 32)
    actual_hop = min(hop_length, actual_fft // 2)

    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=actual_fft, hop_length=actual_hop
    )

    if flatness.size == 0:
        return 1.0

    mean_flat = float(np.mean(flatness))
    return float(np.clip(mean_flat, 0.0, 1.0))


def compute_estimated_snr(
    y: np.ndarray,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> float:
    """
    Estimate the Signal-to-Noise Ratio (SNR) in dB using frame-level energy percentiles.

    Compares the root-mean-square (RMS) energy of active speech frames (> 30th percentile)
    to the ambient background noise floor (<= 10th percentile).

    Args:
        y: Audio time-series.
        frame_length: Frame length for RMS extraction.
        hop_length: Hop length between successive RMS frames.

    Returns:
        Estimated SNR in decibels (dB), bounded in [-10.0, 60.0].
    """
    y, is_valid = validate_and_sanitize_audio(y)
    if not is_valid or len(y) < frame_length:
        return 0.0

    actual_frame = min(frame_length, len(y))
    actual_hop = min(hop_length, actual_frame // 2)

    rms = librosa.feature.rms(y=y, frame_length=actual_frame, hop_length=actual_hop)[0]

    if rms.size < 4:
        return 0.0

    # Speech frames: energy above 30th percentile
    speech_thresh = np.percentile(rms, 30)
    # Noise floor: energy below or equal to 10th percentile
    noise_thresh = np.percentile(rms, 10)

    speech_energy = rms[rms > speech_thresh]
    noise_energy = rms[rms <= noise_thresh]

    mean_speech = float(np.mean(speech_energy)) if len(speech_energy) > 0 else 1e-6
    mean_noise = float(np.mean(noise_energy)) if len(noise_energy) > 0 else 1e-6

    # Avoid zero division
    mean_noise = max(mean_noise, 1e-8)
    mean_speech = max(mean_speech, mean_noise)

    snr_db = 20.0 * np.log10(mean_speech / mean_noise)
    return float(np.clip(snr_db, -10.0, 60.0))


def compute_clipping_rate(
    y: np.ndarray,
    threshold: float = 0.999,
) -> float:
    """
    Compute the fraction of waveform samples saturated at or above the clipping threshold.

    Args:
        y: Audio time-series (1D float32 array in [-1.0, 1.0]).
        threshold: Absolute amplitude threshold indicating digital clipping (default: 0.999).

    Returns:
        Clipping fraction in range [0.0, 1.0].
    """
    y, is_valid = validate_and_sanitize_audio(y)
    if not is_valid or len(y) == 0:
        return 0.0

    clipped_frac = float(np.mean(np.abs(y) >= threshold))
    return float(np.clip(clipped_frac, 0.0, 1.0))


def extract_all_raw_quality_descriptors(
    y: np.ndarray,
    sr: int = 16000,
) -> Dict[str, float]:
    """
    Extract all raw physical acoustic quality descriptors in a single call.

    Args:
        y: Audio waveform (1D float32 array).
        sr: Sampling rate in Hz.

    Returns:
        Dictionary of raw descriptors.
    """
    y, is_valid = validate_and_sanitize_audio(y, expected_sr=sr)

    if not is_valid:
        return {
            "hf_energy_ratio": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_rolloff_hz": 0.0,
            "spectral_flatness": 1.0,
            "estimated_snr_db": 0.0,
            "clipping_rate": 0.0,
            "is_valid_audio": 0.0,
        }

    hf_ratio = compute_high_frequency_energy_ratio(y, sr=sr)
    bandwidth = compute_spectral_bandwidth(y, sr=sr)
    rolloff = compute_spectral_rolloff(y, sr=sr)
    flatness = compute_spectral_flatness(y)
    snr = compute_estimated_snr(y)
    clipping_rate = compute_clipping_rate(y)

    return {
        "hf_energy_ratio": round(hf_ratio, 6),
        "spectral_bandwidth_hz": round(bandwidth, 2),
        "spectral_rolloff_hz": round(rolloff, 2),
        "spectral_flatness": round(flatness, 6),
        "estimated_snr_db": round(snr, 2),
        "clipping_rate": round(clipping_rate, 6),
        "is_valid_audio": 1.0,
    }
