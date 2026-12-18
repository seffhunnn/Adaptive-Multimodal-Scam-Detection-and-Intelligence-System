"""
Audio Quality Estimator for Multimodal Scam Detection (VISHGUARD - TF-ARF).

Provides the AudioQualityEstimator class that wraps physical acoustic quality
extraction, normalizes raw descriptors into bounded [0, 1] metrics, and computes
a unified composite Acoustic Quality Index (Q_audio in [0, 1]).

Designed for Phase 9 Stage 1 of the Tri-Factor Adaptive Reliability Fusion (TF-ARF)
architecture. Operates strictly label-agnostic and inference-time efficient.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import librosa

from src.audio.quality_features import (
    compute_estimated_snr,
    compute_high_frequency_energy_ratio,
    compute_spectral_bandwidth,
    compute_spectral_flatness,
    compute_spectral_rolloff,
    extract_all_raw_quality_descriptors,
    validate_and_sanitize_audio,
)

logger = logging.getLogger("audio_quality_estimator")


class AudioQualityEstimator:
    """
    Estimates physical signal quality and acoustic channel bandwidth from audio waveforms.

    Computes:
      1. Normalized high-frequency energy ratio (norm_hf_ratio in [0, 1])
      2. Normalized spectral roll-off frequency (norm_rolloff in [0, 1])
      3. Normalized spectral bandwidth (norm_bandwidth in [0, 1])
      4. Normalized estimated SNR (norm_snr in [0, 1])
      5. Normalized spectral tonality / inverted flatness (norm_tonality in [0, 1])
      6. Unified composite quality index Q_audio in [0, 1]
    """

    DEFAULT_CONFIG = {
        "target_sr": 16000,
        "hf_cutoff_hz": 3400.0,
        "rolloff_percent": 0.85,
        "n_fft": 1024,
        "hop_length": 256,
        # Normalization reference boundaries
        "hf_log_min": -5.0,     # 10^-5 energy ratio
        "hf_log_max": -2.0,     # 10^-2 energy ratio
        "rolloff_min_hz": 1500.0,
        "rolloff_max_hz": 4000.0,
        "bandwidth_min_hz": 500.0,
        "bandwidth_max_hz": 3000.0,
        "snr_max_db": 30.0,
        # Composite calculation mode: "sigmoid" or "linear_weighted"
        "composite_mode": "sigmoid",
        # Sigmoid formulation parameters:
        # Q_audio = sigmoid(w1 * norm_rolloff + w2 * norm_hf + w3 * norm_snr + b)
        "sigmoid_weights": {
            "w_rolloff": 2.5,
            "w_hf": 3.0,
            "w_snr": 1.5,
            "bias": -2.0,
        },
        # Linear weighted combination parameters:
        "linear_weights": {
            "w_hf": 0.35,
            "w_rolloff": 0.30,
            "w_snr": 0.20,
            "w_bandwidth": 0.10,
            "w_tonality": 0.05,
        },
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the AudioQualityEstimator.

        Args:
            config: Optional custom configuration dictionary overriding defaults.
        """
        self.config = dict(self.DEFAULT_CONFIG)
        if config is not None:
            self.config.update(config)

        self.target_sr = self.config["target_sr"]
        self.hf_cutoff_hz = self.config["hf_cutoff_hz"]
        self.rolloff_percent = self.config["rolloff_percent"]
        self.n_fft = self.config["n_fft"]
        self.hop_length = self.config["hop_length"]

    def normalize_features(
        self, raw_features: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Normalize raw physical acoustic descriptors into standard [0.0, 1.0] bounds.

        Args:
            raw_features: Dictionary of raw descriptors from extract_all_raw_quality_descriptors.

        Returns:
            Dictionary of normalized descriptors in [0.0, 1.0].
        """
        if raw_features.get("is_valid_audio", 0.0) < 0.5:
            return {
                "norm_hf_ratio": 0.0,
                "norm_rolloff": 0.0,
                "norm_bandwidth": 0.0,
                "norm_snr": 0.0,
                "norm_tonality": 0.0,
            }

        # 1. High-frequency energy ratio: log-scale normalization
        hf_val = max(raw_features["hf_energy_ratio"], 1e-6)
        hf_log = float(np.log10(hf_val))
        hf_min = self.config["hf_log_min"]
        hf_max = self.config["hf_log_max"]
        norm_hf = float(np.clip((hf_log - hf_min) / (hf_max - hf_min), 0.0, 1.0))

        # 2. Spectral roll-off frequency: linear scale
        ro_val = raw_features["spectral_rolloff_hz"]
        ro_min = self.config["rolloff_min_hz"]
        ro_max = self.config["rolloff_max_hz"]
        norm_rolloff = float(np.clip((ro_val - ro_min) / (ro_max - ro_min), 0.0, 1.0))

        # 3. Spectral bandwidth: linear scale
        bw_val = raw_features["spectral_bandwidth_hz"]
        bw_min = self.config["bandwidth_min_hz"]
        bw_max = self.config["bandwidth_max_hz"]
        norm_bandwidth = float(np.clip((bw_val - bw_min) / (bw_max - bw_min), 0.0, 1.0))

        # 4. Estimated SNR: linear scale
        snr_val = raw_features["estimated_snr_db"]
        snr_max = self.config["snr_max_db"]
        norm_snr = float(np.clip(snr_val / snr_max, 0.0, 1.0))

        # 5. Tonality (inverted flatness)
        flatness_val = raw_features["spectral_flatness"]
        norm_tonality = float(np.clip(1.0 - flatness_val, 0.0, 1.0))

        return {
            "norm_hf_ratio": round(norm_hf, 6),
            "norm_rolloff": round(norm_rolloff, 6),
            "norm_bandwidth": round(norm_bandwidth, 6),
            "norm_snr": round(norm_snr, 6),
            "norm_tonality": round(norm_tonality, 6),
        }

    def compute_composite_index(
        self,
        norm_features: Dict[str, float],
        is_valid: bool = True,
    ) -> float:
        """
        Compute the single unified scalar Acoustic Quality Index Q_audio in [0.0, 1.0].

        Args:
            norm_features: Dictionary of normalized descriptors.
            is_valid: Whether input audio was valid non-silent audio.

        Returns:
            Q_audio scalar in [0.0, 1.0].
        """
        if not is_valid:
            return 0.0

        mode = self.config.get("composite_mode", "sigmoid")

        if mode == "sigmoid":
            sw = self.config["sigmoid_weights"]
            z = (
                sw["w_rolloff"] * norm_features["norm_rolloff"]
                + sw["w_hf"] * norm_features["norm_hf_ratio"]
                + sw["w_snr"] * norm_features["norm_snr"]
                + sw["bias"]
            )
            # Numerically stable sigmoid
            q = float(1.0 / (1.0 + np.exp(-z)))
        elif mode == "linear_weighted":
            lw = self.config["linear_weights"]
            q = (
                lw["w_hf"] * norm_features["norm_hf_ratio"]
                + lw["w_rolloff"] * norm_features["norm_rolloff"]
                + lw["w_snr"] * norm_features["norm_snr"]
                + lw["w_bandwidth"] * norm_features["norm_bandwidth"]
                + lw["w_tonality"] * norm_features["norm_tonality"]
            )
        else:
            raise ValueError(f"Unknown composite_mode: {mode}")

        return float(np.clip(round(q, 6), 0.0, 1.0))

    def process_audio(
        self,
        y: Union[np.ndarray, list],
        sr: int = 16000,
    ) -> Dict[str, Any]:
        """
        Process an in-memory audio signal and return complete quality metrics.

        Args:
            y: Audio waveform array or list.
            sr: Sampling rate in Hz.

        Returns:
            Dictionary containing raw features, normalized features, and composite Q_audio.
        """
        y_sanitized, is_valid = validate_and_sanitize_audio(y, expected_sr=sr)

        raw = extract_all_raw_quality_descriptors(y_sanitized, sr=sr)
        norm = self.normalize_features(raw)
        q_audio = self.compute_composite_index(norm, is_valid=is_valid)

        return {
            "is_valid_audio": bool(is_valid),
            "raw_features": raw,
            "normalized_features": norm,
            "q_audio": q_audio,
        }

    def process_file(
        self,
        audio_path: Union[str, Path],
    ) -> Dict[str, Any]:
        """
        Load an audio file from disk, resample if necessary, and compute quality metrics.

        Args:
            audio_path: Path to the audio file.

        Returns:
            Dictionary containing raw features, normalized features, and composite Q_audio.
        """
        path = Path(audio_path)
        if not path.exists():
            logger.warning(f"Audio file does not exist: {path}")
            raw = {
                "hf_energy_ratio": 0.0,
                "spectral_bandwidth_hz": 0.0,
                "spectral_rolloff_hz": 0.0,
                "spectral_flatness": 1.0,
                "estimated_snr_db": 0.0,
                "is_valid_audio": 0.0,
            }
            norm = self.normalize_features(raw)
            return {
                "file_path": str(path),
                "is_valid_audio": False,
                "raw_features": raw,
                "normalized_features": norm,
                "q_audio": 0.0,
            }

        try:
            # Use soundfile first (faster, preserves exact samples)
            y, sr = sf.read(str(path), dtype="float32")
            if sr != self.target_sr:
                y = librosa.resample(y.T, orig_sr=sr, target_sr=self.target_sr).T
                sr = self.target_sr
        except Exception as e:
            logger.debug(f"soundfile failed on {path} ({e}), falling back to librosa")
            try:
                y, sr = librosa.load(str(path), sr=self.target_sr, mono=True)
            except Exception as e2:
                logger.error(f"Failed to load audio {path}: {e2}")
                y = np.zeros(self.target_sr, dtype=np.float32)
                sr = self.target_sr

        result = self.process_audio(y, sr=sr)
        result["file_path"] = str(path)
        return result

    @staticmethod
    def get_feature_names() -> List[str]:
        """Return standardized list of feature names produced by the estimator."""
        return [
            "hf_energy_ratio",
            "spectral_bandwidth_hz",
            "spectral_rolloff_hz",
            "spectral_flatness",
            "estimated_snr_db",
            "norm_hf_ratio",
            "norm_rolloff",
            "norm_bandwidth",
            "norm_snr",
            "norm_tonality",
            "q_audio",
        ]
