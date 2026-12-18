"""
Comprehensive Unit Test Suite for Phase 9 Stage 1 (VISHGUARD - TF-ARF).

Tests:
1. Audio quality feature functions and sanitization in src/audio/quality_features.py.
2. AudioQualityEstimator class in src/audio/quality_estimator.py.
3. MahalanobisOODDetector class in src/fusion/ood_detector.py.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.quality_estimator import AudioQualityEstimator
from src.audio.quality_features import (
    compute_clipping_rate,
    compute_estimated_snr,
    compute_high_frequency_energy_ratio,
    compute_spectral_bandwidth,
    compute_spectral_flatness,
    compute_spectral_rolloff,
    extract_all_raw_quality_descriptors,
    validate_and_sanitize_audio,
)
from src.fusion.ood_detector import MahalanobisOODDetector


# =====================================================================
# 1. Tests for Audio Sanitization & Quality Feature Functions
# =====================================================================

class TestAudioQualityFeatures:
    """Test suite for standalone acoustic quality feature extraction functions."""

    def test_sanitize_clean_mono(self):
        y = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000)).astype(np.float32)
        sanitized, is_valid = validate_and_sanitize_audio(y, expected_sr=16000)
        assert is_valid is True
        assert sanitized.ndim == 1
        assert len(sanitized) == 16000
        assert sanitized.dtype == np.float32

    def test_sanitize_stereo_downmix(self):
        # Stereo signal shape (2, 16000)
        ch1 = np.ones(16000, dtype=np.float32) * 0.4
        ch2 = np.ones(16000, dtype=np.float32) * 0.6
        stereo = np.stack([ch1, ch2], axis=0)
        sanitized, is_valid = validate_and_sanitize_audio(stereo, expected_sr=16000)
        assert is_valid is True
        assert sanitized.ndim == 1
        assert len(sanitized) == 16000
        np.testing.assert_allclose(sanitized, 0.5, atol=1e-5)

    def test_sanitize_empty_and_silent(self):
        # Empty array
        empty = np.array([], dtype=np.float32)
        sanitized, is_valid = validate_and_sanitize_audio(empty, expected_sr=16000)
        assert is_valid is False
        assert len(sanitized) == 16000

        # Extreme silence
        silent = np.zeros(16000, dtype=np.float32)
        sanitized, is_valid = validate_and_sanitize_audio(silent, expected_sr=16000)
        assert is_valid is False

    def test_sanitize_nan_and_inf(self):
        corrupted = np.array([0.1, np.nan, -0.2, np.inf, 0.3, -np.inf], dtype=np.float32)
        sanitized, is_valid = validate_and_sanitize_audio(corrupted, expected_sr=16000)
        assert np.all(np.isfinite(sanitized))
        assert sanitized[1] == 0.0
        assert sanitized[3] == 1.0
        assert sanitized[5] == -1.0

    def test_hf_energy_ratio_narrowband_vs_wideband(self):
        sr = 16000
        t = np.linspace(0, 1, sr)
        # 500 Hz tone (pure low frequency, no energy >= 3400 Hz)
        low_tone = np.sin(2 * np.pi * 500 * t).astype(np.float32)
        hf_low = compute_high_frequency_energy_ratio(low_tone, sr=sr, cutoff_hz=3400.0)
        assert hf_low < 0.01

        # White noise (energy distributed up to 8000 Hz)
        rng = np.random.default_rng(42)
        white_noise = rng.normal(0, 0.1, sr).astype(np.float32)
        hf_noise = compute_high_frequency_energy_ratio(white_noise, sr=sr, cutoff_hz=3400.0)
        # Ratio of frequency band [3400, 8000] is (8000-3400)/8000 = 0.575
        assert 0.45 < hf_noise < 0.70

    def test_spectral_rolloff_low_vs_high(self):
        sr = 16000
        t = np.linspace(0, 1, sr)
        low_tone = np.sin(2 * np.pi * 800 * t).astype(np.float32)
        ro_low = compute_spectral_rolloff(low_tone, sr=sr, roll_percent=0.85)
        # 85% roll-off for 800 Hz tone should be close to 800-1000 Hz
        assert ro_low < 1500.0

    def test_spectral_flatness_tone_vs_noise(self):
        sr = 16000
        t = np.linspace(0, 1, sr)
        pure_tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
        flatness_tone = compute_spectral_flatness(pure_tone)
        assert flatness_tone < 0.05

        rng = np.random.default_rng(42)
        noise = rng.normal(0, 0.2, sr).astype(np.float32)
        flatness_noise = compute_spectral_flatness(noise)
        assert flatness_noise > 0.40

    def test_clipping_rate_clean_vs_clipped(self):
        sr = 16000
        t = np.linspace(0, 1, sr)
        clean = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        assert compute_clipping_rate(clean) == 0.0

        clipped = np.clip(clean * 10.0, -1.0, 1.0)
        rate = compute_clipping_rate(clipped)
        assert rate > 0.30

    def test_extract_all_raw_descriptors_structure(self):
        sr = 16000
        t = np.linspace(0, 1, sr)
        y = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
        descriptors = extract_all_raw_quality_descriptors(y, sr=sr)
        expected_keys = {
            "hf_energy_ratio",
            "spectral_bandwidth_hz",
            "spectral_rolloff_hz",
            "spectral_flatness",
            "estimated_snr_db",
            "clipping_rate",
            "is_valid_audio",
        }
        assert set(descriptors.keys()) == expected_keys
        for k, v in descriptors.items():
            assert not math.isnan(v), f"Descriptor {k} returned NaN"
            assert not math.isinf(v), f"Descriptor {k} returned Inf"


# =====================================================================
# 2. Tests for AudioQualityEstimator Class
# =====================================================================

class TestAudioQualityEstimator:
    """Test suite for the AudioQualityEstimator class."""

    def test_estimator_initialization_defaults(self):
        estimator = AudioQualityEstimator()
        assert estimator.target_sr == 16000
        assert estimator.hf_cutoff_hz == 3400.0
        assert estimator.rolloff_percent == 0.85

    def test_estimator_process_audio_clean(self):
        estimator = AudioQualityEstimator()
        sr = 16000
        t = np.linspace(0, 1, sr)
        # Simulated multi-harmonic voice-like signal
        y = (
            0.5 * np.sin(2 * np.pi * 300 * t)
            + 0.3 * np.sin(2 * np.pi * 1200 * t)
            + 0.2 * np.sin(2 * np.pi * 2400 * t)
            + 0.1 * np.sin(2 * np.pi * 4000 * t)
        ).astype(np.float32)

        res = estimator.process_audio(y, sr=sr)
        assert res["is_valid_audio"] is True
        assert 0.0 <= res["q_audio"] <= 1.0

        norm = res["normalized_features"]
        for k, v in norm.items():
            assert 0.0 <= v <= 1.0, f"Normalized feature {k} out of bounds: {v}"

    def test_estimator_silent_input(self):
        estimator = AudioQualityEstimator()
        y = np.zeros(16000, dtype=np.float32)
        res = estimator.process_audio(y, sr=16000)
        assert res["is_valid_audio"] is False
        assert res["q_audio"] == 0.0
        for v in res["normalized_features"].values():
            assert v == 0.0

    def test_estimator_short_input(self):
        estimator = AudioQualityEstimator()
        # Extremely short 32-sample snippet
        y = np.array([0.1] * 32, dtype=np.float32)
        res = estimator.process_audio(y, sr=16000)
        assert isinstance(res["q_audio"], float)
        assert 0.0 <= res["q_audio"] <= 1.0

    def test_estimator_missing_file(self):
        estimator = AudioQualityEstimator()
        res = estimator.process_file("non_existent_audio_path_xyz123.wav")
        assert res["is_valid_audio"] is False
        assert res["q_audio"] == 0.0


# =====================================================================
# 3. Tests for MahalanobisOODDetector Class
# =====================================================================

class TestMahalanobisOODDetector:
    """Test suite for the MahalanobisOODDetector class."""

    @pytest.fixture
    def synthetic_data(self):
        rng = np.random.default_rng(42)
        N_train = 200
        D = 16
        # Class 0 centroid at -1.0, Class 1 centroid at +1.0
        X_0 = rng.normal(loc=-1.0, scale=0.8, size=(N_train // 2, D))
        X_1 = rng.normal(loc=1.0, scale=0.8, size=(N_train // 2, D))
        X_train = np.vstack([X_0, X_1])
        y_train = np.array([0] * (N_train // 2) + [1] * (N_train // 2))

        # In-domain validation data
        X_val_0 = rng.normal(loc=-1.0, scale=0.8, size=(25, D))
        X_val_1 = rng.normal(loc=1.0, scale=0.8, size=(25, D))
        X_val = np.vstack([X_val_0, X_val_1])

        # Out-of-domain shift data (centroid at +10.0)
        X_ood = rng.normal(loc=10.0, scale=0.8, size=(30, D))

        return X_train, y_train, X_val, X_ood

    def test_fit_and_unfitted_exceptions(self, synthetic_data):
        X_train, y_train, _, _ = synthetic_data
        detector = MahalanobisOODDetector()
        assert detector.is_fitted is False

        # Attempting distance before fitting must raise RuntimeError
        with pytest.raises(RuntimeError):
            detector.compute_distance(X_train[:5])

        detector.fit(X_train, y_train)
        assert detector.is_fitted is True
        assert detector.mu_0.shape == (16,)
        assert detector.mu_1.shape == (16,)
        assert detector.precision_matrix.shape == (16, 16)
        assert detector.shrinkage_factor >= 0.0

    def test_precision_matrix_positive_definite(self, synthetic_data):
        X_train, y_train, _, _ = synthetic_data
        detector = MahalanobisOODDetector()
        detector.fit(X_train, y_train)

        # Eigenvalues of precision matrix must all be strictly positive
        eigvals = np.linalg.eigvalsh(detector.precision_matrix)
        assert np.all(eigvals > 0), "Precision matrix is not positive definite"

    def test_distance_batch_and_single_vector(self, synthetic_data):
        X_train, y_train, X_val, _ = synthetic_data
        detector = MahalanobisOODDetector()
        detector.fit(X_train, y_train)

        # Batch calculation
        dists = detector.compute_distance(X_val)
        assert dists.shape == (len(X_val),)
        assert np.all(dists >= 0)

        # Single vector calculation
        single_dist = detector.compute_distance(X_val[0])
        assert isinstance(single_dist, float)
        assert math.isclose(single_dist, dists[0], rel_tol=1e-5)

    def test_calibration_and_ood_separation(self, synthetic_data):
        X_train, y_train, X_val, X_ood = synthetic_data
        detector = MahalanobisOODDetector(target_fpr=0.05)
        detector.fit(X_train, y_train)

        calib_stats = detector.calibrate_threshold(X_val, target_fpr=0.05)
        assert calib_stats["tau_ood"] > 0
        assert calib_stats["sigma_calib"] > 0

        # Empirical false positive rate on validation data should be <= 6%
        val_is_ood = detector.predict_ood(X_val)
        val_fpr = np.mean(val_is_ood)
        assert val_fpr <= 0.06

        # Out-of-distribution samples should be detected with 100% true positive rate
        ood_is_ood = detector.predict_ood(X_ood)
        ood_tpr = np.mean(ood_is_ood)
        assert ood_tpr == 1.0

        # Compatibility scores: In-domain high, OOD near zero
        in_comp = detector.compute_compatibility_score(X_val)
        ood_comp = detector.compute_compatibility_score(X_ood)
        assert np.mean(in_comp) > 0.4
        assert np.mean(ood_comp) < 1e-4

        # Attenuation factor: In-domain mostly positive, OOD strictly zero
        in_atten = detector.compute_attenuation_factor(X_val)
        ood_atten = detector.compute_attenuation_factor(X_ood)
        assert np.mean(in_atten) > 0.0
        assert np.all(ood_atten == 0.0)

    def test_serialization_roundtrip(self, synthetic_data):
        X_train, y_train, X_val, _ = synthetic_data
        detector = MahalanobisOODDetector(target_fpr=0.05)
        detector.fit(X_train, y_train)
        detector.calibrate_threshold(X_val)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            detector.save_parameters(tmp_path)
            loaded_detector = MahalanobisOODDetector.load_parameters(tmp_path)

            assert loaded_detector.is_fitted is True
            assert loaded_detector.feature_dim == detector.feature_dim
            np.testing.assert_allclose(loaded_detector.mu_0, detector.mu_0)
            np.testing.assert_allclose(loaded_detector.mu_1, detector.mu_1)
            np.testing.assert_allclose(loaded_detector.precision_matrix, detector.precision_matrix)
            assert math.isclose(loaded_detector.tau_ood, detector.tau_ood, rel_tol=1e-5)
            assert math.isclose(loaded_detector.sigma_calib, detector.sigma_calib, rel_tol=1e-5)

            # Verification that distance outputs are identical
            original_dists = detector.compute_distance(X_val)
            loaded_dists = loaded_detector.compute_distance(X_val)
            np.testing.assert_allclose(original_dists, loaded_dists, atol=1e-6)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_singular_and_collinear_features(self):
        # Test Ledoit-Wolf regularization robustness when rank < dimension (singular data)
        N = 30
        D = 50  # D > N => empirical covariance is singular
        rng = np.random.default_rng(123)
        X = rng.normal(0, 1, size=(N, D))
        y = np.array([0] * 15 + [1] * 15)

        detector = MahalanobisOODDetector()
        # Must not raise LinAlgError because Ledoit-Wolf regularizes with identity shrinkage
        detector.fit(X, y)
        assert detector.is_fitted is True
        dists = detector.compute_distance(X[:5])
        assert len(dists) == 5
        assert np.all(np.isfinite(dists))


if __name__ == "__main__":
    pytest.main(["-v", __file__])
