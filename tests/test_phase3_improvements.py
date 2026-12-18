"""
Phase 3 Regression Test Suite for VISHGUARD Improvements.

Verifies:
  1. Canonical audio preprocessing uses unfiltered wideband (matching training),
     while experimental suites (strategy_c, control, tf_arf) retain Condition B.
  2. Confidence-Aware Late Fusion evaluates per-window probabilities before aggregation
     on multi-window (>37.1s) calls.
  3. clipping_rate is computed accurately in quality_features.py and exposed in canonical mode.
  4. Canonical mode loads AudioQualityEstimator and MahalanobisOODDetector without exposing TF-ARF.
  5. Validated canonical abstention triggers on silence, severe noise, and heavy clipping,
     while clean in-domain validation audio does not abstain.
  6. Frontend fixes: abstention rendering before <0.35 check, Transcript-Only explanation,
     from-scratch ResNet18 label, and api.js default modelSuite='canonical'.
  7. All canonical checkpoint SHA-256 hashes remain bit-identical.
"""

from __future__ import annotations

import hashlib
import io
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.config import (
    ABSTAIN_LABEL,
    CANONICAL_ADAPTIVE_FUSION_PATH,
    CANONICAL_AUDIO_CNN_PATH,
    CANONICAL_DISTILBERT_PATH,
    CANONICAL_EMBEDDING_FUSION_PATH,
    CANONICAL_HASHES,
    CANONICAL_LATE_FUSION_PATH,
    CANONICAL_RESNET18_PATH,
    PROJECT_ROOT,
)
from backend.services.audio_service import get_audio_service
from backend.services.fusion_service import get_fusion_service
from backend.services.inference_service import get_inference_service
from backend.services.model_loader import get_model_container
from src.audio.quality_features import compute_clipping_rate


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _waveform_to_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestPhase3Improvements(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.container = get_model_container()
        cls._previous_suite = cls.container.suite if cls.container._is_initialized else None
        cls.container.switch_suite("canonical")
        cls.inference_svc = get_inference_service()
        cls.fusion_svc = get_fusion_service()
        cls.audio_svc = get_audio_service()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._previous_suite:
            cls.container.switch_suite(cls._previous_suite)

    def tearDown(self) -> None:
        self.container.switch_suite("canonical")

    def test_01_canonical_wideband_preprocessing_parity(self) -> None:
        """Canonical suite uses apply_condition_b=False, matching wideband training distribution."""
        sample_wav = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "legitimate" / "lot10_en_legit_907.wav"
        if not sample_wav.exists():
            self.skipTest("Sample VISHGUARD file not present")

        res = self.inference_svc.analyze_call(
            audio_bytes=sample_wav.read_bytes(),
            file_extension=".wav",
            mode="audio_only",
            model_suite="canonical",
        )
        self.assertTrue(res.audio_cnn.available)
        self.assertAlmostEqual(res.audio_cnn.scam_probability, 0.0069, places=3)
        self.assertFalse(res.is_abstain)
        self.assertIsNone(res.tf_arf)

    def test_02_condition_b_preserved_for_experimental_suites(self) -> None:
        """Condition B low-pass filter remains active for strategy_c while disabled for canonical."""
        sample_wav = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "legitimate" / "audio" / "normal_17.wav"
        wav_bytes = sample_wav.read_bytes()

        with patch.object(self.audio_svc, "process_audio", wraps=self.audio_svc.process_audio) as spy:
            self.inference_svc.analyze_call(
                audio_bytes=wav_bytes,
                file_extension=".wav",
                mode="audio_only",
                model_suite="canonical",
            )
            self.assertFalse(spy.call_args.kwargs.get("apply_condition_b"))

        with patch.object(self.audio_svc, "process_audio", wraps=self.audio_svc.process_audio) as spy:
            self.inference_svc.analyze_call(
                audio_bytes=wav_bytes,
                file_extension=".wav",
                mode="audio_only",
                model_suite="strategy_c",
            )
            self.assertTrue(spy.call_args.kwargs.get("apply_condition_b"))

    def test_03_late_fusion_per_window_aggregation(self) -> None:
        """Confidence-Aware Late Fusion evaluates each window before averaging on >37.1s audio."""
        sr = 16000
        t = np.linspace(0, 45.0, sr * 45, endpoint=False)
        # Window 0: clean 440Hz tone; Window 1: higher-amplitude 1200Hz harmonic mix
        sig = np.concatenate([
            0.3 * np.sin(2 * np.pi * 440 * t[: sr * 38]),
            0.6 * np.sin(2 * np.pi * 1200 * t[sr * 38 :]),
        ]).astype(np.float32)
        wav_bytes = _waveform_to_wav_bytes(sig, sr=sr)
        transcript = "Hello, I am calling to verify your pharmacy prescription pickup time for tomorrow afternoon."

        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text=transcript,
            use_asr=False,
            mode="multimodal",
            model_suite="canonical",
        )
        self.assertEqual(res.window_count, 2)
        self.assertTrue(res.late_fusion.available)

        per_window_probs = [w.audio_scam_prob for w in res.window_predictions]
        expected_late_probs = self.fusion_svc.run_late_fusion(
            per_window_probs, res.distilbert_text.scam_probability
        )
        expected_mean = round(float(np.mean(expected_late_probs)), 4)
        self.assertAlmostEqual(res.late_fusion.scam_probability, expected_mean, places=3)

    def test_04_canonical_loads_quality_and_ood_without_tf_arf(self) -> None:
        """Canonical mode initializes quality_estimator and ood_detector while excluding TF-ARF."""
        self.container.switch_suite("canonical")
        self.assertIsNone(self.container.tf_arf_model)
        self.assertIsNotNone(self.container.quality_estimator)
        self.assertIsNotNone(self.container.ood_detector)
        status = self.container.get_status_dict()
        self.assertEqual(status["total_models"], 6)
        self.assertTrue(status["all_ready"])

    def test_05_canonical_abstention_on_silence_noise_and_clipping(self) -> None:
        """Canonical abstention triggers on silence, severe white noise, and heavy clipping."""
        sr = 16000
        rng = np.random.default_rng(42)

        # 1. Near-silence
        silent_wav = _waveform_to_wav_bytes(np.zeros(sr * 2, dtype=np.float32), sr=sr)
        res_sil = self.inference_svc.analyze_call(
            audio_bytes=silent_wav, file_extension=".wav", mode="audio_only", model_suite="canonical"
        )
        self.assertTrue(res_sil.is_abstain)
        self.assertEqual(res_sil.overall_classification, ABSTAIN_LABEL)
        self.assertEqual(res_sil.adaptive_fusion.status, "abstained")
        self.assertIsNone(res_sil.adaptive_fusion.scam_probability)
        self.assertIsNone(res_sil.tf_arf)
        self.assertEqual(len(res_sil.model_comparison), 6)

        # 2. Pure white noise
        noise_wav = _waveform_to_wav_bytes(rng.normal(0, 0.25, sr * 3).astype(np.float32), sr=sr)
        res_noise = self.inference_svc.analyze_call(
            audio_bytes=noise_wav, file_extension=".wav", mode="audio_only", model_suite="canonical"
        )
        self.assertTrue(res_noise.is_abstain)
        self.assertEqual(res_noise.overall_classification, ABSTAIN_LABEL)

        # 3. Heavy waveform clipping
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        clipped = np.clip(4.0 * np.sin(2 * np.pi * 440 * t), -1.0, 1.0).astype(np.float32)
        self.assertGreater(compute_clipping_rate(clipped), 0.30)
        clip_wav = _waveform_to_wav_bytes(clipped, sr=sr)
        res_clip = self.inference_svc.analyze_call(
            audio_bytes=clip_wav, file_extension=".wav", mode="audio_only", model_suite="canonical"
        )
        self.assertTrue(res_clip.is_abstain)
        self.assertGreater(res_clip.clipping_rate, 0.05)

    def test_06_clean_validation_audio_does_not_abstain(self) -> None:
        """Clean VISHGUARD validation call passes without abstention."""
        val_wav = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "legitimate" / "lot10_en_legit_907.wav"
        if not val_wav.exists():
            self.skipTest("Sample VISHGUARD file not present")
        res = self.inference_svc.analyze_call(
            audio_bytes=val_wav.read_bytes(), file_extension=".wav", mode="audio_only", model_suite="canonical"
        )
        self.assertFalse(res.is_abstain)
        self.assertGreaterEqual(res.q_audio, 0.40)
        self.assertLessEqual(res.mahalanobis_distance, 20.0)
        self.assertEqual(res.clipping_rate, 0.0)

    def test_07_frontend_contracts_updated(self) -> None:
        """Verify frontend handles abstention, transcript-only explanation, ResNet18 label, and api default."""
        results_js = (PROJECT_ROOT / "frontend" / "js" / "results.js").read_text(encoding="utf-8")
        index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        api_js = (PROJECT_ROOT / "frontend" / "js" / "api.js").read_text(encoding="utf-8")

        self.assertIn("if (isAbstained)", results_js)
        self.assertIn("Abstained — Insufficient Evidence", results_js)
        self.assertIn("if (isTranscriptOnly)", results_js)
        self.assertIn("ResNet18 CNN (Trained from Scratch)", results_js)
        self.assertNotIn("Transfer-Learning CNN", results_js)
        self.assertNotIn("transfer-learning CNN", index_html)
        self.assertIn('modelSuite = "canonical"', api_js)

    def test_08_canonical_checkpoints_bit_identical(self) -> None:
        """Verify all 6 canonical checkpoints match frozen SHA-256 hashes."""
        checks = [
            ("AudioScamCNN", CANONICAL_AUDIO_CNN_PATH),
            ("AudioResNet18", CANONICAL_RESNET18_PATH),
            ("DistilBERT", CANONICAL_DISTILBERT_PATH),
            ("LateFusion", CANONICAL_LATE_FUSION_PATH),
            ("EmbeddingFusion", CANONICAL_EMBEDDING_FUSION_PATH),
            ("AdaptiveFusion_Phase7", CANONICAL_ADAPTIVE_FUSION_PATH),
        ]
        for key, path in checks:
            self.assertEqual(_sha256(path), CANONICAL_HASHES[key])


if __name__ == "__main__":
    unittest.main()
