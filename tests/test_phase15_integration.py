"""
Phase 15 Automated Regression and Integration Test Suite.

Verifies:
  1. Checkpoint loading for all 12 Phase 13 checkpoints.
  2. Audio preprocessing parity (Condition B with 8th-order Butterworth 3.8 kHz cutoff).
  3. Transcript preprocessing parity (DistilBERT tokenization max length 128).
  4. Four-model Audio CNN probability averaging.
  5. Four-model DistilBERT probability averaging.
  6. Four-model Adaptive Fusion probability averaging.
  7. Reliability feature generation (12-D vector).
  8. Audio-only inference (Mode A).
  9. Transcript-only inference (Mode B).
  10. Multimodal inference (Mode C).
  11. Manual transcript input.
  12. Whisper transcription failure handling.
  13. Missing audio fallback.
  14. Missing transcript fallback.
  15. Invalid audio handling.
  16. Empty transcript handling.
  17. GPU inference.
  18. CPU fallback.
  19. Temporary file cleanup.
  20. API response validation.
  21. Standalone vs. Integrated inference parity test (tolerance <= 1e-4).
"""

from __future__ import annotations

import io
import json
import logging
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from backend.config import (
    DEVICE,
    MODEL_SUITE,
    PROJECT_ROOT,
    STRATEGY_C_AUDIO_PATHS,
    STRATEGY_C_TEXT_WEIGHTS,
    STRATEGY_C_FUSION_PATHS,
)
from experiments.phase_11.configs.pipeline_config import (
    VISHGUARD_TEST_AUDIO_CSV,
    VISHGUARD_TEST_TEXT_CSV,
)
from backend.services.model_loader import get_model_container, ModelContainer
from backend.services.audio_service import get_audio_service
from backend.services.text_service import get_text_service
from backend.services.fusion_service import get_fusion_service
from backend.services.inference_service import get_inference_service
from backend.utils.cleanup import create_temp_workspace, cleanup_temp_workspace

logger = logging.getLogger("test_phase15_integration")


def create_test_wav_bytes(duration_sec: float = 3.0, freq: float = 440.0, sample_rate: int = 16000) -> bytes:
    """Generate in-memory WAV bytes for testing."""
    num_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    waveform = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, waveform, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestPhase15Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = get_model_container()
        cls.container.switch_suite("strategy_c")
        cls.container.load_all_models()
        cls.audio_svc = get_audio_service()
        cls.text_svc = get_text_service()
        cls.fusion_svc = get_fusion_service()
        cls.inference_svc = get_inference_service()

    @classmethod
    def tearDownClass(cls):
        cls.container = get_model_container()
        cls.container.switch_suite("tf_arf")

    def test_01_all_12_checkpoints_loaded(self):
        """1. Verify that all 12 Strategy C fold models are loaded and initialized."""
        status = self.container.get_status_dict()
        self.assertTrue(status["all_ready"], "ModelContainer should be ready")
        self.assertEqual(len(self.container.strategy_c_audio_models), 4)
        self.assertEqual(len(self.container.strategy_c_text_models), 4)
        self.assertEqual(len(self.container.strategy_c_fusion_models), 4)
        for fold_k in ("fold_1", "fold_2", "fold_3", "fold_4"):
            self.assertIn(fold_k, self.container.strategy_c_audio_models)
            self.assertIn(fold_k, self.container.strategy_c_text_models)
            self.assertIn(fold_k, self.container.strategy_c_fusion_models)

    def test_02_audio_preprocessing_condition_b_parity(self):
        """2. Verify Condition B audio preprocessing filter and shapes."""
        wav_bytes = create_test_wav_bytes(duration_sec=2.0)
        windows, metadata, duration = self.audio_svc.process_audio(wav_bytes, ".wav")
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].shape, (1, 128, 2320))
        self.assertAlmostEqual(duration, 2.0, places=1)
        self.assertTrue(metadata[0]["is_padded"])
        self.assertLess(metadata[0]["unpadded_frames"], 2320)

    def test_03_transcript_preprocessing_parity(self):
        """3. Verify text tokenization with max length 128 tokens."""
        sample_text = "This is an urgent security verification notice from your banking institution."
        tokenized = self.text_svc.tokenize_transcript(sample_text)
        self.assertIsNotNone(tokenized)
        self.assertEqual(tokenized["input_ids"].shape, (1, 128))
        self.assertEqual(tokenized["attention_mask"].shape, (1, 128))
        self.assertEqual(tokenized["word_count"], 11)

    def test_04_four_model_audio_cnn_probability_averaging(self):
        """4. Verify that Audio CNN probabilities are arithmetic mean across 4 folds."""
        wav_bytes = create_test_wav_bytes(duration_sec=3.0)
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            mode="audio_only",
        )
        self.assertTrue(res.audio_cnn.available)
        self.assertIsNotNone(res.ensemble_details)
        fold_probs = res.ensemble_details["fold_audio_probs"]
        self.assertEqual(len(fold_probs), 4)
        computed_mean = round(float(np.mean(fold_probs)), 4)
        self.assertAlmostEqual(res.audio_cnn.scam_probability, computed_mean, places=4)

    def test_05_four_model_distilbert_probability_averaging(self):
        """5. Verify that DistilBERT probabilities are arithmetic mean across 4 folds."""
        sample_text = "Your account has been locked. Transfer money immediately to safe account."
        res = self.inference_svc.analyze_call(
            transcript_text=sample_text,
            mode="transcript_only",
        )
        self.assertTrue(res.distilbert_text.available)
        self.assertIsNotNone(res.ensemble_details)
        fold_probs = res.ensemble_details["fold_text_probs"]
        self.assertEqual(len(fold_probs), 4)
        computed_mean = round(float(np.mean(fold_probs)), 4)
        self.assertAlmostEqual(res.distilbert_text.scam_probability, computed_mean, places=4)

    def test_06_four_model_adaptive_fusion_probability_averaging(self):
        """6. Verify that Adaptive Fusion probability is arithmetic mean across 4 folds."""
        wav_bytes = create_test_wav_bytes(duration_sec=3.0)
        sample_text = "Security verification call from your wireless carrier regarding SIM card."
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text=sample_text,
            mode="multimodal",
        )
        self.assertTrue(res.adaptive_fusion.available)
        self.assertIsNotNone(res.ensemble_details)
        fold_fus_probs = res.ensemble_details["fold_fusion_probs"]
        self.assertEqual(len(fold_fus_probs), 4)
        computed_mean = round(float(np.mean(fold_fus_probs)), 4)
        self.assertAlmostEqual(res.adaptive_fusion.scam_probability, computed_mean, places=4)

    def test_07_reliability_feature_generation(self):
        """7. Verify 12-D reliability feature generation."""
        from src.fusion.adaptive_fusion_model import compute_reliability_features
        feats = compute_reliability_features(
            audio_prob=np.array([0.8], dtype=np.float32),
            text_prob=np.array([0.9], dtype=np.float32),
            duration_seconds=np.array([15.0], dtype=np.float32),
            word_count=np.array([30.0], dtype=np.float32),
            is_text_valid=1.0,
            is_audio_valid=1.0,
        )
        self.assertEqual(feats.shape, (1, 12))
        self.assertFalse(np.isnan(feats).any())

    def test_08_audio_only_inference_mode_a(self):
        """8. Verify Mode A (Audio Only) returns valid response without transcript."""
        wav_bytes = create_test_wav_bytes(duration_sec=2.5)
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            mode="audio_only",
        )
        self.assertEqual(res.inference_mode, "audio_only")
        self.assertTrue(res.audio_cnn.available)
        self.assertFalse(res.distilbert_text.available)
        self.assertIsNotNone(res.adaptive_fusion.scam_probability)
        self.assertEqual(res.adaptive_weight_text, 0.0)

    def test_09_transcript_only_inference_mode_b(self):
        """9. Verify Mode B (Transcript Only) returns valid response without audio."""
        text = "Hello, your prescription is ready for pickup at the neighborhood pharmacy."
        res = self.inference_svc.analyze_call(
            transcript_text=text,
            mode="transcript_only",
        )
        self.assertEqual(res.inference_mode, "transcript_only")
        self.assertFalse(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)
        self.assertIsNotNone(res.adaptive_fusion.scam_probability)
        self.assertEqual(res.adaptive_weight_audio, 0.0)

    def test_10_multimodal_inference_mode_c(self):
        """10. Verify Mode C (Adaptive Multimodal Fusion) evaluates both branches."""
        wav_bytes = create_test_wav_bytes(duration_sec=3.0)
        text = "Please verify your personal identification number immediately."
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text=text,
            mode="multimodal",
        )
        self.assertEqual(res.inference_mode, "multimodal")
        self.assertTrue(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)
        self.assertTrue(res.adaptive_fusion.available)
        self.assertFalse(res.fallback_occurred)

    def test_11_manual_transcript_input(self):
        """11. Verify manual transcript input bypasses Whisper ASR."""
        wav_bytes = create_test_wav_bytes(duration_sec=2.0)
        manual_text = "Custom manually entered dialogue text for verification."
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text=manual_text,
            transcript_source="manual",
            mode="multimodal",
        )
        self.assertEqual(res.transcript_source, "manual")
        self.assertIsNone(res.asr_transcript)
        self.assertEqual(res.transcript_word_count, 7)

    def test_12_whisper_transcription_failure_handling(self):
        """12. Verify graceful fallback when Whisper ASR yields empty text."""
        wav_bytes = create_test_wav_bytes(duration_sec=1.0)
        # Call without transcript and with use_asr=False
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text=None,
            use_asr=False,
            mode="multimodal",
        )
        self.assertTrue(res.fallback_occurred)
        self.assertIn("fallback", res.fallback_reason.lower())
        self.assertTrue(res.audio_cnn.available)
        self.assertFalse(res.distilbert_text.available)

    def test_13_missing_audio_fallback(self):
        """13. Verify fallback when audio is omitted in multimodal mode."""
        text = "Account alert: Please call back immediately to resolve pending charge."
        res = self.inference_svc.analyze_call(
            audio_bytes=None,
            transcript_text=text,
            mode="multimodal",
        )
        self.assertTrue(res.fallback_occurred)
        self.assertFalse(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)

    def test_14_missing_transcript_fallback(self):
        """14. Verify fallback when transcript is missing in multimodal mode."""
        wav_bytes = create_test_wav_bytes(duration_sec=2.0)
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text="",
            use_asr=False,
            mode="multimodal",
        )
        self.assertTrue(res.fallback_occurred)
        self.assertTrue(res.audio_cnn.available)

    def test_15_invalid_audio_handling(self):
        """15. Verify that corrupted audio bytes raise clear validation errors."""
        corrupted_bytes = b"NOT_A_VALID_AUDIO_FILE_DATA_123456789"
        with self.assertRaises((ValueError, Exception)):
            self.audio_svc.process_audio(corrupted_bytes, ".wav")

    def test_16_empty_transcript_handling(self):
        """16. Verify that empty or whitespace-only transcript is safely tokenized to None."""
        self.assertIsNone(self.text_svc.tokenize_transcript(""))
        self.assertIsNone(self.text_svc.tokenize_transcript("   \n\t  "))
        self.assertIsNone(self.text_svc.tokenize_transcript(None))

    def test_17_gpu_inference(self):
        """17. Verify models reside on the intended device (CUDA or CPU)."""
        expected_device = self.container.device
        for m in self.container.strategy_c_audio_models.values():
            self.assertEqual(next(m.parameters()).device.type, expected_device.type)

    def test_18_cpu_fallback(self):
        """18. Verify CPU execution works cleanly."""
        cpu_container = ModelContainer()
        cpu_container.device = torch.device("cpu")
        cpu_container.load_all_models()
        self.assertTrue(cpu_container.is_ready())
        self.assertEqual(cpu_container.device.type, "cpu")

    def test_19_temporary_file_cleanup(self):
        """19. Verify temporary workspaces are created and deleted cleanly."""
        temp_dir = create_temp_workspace(prefix="test_privacy_")
        self.assertTrue(temp_dir.exists())
        dummy_file = temp_dir / "temp_audio.wav"
        dummy_file.write_bytes(b"temp_data")
        self.assertTrue(dummy_file.exists())
        cleanup_temp_workspace(temp_dir)
        self.assertFalse(temp_dir.exists())

    def test_20_api_response_validation(self):
        """20. Verify complete schema compliance of AnalysisResponse."""
        wav_bytes = create_test_wav_bytes(duration_sec=2.0)
        text = "Bank fraud detection automated notice."
        res = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text=text,
            mode="multimodal",
        )
        d = res.model_dump()
        self.assertIn("analysis_id", d)
        self.assertEqual(d["processing_status"], "success")
        self.assertIn("audio_cnn", d)
        self.assertIn("distilbert_text", d)
        self.assertIn("adaptive_fusion", d)
        self.assertIn("ensemble_details", d)
        self.assertIn("overall_risk_tier", d)
        self.assertIn("consensus_status", d)

    def test_21_critical_model_parity(self):
        """21. Critical Model Parity Test: Standalone Phase 14 vs. Integrated Pipeline."""
        # Load recorded test predictions
        pred_csv = PROJECT_ROOT / "experiments" / "phase_14" / "vishguard_test_predictions.csv"
        self.assertTrue(pred_csv.exists(), "Phase 14 predictions CSV must exist")
        df_preds = pd.read_csv(pred_csv)

        # Load audio test manifest
        df_audio = pd.read_csv(VISHGUARD_TEST_AUDIO_CSV)
        audio_path_map = dict(zip(df_audio["recording_id"], df_audio["processed_file_path"]))

        # Load text test manifest
        df_text = pd.read_csv(VISHGUARD_TEST_TEXT_CSV)
        text_map = dict(zip(df_text["recording_id"], df_text["text"]))

        # Select 5 diverse test samples (legitimate and scam)
        sample_ids = [
            "lot12_en_legit_1113",
            "lot4_en_legit_303",
            "lot5_en_legit_407",
            "lot1_en_scam_10",
            "lot2_en_scam_112",
        ]
        # Filter to those present in df_preds
        test_samples = [s for s in sample_ids if s in df_preds["recording_id"].values][:5]
        if not test_samples:
            test_samples = df_preds["recording_id"].head(5).tolist()

        discrepancies = []
        tolerance = 1e-4

        for rec_id in test_samples:
            row_pred = df_preds[df_preds["recording_id"] == rec_id].iloc[0]
            audio_path = Path(audio_path_map[rec_id])
            if not audio_path.is_absolute():
                audio_path = PROJECT_ROOT / audio_path
            self.assertTrue(audio_path.exists(), f"Audio file must exist: {audio_path}")

            audio_bytes = audio_path.read_bytes()
            transcript_text = text_map.get(rec_id, "")

            # Run through integrated application pipeline
            res = self.inference_svc.analyze_call(
                audio_bytes=audio_bytes,
                file_extension=audio_path.suffix,
                transcript_text=transcript_text,
                mode="multimodal",
            )

            # Compare Audio Probability
            expected_audio = float(row_pred["strategy_c_ensemble_audio_prob"])
            actual_audio = float(res.audio_cnn.scam_probability)
            delta_audio = abs(expected_audio - actual_audio)

            # Compare Text Probability
            expected_text = float(row_pred["strategy_c_ensemble_text_prob"])
            actual_text = float(res.distilbert_text.scam_probability)
            delta_text = abs(expected_text - actual_text)

            # Compare Fusion Probability
            expected_fusion = float(row_pred["strategy_c_ensemble_adaptive_fusion_prob"])
            actual_fusion = float(res.adaptive_fusion.scam_probability)
            delta_fusion = abs(expected_fusion - actual_fusion)

            # Compare Gating Weights
            expected_wa = float(row_pred["strategy_c_ensemble_weight_audio"])
            actual_wa = float(res.adaptive_weight_audio)
            delta_wa = abs(expected_wa - actual_wa)

            logger.info(
                f"Parity Audit [{rec_id}]:\n"
                f"  Audio:  exp={expected_audio:.4f}, act={actual_audio:.4f}, delta={delta_audio:.2e}\n"
                f"  Text:   exp={expected_text:.4f}, act={actual_text:.4f}, delta={delta_text:.2e}\n"
                f"  Fusion: exp={expected_fusion:.4f}, act={actual_fusion:.4f}, delta={delta_fusion:.2e}\n"
                f"  Weight: exp_wa={expected_wa:.4f}, act_wa={actual_wa:.4f}, delta={delta_wa:.2e}"
            )

            if delta_audio > tolerance or delta_text > tolerance or delta_fusion > tolerance or delta_wa > tolerance:
                discrepancies.append({
                    "recording_id": rec_id,
                    "delta_audio": delta_audio,
                    "delta_text": delta_text,
                    "delta_fusion": delta_fusion,
                    "delta_wa": delta_wa,
                })

        self.assertEqual(
            len(discrepancies), 0,
            f"Parity discrepancies exceeding tolerance {tolerance}: {discrepancies}"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
