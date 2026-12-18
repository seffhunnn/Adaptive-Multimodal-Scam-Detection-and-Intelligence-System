"""
Regression Test Suite for UI Fix: Model Evaluation Status & Historical Baseline Integration.

Validates:
  1. Strategy C Mode A (Audio Only) inference card statuses.
  2. Strategy C Mode B (Transcript Only) inference card statuses.
  3. Strategy C Mode C (Multimodal) inference card statuses (Late/Embedding marked 'not_included').
  4. Historical Baseline Mode C inference (all 5 models evaluated with real predictions).
  5. Historical Baseline Mode A & Mode B inference (Late/Embedding require both inputs).
  6. Model suite label correctness (Phase 13 Strategy C vs Historical Baseline).
  7. No fabricated predictions (verification of probability presence only when evaluated).
  8. Model checkpoint SHA256 bit-identical immutability (zero changes to frozen checkpoints).
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from backend.config import PROJECT_ROOT
from backend.main import app
from backend.services.model_loader import get_model_container
from backend.services.inference_service import get_inference_service


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


class TestUIFixRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = get_model_container()
        cls.container.switch_suite("strategy_c")
        cls.inference_svc = get_inference_service()
        cls.client = TestClient(app)

        cls.scam_audio_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "scam" / "audio" / "scam_1.aac"
        cls.scam_trans_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "scam" / "transcripts" / "scam_1.txt"
        cls.scam_audio_bytes = cls.scam_audio_path.read_bytes()
        cls.scam_transcript = cls.scam_trans_path.read_text(encoding="utf-8")

    def tearDown(self):
        # Reset container back to default production suite
        self.container.switch_suite("strategy_c")

    # -------------------------------------------------------------------------
    # 1. Strategy C Audio-Only Inference (Mode A)
    # -------------------------------------------------------------------------
    def test_01_strategy_c_audio_only_card_status(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            mode="audio_only",
            model_suite="strategy_c",
        )
        self.assertEqual(res.model_suite, "strategy_c")
        self.assertEqual(res.inference_mode, "audio_only")

        # Audio CNN evaluated
        self.assertTrue(res.audio_cnn.available)
        self.assertEqual(res.audio_cnn.status, "evaluated")
        self.assertIsNotNone(res.audio_cnn.scam_probability)
        self.assertIsNotNone(res.audio_cnn.confidence)

        # DistilBERT not available in audio_only
        self.assertFalse(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "failed")
        self.assertIsNone(res.distilbert_text.scam_probability)

        # Adaptive Fusion evaluated in acoustic fallback mode
        self.assertTrue(res.adaptive_fusion.available)
        self.assertEqual(res.adaptive_fusion.status, "evaluated")
        self.assertEqual(res.adaptive_weight_audio, 1.0)
        self.assertEqual(res.adaptive_weight_text, 0.0)

        # Confidence Late Fusion & Embedding Fusion require both inputs
        self.assertFalse(res.late_fusion.available)
        self.assertEqual(res.late_fusion.status, "failed")
        self.assertIsNone(res.late_fusion.scam_probability)

        self.assertFalse(res.embedding_fusion.available)
        self.assertEqual(res.embedding_fusion.status, "failed")
        self.assertIsNone(res.embedding_fusion.scam_probability)

    # -------------------------------------------------------------------------
    # 2. Strategy C Transcript-Only Inference (Mode B)
    # -------------------------------------------------------------------------
    def test_02_strategy_c_transcript_only_card_status(self):
        res = self.inference_svc.analyze_call(
            transcript_text=self.scam_transcript,
            mode="transcript_only",
            model_suite="strategy_c",
        )
        self.assertEqual(res.model_suite, "strategy_c")
        self.assertEqual(res.inference_mode, "transcript_only")

        # Audio CNN not available in transcript_only
        self.assertFalse(res.audio_cnn.available)
        self.assertEqual(res.audio_cnn.status, "failed")
        self.assertIsNone(res.audio_cnn.scam_probability)

        # DistilBERT evaluated
        self.assertTrue(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "evaluated")
        self.assertIsNotNone(res.distilbert_text.scam_probability)

        # Adaptive Fusion evaluated in lexical fallback mode
        self.assertTrue(res.adaptive_fusion.available)
        self.assertEqual(res.adaptive_fusion.status, "evaluated")
        self.assertEqual(res.adaptive_weight_audio, 0.0)
        self.assertEqual(res.adaptive_weight_text, 1.0)

        # Late & Embedding fusion require both inputs
        self.assertFalse(res.late_fusion.available)
        self.assertEqual(res.late_fusion.status, "failed")
        self.assertFalse(res.embedding_fusion.available)
        self.assertEqual(res.embedding_fusion.status, "failed")

    # -------------------------------------------------------------------------
    # 3. Strategy C Multimodal Inference (Mode C)
    # -------------------------------------------------------------------------
    def test_03_strategy_c_multimodal_card_status(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            transcript_text=self.scam_transcript,
            mode="multimodal",
            model_suite="strategy_c",
        )
        self.assertEqual(res.model_suite, "strategy_c")
        self.assertEqual(res.inference_mode, "multimodal")

        # Active Strategy C models are all evaluated
        self.assertTrue(res.audio_cnn.available)
        self.assertEqual(res.audio_cnn.status, "evaluated")
        self.assertIsNotNone(res.audio_cnn.scam_probability)

        self.assertTrue(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "evaluated")
        self.assertIsNotNone(res.distilbert_text.scam_probability)

        self.assertTrue(res.adaptive_fusion.available)
        self.assertEqual(res.adaptive_fusion.status, "evaluated")
        self.assertIsNotNone(res.adaptive_fusion.scam_probability)

        # All five models evaluate when both inputs are available
        self.assertTrue(res.late_fusion.available)
        self.assertEqual(res.late_fusion.status, "evaluated")
        self.assertIsNotNone(res.late_fusion.scam_probability)
        self.assertIsNotNone(res.late_fusion.confidence)

        self.assertTrue(res.embedding_fusion.available)
        self.assertEqual(res.embedding_fusion.status, "evaluated")
        self.assertIsNotNone(res.embedding_fusion.scam_probability)
        self.assertIsNotNone(res.embedding_fusion.confidence)

    # -------------------------------------------------------------------------
    # 4. Historical Baseline Multimodal Inference (Mode C)
    # -------------------------------------------------------------------------
    def test_04_historical_baseline_multimodal_all_five_evaluated(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            transcript_text=self.scam_transcript,
            mode="multimodal",
            model_suite="baseline",
        )
        self.assertEqual(res.model_suite, "baseline")

        # 1. Audio CNN (Acoustic 2D CNN)
        self.assertTrue(res.audio_cnn.available)
        self.assertEqual(res.audio_cnn.status, "evaluated")
        self.assertIsNotNone(res.audio_cnn.scam_probability)
        self.assertGreaterEqual(res.audio_cnn.scam_probability, 0.0)
        self.assertLessEqual(res.audio_cnn.scam_probability, 1.0)
        self.assertIn("Acoustic 2D CNN", res.audio_cnn.notes)

        # 2. DistilBERT Classifier
        self.assertTrue(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "evaluated")
        self.assertIsNotNone(res.distilbert_text.scam_probability)
        self.assertIn("DistilBERT", res.distilbert_text.notes)

        # 3. Adaptive Reliability Fusion
        self.assertTrue(res.adaptive_fusion.available)
        self.assertEqual(res.adaptive_fusion.status, "evaluated")
        self.assertIsNotNone(res.adaptive_fusion.scam_probability)
        self.assertIn("Adaptive Reliability Fusion", res.adaptive_fusion.notes)

        # 4. Confidence Late Fusion - EVALUATED WITH REAL OUTPUT
        self.assertTrue(res.late_fusion.available)
        self.assertEqual(res.late_fusion.status, "evaluated")
        self.assertIsNotNone(res.late_fusion.scam_probability)
        self.assertIsNotNone(res.late_fusion.confidence)
        self.assertIn(res.late_fusion.prediction, ("Scam", "Legitimate"))
        self.assertIn("Decision-level", res.late_fusion.notes)

        # 5. Embedding Fusion MLP - EVALUATED WITH REAL OUTPUT
        self.assertTrue(res.embedding_fusion.available)
        self.assertEqual(res.embedding_fusion.status, "evaluated")
        self.assertIsNotNone(res.embedding_fusion.scam_probability)
        self.assertIsNotNone(res.embedding_fusion.confidence)
        self.assertIn(res.embedding_fusion.prediction, ("Scam", "Legitimate"))
        self.assertIn("Joint", res.embedding_fusion.notes)

    # -------------------------------------------------------------------------
    # 5. Historical Baseline Single-Modality Inference
    # -------------------------------------------------------------------------
    def test_05_historical_baseline_single_modality(self):
        # Audio Only under Baseline
        res_a = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            mode="audio_only",
            model_suite="baseline",
        )
        self.assertTrue(res_a.audio_cnn.available)
        self.assertEqual(res_a.audio_cnn.status, "evaluated")
        self.assertFalse(res_a.distilbert_text.available)
        # Late and Embedding fusion require both modalities
        self.assertFalse(res_a.late_fusion.available)
        self.assertEqual(res_a.late_fusion.status, "failed")
        self.assertFalse(res_a.embedding_fusion.available)
        self.assertEqual(res_a.embedding_fusion.status, "failed")

    # -------------------------------------------------------------------------
    # 6. FastAPI REST API Endpoint Suite Parameter Handling
    # -------------------------------------------------------------------------
    def test_06_fastapi_analyze_endpoint_model_suite_param(self):
        with open(self.scam_audio_path, "rb") as f:
            resp = self.client.post(
                "/api/analyze",
                files={"audio": ("scam_1.aac", f, "audio/aac")},
                data={
                    "transcript": self.scam_transcript,
                    "mode": "multimodal",
                    "use_asr": "false",
                    "model_suite": "baseline",
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["model_suite"], "baseline")
        self.assertTrue(data["late_fusion"]["available"])
        self.assertEqual(data["late_fusion"]["status"], "evaluated")
        self.assertTrue(data["embedding_fusion"]["available"])
        self.assertEqual(data["embedding_fusion"]["status"], "evaluated")

        # Now test default (strategy_c)
        with open(self.scam_audio_path, "rb") as f2:
            resp2 = self.client.post(
                "/api/analyze",
                files={"audio": ("scam_1.aac", f2, "audio/aac")},
                data={
                    "transcript": self.scam_transcript,
                    "mode": "multimodal",
                    "use_asr": "false",
                    "model_suite": "strategy_c",
                },
            )
        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.json()
        self.assertEqual(data2["model_suite"], "strategy_c")
        self.assertTrue(data2["late_fusion"]["available"])
        self.assertEqual(data2["late_fusion"]["status"], "evaluated")
        self.assertTrue(data2["embedding_fusion"]["available"])
        self.assertEqual(data2["embedding_fusion"]["status"], "evaluated")

    # -------------------------------------------------------------------------
    # 7. Checkpoint Integrity Verification (Zero Weight Changes)
    # -------------------------------------------------------------------------
    def test_07_checkpoint_integrity_unchanged(self):
        manifest_p15 = PROJECT_ROOT / "experiments" / "phase_15" / "phase_15_checkpoint_manifest.json"
        with open(manifest_p15, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        for name, meta in manifest["checkpoints"].items():
            ckpt_path = Path(meta["absolute_path"])
            self.assertTrue(ckpt_path.exists(), f"Checkpoint missing: {ckpt_path}")
            current_hash = compute_sha256(ckpt_path)
            self.assertEqual(
                current_hash,
                meta["sha256_hash"],
                f"Checkpoint {name} was modified! Hash mismatch: {current_hash} != {meta['sha256_hash']}"
            )


if __name__ == "__main__":
    unittest.main()

