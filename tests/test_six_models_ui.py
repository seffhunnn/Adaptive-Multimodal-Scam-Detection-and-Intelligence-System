"""
Test Suite for Six-Model Prediction UI and Live Inference Pipeline.

Verifies:
  1. All 6 original models are registered, loaded, and ready:
     - Original Adaptive Reliability Fusion (12-D) [Proposed Fusion Model]
     - AudioResNet18 [Existing CNN Baseline]
     - AudioScamCNN [Custom 4-block CNN]
     - DistilBERT Transcript Classifier
     - Confidence-Aware Late Fusion
     - Embedding Fusion Network
  2. Live inference from uploaded audio + transcript computes actual live predictions,
     scam probabilities, confidence scores, and modality tags for all 6 models.
  3. The research comparison highlights:
     - Original Adaptive Reliability Fusion (Proposed Fusion Model)
     - AudioResNet18 (Existing CNN Baseline)
  4. TF-ARF is completely absent from the 6-model comparison and active inference.
  5. Checkpoints are strictly immutable (SHA-256 match).
  6. Frontend templates display the 6 models symmetrically with highlight badges.
"""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import (
    PROJECT_ROOT,
    CANONICAL_AUDIO_CNN_PATH,
    CANONICAL_RESNET18_PATH,
    CANONICAL_DISTILBERT_PATH,
    CANONICAL_LATE_FUSION_PATH,
    CANONICAL_EMBEDDING_FUSION_PATH,
    CANONICAL_ADAPTIVE_FUSION_PATH,
    CANONICAL_HASHES,
)
from backend.main import app
from backend.services.model_loader import get_model_container
from backend.services.inference_service import get_inference_service


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


class TestSixModelsUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = get_model_container()
        cls.container.switch_suite("canonical")
        cls.inference_svc = get_inference_service()
        cls.client = TestClient(app)

        cls.scam_audio_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "scam" / "audio" / "scam_1.aac"
        cls.scam_trans_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "scam" / "transcripts" / "scam_1.txt"
        cls.scam_audio_bytes = cls.scam_audio_path.read_bytes()
        cls.scam_transcript = cls.scam_trans_path.read_text(encoding="utf-8")

        cls.legit_audio_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "legitimate" / "audio" / "normal_17.wav"
        cls.legit_trans_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "legitimate" / "transcripts" / "normal_17.txt"
        cls.legit_audio_bytes = cls.legit_audio_path.read_bytes()
        cls.legit_transcript = cls.legit_trans_path.read_text(encoding="utf-8")

    def tearDown(self):
        self.container.switch_suite("canonical")

    def test_01_all_six_checkpoints_immutable(self):
        """Verify that all 6 checkpoints exist and match their canonical SHA-256 hashes."""
        checkpoints = {
            "AudioScamCNN": (CANONICAL_AUDIO_CNN_PATH, CANONICAL_HASHES["AudioScamCNN"]),
            "AudioResNet18": (CANONICAL_RESNET18_PATH, CANONICAL_HASHES["AudioResNet18"]),
            "DistilBERT": (CANONICAL_DISTILBERT_PATH, CANONICAL_HASHES["DistilBERT"]),
            "LateFusion": (CANONICAL_LATE_FUSION_PATH, CANONICAL_HASHES["LateFusion"]),
            "EmbeddingFusion": (CANONICAL_EMBEDDING_FUSION_PATH, CANONICAL_HASHES["EmbeddingFusion"]),
            "AdaptiveFusion_Phase7": (CANONICAL_ADAPTIVE_FUSION_PATH, CANONICAL_HASHES["AdaptiveFusion_Phase7"]),
        }
        for name, (path, expected_hash) in checkpoints.items():
            self.assertTrue(path.exists(), f"Checkpoint missing: {path}")
            current_hash = compute_sha256(path)
            self.assertEqual(current_hash, expected_hash, f"Hash mismatch for {name}: {current_hash} vs {expected_hash}")

    def test_02_model_container_loads_six_models(self):
        """Verify model container diagnostics report exactly 6 ready models in canonical suite."""
        self.container.switch_suite("canonical")
        status = self.container.get_status_dict()
        self.assertEqual(status["suite"], "canonical")
        self.assertEqual(status["total_models"], 6)
        self.assertTrue(status["all_ready"])
        self.assertEqual(len(status["models"]), 6)

        model_names = [m["name"] for m in status["models"]]
        self.assertTrue(any("Adaptive Reliability Fusion" in n for n in model_names))
        self.assertTrue(any("AudioResNet18" in n for n in model_names))
        self.assertTrue(any("AudioScamCNN" in n for n in model_names))
        self.assertTrue(any("DistilBERT" in n for n in model_names))
        self.assertTrue(any("Late Fusion" in n for n in model_names))
        self.assertTrue(any("Embedding Fusion" in n for n in model_names))

    def test_03_live_inference_evaluates_all_six_models_multimodal(self):
        """Upload audio + transcript and verify live predictions for all 6 models."""
        files = {
            "audio": ("scam_1.aac", self.scam_audio_bytes, "audio/aac"),
        }
        data = {
            "transcript": self.scam_transcript,
            "mode": "multimodal",
            "model_suite": "canonical",
        }
        resp = self.client.post("/api/analyze", files=files, data=data)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        self.assertEqual(body["processing_status"], "success")
        self.assertEqual(body["model_suite"], "canonical")

        # Primary decision model must be Adaptive Reliability Fusion (12-D)
        self.assertIsNotNone(body["adaptive_fusion"])
        self.assertTrue(body["adaptive_fusion"]["available"])
        self.assertIn(body["overall_classification"], ["Likely Legitimate", "Indeterminate", "Elevated Scam Risk"])

        # Model comparison list must contain exactly 6 models
        comp = body["model_comparison"]
        self.assertEqual(len(comp), 6, f"Expected 6 models in comparison, got {len(comp)}")

        comp_keys = [m["key"] for m in comp]
        expected_keys = ["adaptive_fusion", "audio_resnet", "audio_cnn", "distilbert_text", "late_fusion", "embedding_fusion"]
        self.assertEqual(comp_keys, expected_keys)

        # Check highlighting:
        # 1. Proposed fusion model
        adaptive_card = comp[0]
        self.assertEqual(adaptive_card["key"], "adaptive_fusion")
        self.assertTrue(adaptive_card["is_primary"])
        self.assertEqual(adaptive_card["highlight_label"], "PROPOSED FUSION MODEL")
        self.assertEqual(adaptive_card["input_type"], "AUDIO + TRANSCRIPT")
        self.assertIsNotNone(adaptive_card["scam_probability"])
        self.assertIsNotNone(adaptive_card["confidence"])
        self.assertIn(adaptive_card["predicted_class"], ["Scam", "Legitimate"])

        # 2. Existing CNN baseline
        resnet_card = comp[1]
        self.assertEqual(resnet_card["key"], "audio_resnet")
        self.assertFalse(resnet_card["is_primary"])
        self.assertEqual(resnet_card["highlight_label"], "EXISTING CNN BASELINE")
        self.assertEqual(resnet_card["input_type"], "AUDIO")
        self.assertIsNotNone(resnet_card["scam_probability"])
        self.assertIsNotNone(resnet_card["confidence"])
        self.assertIn(resnet_card["predicted_class"], ["Scam", "Legitimate"])

        # Check all 6 cards have valid live metrics
        for card in comp:
            self.assertIsNotNone(card["name"])
            self.assertIsNotNone(card["input_type"])
            self.assertIn(card["input_type"], ["AUDIO", "TRANSCRIPT", "AUDIO + TRANSCRIPT"])
            self.assertIsNotNone(card["scam_probability"], f"Model {card['name']} has None scam_probability")
            self.assertGreaterEqual(card["scam_probability"], 0.0)
            self.assertLessEqual(card["scam_probability"], 1.0)
            self.assertIsNotNone(card["confidence"], f"Model {card['name']} has None confidence")
            self.assertGreaterEqual(card["confidence"], 0.50)
            self.assertIn(card["predicted_class"], ["Scam", "Legitimate"])

        # Confirm TF-ARF is absent
        self.assertNotIn("tf_arf", comp_keys)
        self.assertIsNone(body.get("tf_arf"))

    def test_04_live_inference_on_legitimate_call(self):
        """Verify all 6 models produce genuine predictions on legitimate sample."""
        files = {
            "audio": ("normal_17.wav", self.legit_audio_bytes, "audio/wav"),
        }
        data = {
            "transcript": self.legit_transcript,
            "mode": "multimodal",
            "model_suite": "canonical",
        }
        resp = self.client.post("/api/analyze", files=files, data=data)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        comp = body["model_comparison"]
        self.assertEqual(len(comp), 6)

        # Confirm all 6 models evaluated with valid live probabilities
        for card in comp:
            self.assertIsNotNone(card["scam_probability"])
            self.assertGreaterEqual(card["scam_probability"], 0.0)
            self.assertLessEqual(card["scam_probability"], 1.0)
            self.assertIsNotNone(card["confidence"])
            self.assertGreaterEqual(card["confidence"], 0.50)
            self.assertIn(card["predicted_class"], ["Scam", "Legitimate"])

    def test_05_frontend_assets_reference_six_models(self):
        """Inspect frontend files to ensure 6 models and proper highlight badges are configured."""
        results_js_path = PROJECT_ROOT / "frontend" / "js" / "results.js"
        results_css_path = PROJECT_ROOT / "frontend" / "css" / "results.css"
        index_html_path = PROJECT_ROOT / "frontend" / "index.html"

        js_content = results_js_path.read_text(encoding="utf-8")
        css_content = results_css_path.read_text(encoding="utf-8")
        html_content = index_html_path.read_text(encoding="utf-8")

        # 1. results.js references
        self.assertIn("Original Adaptive Reliability Fusion (12-D)", js_content)
        self.assertIn("AudioResNet18", js_content)
        self.assertIn("PROPOSED FUSION MODEL", js_content)
        self.assertIn("EXISTING CNN BASELINE", js_content)
        self.assertIn("Multi-Model Analysis &amp; Comparison Suite (6 Models)", js_content)

        # 2. results.css badges
        self.assertIn(".badge-proposed-fusion", css_content)
        self.assertIn(".badge-baseline-benchmark", css_content)
        self.assertIn(".model-card.proposed-fusion-card", css_content)
        self.assertIn(".model-card.baseline-benchmark-card", css_content)

        # 3. index.html texts
        self.assertIn("six complementary deep learning models", html_content)
        self.assertIn("Original Adaptive Reliability Fusion (12-D — Proposed Fusion Model)", html_content)
        self.assertIn("AudioResNet18", html_content)


if __name__ == "__main__":
    unittest.main()
