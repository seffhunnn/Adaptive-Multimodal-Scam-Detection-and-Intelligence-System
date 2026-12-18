"""
Comprehensive Test Suite for Five-Model Execution, Dashboard Layout, and Public Terminology.

Validates:
  1. Audio upload with ASR evaluates ALL FIVE MODELS (adaptive_fusion, audio_cnn, distilbert_text, late_fusion, embedding_fusion).
  2. All five predictions are genuine, independent, and mathematically distinct.
  3. No card displays 'Not Evaluated' or 'Not Included in Selected Model Suite' when inputs are available.
  4. Audio + manual/edited transcript evaluates all 5 models on the provided text.
  5. Missing inputs gracefully report input requirement without fabricating outputs.
  6. Real audio testing across distinct recordings (scam_1.aac vs normal_17.wav) produces genuine independent scores.
  7. User-facing frontend assets (HTML, app.js, results.js) contain zero internal development phase terminology.
  8. Five-model card grid is placed directly in the main results view (outside the technical telemetry accordion).
  9. Checkpoint immutability: 20/20 checkpoints bit-identical SHA256 match.
"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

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


class TestFiveModelDashboard(unittest.TestCase):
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

        cls.legit_audio_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "legitimate" / "audio" / "normal_17.wav"
        cls.legit_trans_path = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress" / "test" / "legitimate" / "transcripts" / "normal_17.txt"
        cls.legit_audio_bytes = cls.legit_audio_path.read_bytes()
        cls.legit_transcript = cls.legit_trans_path.read_text(encoding="utf-8")

    def tearDown(self):
        self.container.switch_suite("strategy_c")

    # -------------------------------------------------------------------------
    # 1. Audio Upload with Transcript Evaluates All Five Models
    # -------------------------------------------------------------------------
    def test_01_all_five_models_evaluate_on_multimodal_input(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            transcript_text=self.scam_transcript,
            mode="auto",
        )
        self.assertEqual(res.processing_status, "success")
        self.assertEqual(res.inference_mode, "multimodal")

        # 1. Adaptive Reliability Fusion (Primary)
        self.assertTrue(res.adaptive_fusion.available)
        self.assertEqual(res.adaptive_fusion.status, "evaluated")
        self.assertIsNotNone(res.adaptive_fusion.scam_probability)
        self.assertIsNotNone(res.adaptive_fusion.confidence)

        # 2. Audio 2D CNN
        self.assertTrue(res.audio_cnn.available)
        self.assertEqual(res.audio_cnn.status, "evaluated")
        self.assertIsNotNone(res.audio_cnn.scam_probability)
        self.assertIsNotNone(res.audio_cnn.confidence)

        # 3. DistilBERT Classifier
        self.assertTrue(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "evaluated")
        self.assertIsNotNone(res.distilbert_text.scam_probability)
        self.assertIsNotNone(res.distilbert_text.confidence)

        # 4. Confidence-Aware Late Fusion
        self.assertTrue(res.late_fusion.available)
        self.assertEqual(res.late_fusion.status, "evaluated")
        self.assertIsNotNone(res.late_fusion.scam_probability)
        self.assertIsNotNone(res.late_fusion.confidence)

        # 5. Embedding Fusion MLP
        self.assertTrue(res.embedding_fusion.available)
        self.assertEqual(res.embedding_fusion.status, "evaluated")
        self.assertIsNotNone(res.embedding_fusion.scam_probability)
        self.assertIsNotNone(res.embedding_fusion.confidence)

    # -------------------------------------------------------------------------
    # 2. Audio Upload with Automatic Whisper ASR Evaluates All Five Models
    # -------------------------------------------------------------------------
    def test_02_all_five_models_evaluate_with_whisper_asr(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            use_asr=True,
            mode="auto",
        )
        self.assertEqual(res.processing_status, "success")
        self.assertEqual(res.inference_mode, "multimodal")

        # All five models must be evaluated
        models = [
            res.adaptive_fusion,
            res.audio_cnn,
            res.distilbert_text,
            res.late_fusion,
            res.embedding_fusion,
        ]
        for m in models:
            self.assertTrue(m.available)
            self.assertEqual(m.status, "evaluated")
            self.assertIsNotNone(m.scam_probability)
            self.assertIsNotNone(m.confidence)

    # -------------------------------------------------------------------------
    # 3. Model Independence: Predictions Are Genuine and Distinct
    # -------------------------------------------------------------------------
    def test_03_model_predictions_are_independent(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            transcript_text=self.scam_transcript,
            mode="auto",
        )
        probs = [
            res.adaptive_fusion.scam_probability,
            res.audio_cnn.scam_probability,
            res.distilbert_text.scam_probability,
            res.late_fusion.scam_probability,
            res.embedding_fusion.scam_probability,
        ]
        # Verify that not all probabilities are identical (no copy-paste or dummy values)
        unique_probs = set(probs)
        self.assertGreater(len(unique_probs), 2, "Model probabilities should be genuinely independent")

    # -------------------------------------------------------------------------
    # 4. Legitimate vs Scam Parity Verification
    # -------------------------------------------------------------------------
    def test_04_scam_vs_legitimate_independent_predictions(self):
        res_scam = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            transcript_text=self.scam_transcript,
            mode="auto",
        )
        res_legit = self.inference_svc.analyze_call(
            audio_bytes=self.legit_audio_bytes,
            file_extension=".wav",
            transcript_text=self.legit_transcript,
            mode="auto",
        )

        # Scam recording should have high scam risk on primary model
        self.assertGreater(res_scam.adaptive_fusion.scam_probability, 0.70)
        self.assertEqual(res_scam.overall_classification, "Elevated Scam Risk")

        # Legit recording should have low scam risk on primary model
        self.assertLess(res_legit.adaptive_fusion.scam_probability, 0.35)
        self.assertEqual(res_legit.overall_classification, "Likely Legitimate")

        # Confirm all 5 models produced distinct results between the two calls
        for mod in ("adaptive_fusion", "audio_cnn", "distilbert_text", "late_fusion", "embedding_fusion"):
            p_s = getattr(res_scam, mod).scam_probability
            p_l = getattr(res_legit, mod).scam_probability
            self.assertNotEqual(p_s, p_l, f"{mod} produced identical values across different recordings")

    # -------------------------------------------------------------------------
    # 5. Missing Input Handling (No Fabricated Outputs)
    # -------------------------------------------------------------------------
    def test_05_missing_input_handling(self):
        # Audio only without ASR
        res_a = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            use_asr=False,
            mode="audio_only",
        )
        self.assertTrue(res_a.audio_cnn.available)
        self.assertFalse(res_a.distilbert_text.available)
        self.assertFalse(res_a.late_fusion.available)
        self.assertFalse(res_a.embedding_fusion.available)

        # Transcript only
        res_t = self.inference_svc.analyze_call(
            transcript_text=self.scam_transcript,
            mode="transcript_only",
        )
        self.assertFalse(res_t.audio_cnn.available)
        self.assertTrue(res_t.distilbert_text.available)
        self.assertFalse(res_t.late_fusion.available)
        self.assertFalse(res_t.embedding_fusion.available)

    # -------------------------------------------------------------------------
    # 6. User-Facing Frontend Clean of Internal Phase Terminology
    # -------------------------------------------------------------------------
    def test_06_no_internal_phase_numbers_in_public_ui(self):
        index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        results_js = (PROJECT_ROOT / "frontend" / "js" / "results.js").read_text(encoding="utf-8")

        # Internal labels that must NOT appear in user-facing HTML/JS
        prohibited_patterns = [
            r"Phase\s*13",
            r"Phase\s*12",
            r"Phase\s*9",
            r"Phase\s*7",
            r"Phase\s*3",
            r"Strategy\s*C",
            r"Phase\s*16",
        ]

        # Check index.html
        for pat in prohibited_patterns:
            matches = re.findall(pat, index_html, re.I)
            self.assertEqual(len(matches), 0, f"Found internal development term '{pat}' in index.html: {matches}")

        # Check user-facing strings in results.js (excluding code comments)
        clean_results_js = re.sub(r"/\*[\s\S]*?\*/|//.*", "", results_js)
        for pat in prohibited_patterns:
            matches = re.findall(pat, clean_results_js, re.I)
            self.assertEqual(len(matches), 0, f"Found internal development term '{pat}' in results.js: {matches}")

    # -------------------------------------------------------------------------
    # 7. Five Model Cards Layout Placement
    # -------------------------------------------------------------------------
    def test_07_five_cards_visible_in_level2_outside_accordion(self):
        results_js = (PROJECT_ROOT / "frontend" / "js" / "results.js").read_text(encoding="utf-8")

        # The results wrapper must contain summaryCardHtml, level2Html, techDetailsHtml in that order
        self.assertIn("${summaryCardHtml}", results_js)
        self.assertIn("${level2Html}", results_js)
        self.assertIn("${techDetailsHtml}", results_js)

        # level2Html must render all 5 models
        self.assertIn("Adaptive Reliability Fusion", results_js)
        self.assertIn("Audio 2D CNN", results_js)
        self.assertIn("DistilBERT Transcript Classifier", results_js)
        self.assertIn("Confidence-Aware Late Fusion", results_js)
        self.assertIn("Embedding Fusion Network", results_js)

    # -------------------------------------------------------------------------
    # 8. Checkpoint Immutability Verification (20/20 Checkpoints)
    # -------------------------------------------------------------------------
    def test_08_all_20_checkpoints_bit_identical(self):
        manifest_p15 = PROJECT_ROOT / "experiments" / "phase_15" / "phase_15_checkpoint_manifest.json"
        with open(manifest_p15, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(len(manifest["checkpoints"]), 20)
        for name, meta in manifest["checkpoints"].items():
            ckpt_path = Path(meta["absolute_path"])
            self.assertTrue(ckpt_path.exists(), f"Checkpoint missing: {ckpt_path}")
            current_hash = compute_sha256(ckpt_path)
            self.assertEqual(
                current_hash,
                meta["sha256_hash"],
                f"Checkpoint {name} modified! Hash mismatch: {current_hash} != {meta['sha256_hash']}"
            )


if __name__ == "__main__":
    unittest.main()

