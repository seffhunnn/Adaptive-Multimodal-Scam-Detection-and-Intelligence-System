"""
Automated Test Suite for UI Simplification & Automatic Inference Routing.

Validates:
  1. Auto-routing: Audio Only (mode="auto" with audio, no text, use_asr=False) -> Audio CNN evaluated.
  2. Auto-routing: Transcript Only (mode="auto" with text, no audio) -> DistilBERT evaluated.
  3. Auto-routing: Multimodal (mode="auto" with audio + transcript) -> Adaptive Fusion evaluated.
  4. Auto-routing: Audio without transcript + use_asr=True -> Whisper ASR auto-transcribes into Multimodal.
  5. Provenance integrity: Never silently claim multimodal if only single modality evaluated.
  6. Default suite: Phase 13 Strategy C is default when unspecified.
  7. Developer override: Historical Baseline accessible via model_suite="baseline".
  8. Frontend static contracts: Selectors removed, button text is 'Analyse Conversation', accordion configured.
  9. Checkpoint immutability: 20/20 checkpoints bit-identical SHA256 verification.
"""

from __future__ import annotations

import hashlib
import json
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


class TestAutoRoutingAndSimplifiedUI(unittest.TestCase):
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
        self.container.switch_suite("strategy_c")

    # -------------------------------------------------------------------------
    # 1. Auto-routing: Audio Only (no transcript, use_asr=False)
    # -------------------------------------------------------------------------
    def test_01_auto_route_audio_only(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            mode="auto",
            use_asr=False,
            model_suite="strategy_c",
        )
        self.assertEqual(res.inference_mode, "audio_only")
        self.assertEqual(res.model_suite, "strategy_c")
        self.assertTrue(res.audio_cnn.available)
        self.assertEqual(res.audio_cnn.status, "evaluated")
        self.assertFalse(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "failed")
        self.assertEqual(res.consensus_status, "single_modality")

    # -------------------------------------------------------------------------
    # 2. Auto-routing: Transcript Only (no audio)
    # -------------------------------------------------------------------------
    def test_02_auto_route_transcript_only(self):
        res = self.inference_svc.analyze_call(
            transcript_text=self.scam_transcript,
            mode="auto",
            model_suite="strategy_c",
        )
        self.assertEqual(res.inference_mode, "transcript_only")
        self.assertEqual(res.model_suite, "strategy_c")
        self.assertFalse(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)
        self.assertEqual(res.distilbert_text.status, "evaluated")
        self.assertEqual(res.consensus_status, "single_modality")

    # -------------------------------------------------------------------------
    # 3. Auto-routing: Audio + Transcript -> Multimodal
    # -------------------------------------------------------------------------
    def test_03_auto_route_multimodal(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            transcript_text=self.scam_transcript,
            mode="auto",
            model_suite="strategy_c",
        )
        self.assertEqual(res.inference_mode, "multimodal")
        self.assertEqual(res.model_suite, "strategy_c")
        self.assertTrue(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)
        self.assertTrue(res.adaptive_fusion.available)
        self.assertFalse(res.fallback_occurred)
        self.assertIsNotNone(res.adaptive_weight_audio)
        self.assertIsNotNone(res.adaptive_weight_text)

    # -------------------------------------------------------------------------
    # 4. Auto-routing: Audio with no transcript + use_asr=True -> Whisper ASR
    # -------------------------------------------------------------------------
    def test_04_auto_route_audio_with_whisper_asr(self):
        res = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            mode="auto",
            use_asr=True,
            model_suite="strategy_c",
        )
        self.assertEqual(res.inference_mode, "multimodal")
        self.assertTrue(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)
        self.assertEqual(res.transcript_source, "asr_auto")
        self.assertIsNotNone(res.asr_transcript)
        self.assertGreater(len(res.asr_transcript), 0)

    # -------------------------------------------------------------------------
    # 5. Fallback & Single-Modality Provenance Integrity
    # -------------------------------------------------------------------------
    def test_05_provenance_never_falsely_claims_multimodal(self):
        # Audio-only
        res_a = self.inference_svc.analyze_call(
            audio_bytes=self.scam_audio_bytes,
            file_extension=".aac",
            mode="audio_only",
            model_suite="strategy_c",
        )
        self.assertEqual(res_a.consensus_status, "single_modality")
        self.assertFalse(res_a.distilbert_text.available)

        # Transcript-only
        res_t = self.inference_svc.analyze_call(
            transcript_text=self.scam_transcript,
            mode="transcript_only",
            model_suite="strategy_c",
        )
        self.assertEqual(res_t.consensus_status, "single_modality")
        self.assertFalse(res_t.audio_cnn.available)

    # -------------------------------------------------------------------------
    # 6. Default Model Suite is Strategy C
    # -------------------------------------------------------------------------
    def test_06_default_suite_is_strategy_c(self):
        resp = self.client.post(
            "/api/analyze",
            files={"audio": ("test.aac", self.scam_audio_bytes, "audio/aac")},
            data={"transcript": self.scam_transcript, "mode": "auto"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["model_suite"], "strategy_c")
        self.assertIn("Acoustic 2D CNN", data["audio_cnn"]["notes"])

    # -------------------------------------------------------------------------
    # 7. Developer Override to Historical Baseline Works
    # -------------------------------------------------------------------------
    def test_07_developer_override_historical_baseline(self):
        resp = self.client.post(
            "/api/analyze",
            files={"audio": ("test.aac", self.scam_audio_bytes, "audio/aac")},
            data={
                "transcript": self.scam_transcript,
                "mode": "auto",
                "model_suite": "baseline",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["model_suite"], "baseline")
        self.assertTrue(data["late_fusion"]["available"])
        self.assertTrue(data["embedding_fusion"]["available"])
        self.assertEqual(data["late_fusion"]["status"], "evaluated")
        self.assertEqual(data["embedding_fusion"]["status"], "evaluated")

    # -------------------------------------------------------------------------
    # 8. Frontend Static Assets Conform to Simplified UI Contracts
    # -------------------------------------------------------------------------
    def test_08_frontend_static_contracts(self):
        index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")
        results_js = (PROJECT_ROOT / "frontend" / "js" / "results.js").read_text(encoding="utf-8")

        # 1. Selectors removed from index.html
        self.assertNotIn('id="modeMultimodalBtn"', index_html)
        self.assertNotIn('id="modeAudioOnlyBtn"', index_html)
        self.assertNotIn('id="modeTranscriptOnlyBtn"', index_html)
        self.assertNotIn('id="suiteStrategyCBtn"', index_html)
        self.assertNotIn('id="suiteBaselineBtn"', index_html)

        # 2. Analyze button text in index.html
        self.assertIn("Analyse Conversation", index_html)

        # 3. Automatic routing present in app.js
        self.assertIn("ROUTE 1: Transcript Only", app_js)
        self.assertIn("ROUTE 2 & 3: Audio Provided", app_js)
        self.assertIn("strategy_c", app_js)

        # 4. Technical Details accordion configured in results.js
        self.assertIn("techDetailsAccordionBtn", results_js)
        self.assertIn("techDetailsAccordionContent", results_js)
        self.assertIn("Audio contribution:", results_js)
        self.assertIn("Transcript contribution:", results_js)

    # -------------------------------------------------------------------------
    # 9. Model Checkpoint Immutability (20/20 Checkpoints Bit-Identical)
    # -------------------------------------------------------------------------
    def test_09_all_checkpoints_immutable(self):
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

