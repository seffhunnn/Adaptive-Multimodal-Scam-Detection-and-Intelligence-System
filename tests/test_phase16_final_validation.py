"""
Phase 16 Final System Validation, Dataset Organization & Freeze Test Suite.

Comprehensive validation covering:
  1. CyberSorceress manual testing dataset structure and partitions.
  2. Audio-transcript pairing and bit-identical hash matching.
  3. Atomic group isolation (zero partition leakage).
  4. Mode A (Audio Only) inference on manual testing dataset.
  5. Mode B (Transcript Only) inference on manual testing dataset.
  6. Mode C (Adaptive Multimodal Fusion) inference on manual testing dataset.
  7. Mode C single-modality fallback verification and provenance telemetry.
  8. Privacy lifecycle: ephemeral temporary workspace cleanup.
  9. Security & validation: corrupted audio and empty transcript rejection.
  10. Production checkpoint bit-identical integrity audit.
  11. FastAPI API routes integration (/api/health, /api/models/status, /api/analyze).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import unittest
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from backend.config import PROJECT_ROOT, DEVICE
from backend.main import app
from backend.services.model_loader import get_model_container
from backend.services.inference_service import get_inference_service
from backend.utils.cleanup import create_temp_workspace, cleanup_temp_workspace

logger = logging.getLogger("test_phase16_final_validation")


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


class TestPhase16FinalValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = get_model_container()
        cls.container.switch_suite("strategy_c")
        cls.container.load_all_models()
        cls.inference_svc = get_inference_service()
        cls.client = TestClient(app)
        cls.cs_manual_dir = PROJECT_ROOT / "data" / "manual_testing" / "cybersorceress"

    @classmethod
    def tearDownClass(cls):
        cls.container = get_model_container()
        cls.container.switch_suite("tf_arf")

    # =========================================================================
    # PART 1: CyberSorceress Dataset Organization & Partitioning Verification
    # =========================================================================

    def test_01_cybersorceress_directory_structure_exists(self):
        """Verify all target partitions and sub-folders exist."""
        self.assertTrue(self.cs_manual_dir.exists())
        for part in ("train", "validation", "test"):
            for lbl in ("legitimate", "scam"):
                a_dir = self.cs_manual_dir / part / lbl / "audio"
                t_dir = self.cs_manual_dir / part / lbl / "transcripts"
                self.assertTrue(a_dir.exists(), f"Audio dir missing: {a_dir}")
                self.assertTrue(t_dir.exists(), f"Transcripts dir missing: {t_dir}")

    def test_02_cybersorceress_file_counts_and_distribution(self):
        """Verify exactly 48 audio files and 48 transcripts with ~70/15/15 distribution."""
        manifest_csv = self.cs_manual_dir / "dataset_manifest.csv"
        self.assertTrue(manifest_csv.exists())
        df = pd.read_csv(manifest_csv)

        self.assertEqual(len(df), 48)
        self.assertEqual((df["label"] == "legitimate").sum(), 24)
        self.assertEqual((df["label"] == "scam").sum(), 24)

        train_df = df[df["assigned_partition"] == "train"]
        val_df = df[df["assigned_partition"] == "validation"]
        test_df = df[df["assigned_partition"] == "test"]

        # Exact expected group-aware counts
        self.assertEqual(len(train_df), 34)  # 15 legit, 19 scam
        self.assertEqual((train_df["label"] == "legitimate").sum(), 15)
        self.assertEqual((train_df["label"] == "scam").sum(), 19)

        self.assertEqual(len(val_df), 7)     # 4 legit, 3 scam
        self.assertEqual((val_df["label"] == "legitimate").sum(), 4)
        self.assertEqual((val_df["label"] == "scam").sum(), 3)

        self.assertEqual(len(test_df), 7)    # 5 legit, 2 scam
        self.assertEqual((test_df["label"] == "legitimate").sum(), 5)
        self.assertEqual((test_df["label"] == "scam").sum(), 2)

    def test_03_cybersorceress_audio_transcript_pairing(self):
        """Verify that every audio file has a strictly matching transcript file."""
        manifest_csv = self.cs_manual_dir / "dataset_manifest.csv"
        df = pd.read_csv(manifest_csv)

        for _, row in df.iterrows():
            a_path = PROJECT_ROOT / row["copied_audio_path"]
            t_path = PROJECT_ROOT / row["transcript_path"]

            self.assertTrue(a_path.exists(), f"Audio file not found: {a_path}")
            self.assertTrue(t_path.exists(), f"Transcript file not found: {t_path}")
            self.assertEqual(a_path.stem, t_path.stem)
            self.assertGreater(a_path.stat().st_size, 0)
            self.assertGreater(t_path.stat().st_size, 0)

    def test_04_cybersorceress_atomic_group_isolation(self):
        """Verify ZERO atomic group leakage across train, val, and test partitions."""
        manifest_csv = self.cs_manual_dir / "dataset_manifest.csv"
        df = pd.read_csv(manifest_csv)

        train_groups = set(df[df["assigned_partition"] == "train"]["atomic_group_id"].unique())
        val_groups = set(df[df["assigned_partition"] == "validation"]["atomic_group_id"].unique())
        test_groups = set(df[df["assigned_partition"] == "test"]["atomic_group_id"].unique())

        self.assertEqual(len(train_groups.intersection(val_groups)), 0, "Leakage between train and val")
        self.assertEqual(len(train_groups.intersection(test_groups)), 0, "Leakage between train and test")
        self.assertEqual(len(val_groups.intersection(test_groups)), 0, "Leakage between val and test")
        self.assertEqual(len(train_groups) + len(val_groups) + len(test_groups), 15)

    def test_05_cybersorceress_source_to_copy_hash_matching(self):
        """Verify copied files are 100% bit-identical to source files."""
        manifest_csv = self.cs_manual_dir / "dataset_manifest.csv"
        df = pd.read_csv(manifest_csv)

        for _, row in df.iterrows():
            copied_audio = PROJECT_ROOT / row["copied_audio_path"]
            copied_trans = PROJECT_ROOT / row["transcript_path"]

            self.assertEqual(compute_sha256(copied_audio), row["audio_sha256"])
            self.assertEqual(compute_sha256(copied_trans), row["transcript_sha256"])

    # =========================================================================
    # PART 2: Functional Inference on Organized Dataset (Modes A, B, C)
    # =========================================================================

    def test_06_mode_a_audio_only_on_cybersorceress(self):
        """Test Mode A (Audio Only) on sample test files from organized directory."""
        # 1. Legitimate sample
        legit_wav = self.cs_manual_dir / "test" / "legitimate" / "audio" / "normal_17.wav"
        self.assertTrue(legit_wav.exists())
        res_legit = self.inference_svc.analyze_call(
            audio_bytes=legit_wav.read_bytes(),
            file_extension=".wav",
            mode="audio_only",
        )
        self.assertEqual(res_legit.inference_mode, "audio_only")
        self.assertTrue(res_legit.audio_cnn.available)
        self.assertFalse(res_legit.distilbert_text.available)
        self.assertEqual(res_legit.adaptive_weight_audio, 1.0)
        self.assertEqual(res_legit.adaptive_weight_text, 0.0)

        # 2. Scam sample
        scam_aac = self.cs_manual_dir / "test" / "scam" / "audio" / "scam_1.aac"
        self.assertTrue(scam_aac.exists())
        res_scam = self.inference_svc.analyze_call(
            audio_bytes=scam_aac.read_bytes(),
            file_extension=".aac",
            mode="audio_only",
        )
        self.assertEqual(res_scam.inference_mode, "audio_only")
        self.assertTrue(res_scam.audio_cnn.available)

    def test_07_mode_b_transcript_only_on_cybersorceress(self):
        """Test Mode B (Transcript Only) on sample test files from organized directory."""
        # 1. Legitimate transcript
        legit_txt = self.cs_manual_dir / "test" / "legitimate" / "transcripts" / "normal_17.txt"
        res_legit = self.inference_svc.analyze_call(
            transcript_text=legit_txt.read_text(encoding="utf-8"),
            mode="transcript_only",
        )
        self.assertEqual(res_legit.inference_mode, "transcript_only")
        self.assertFalse(res_legit.audio_cnn.available)
        self.assertTrue(res_legit.distilbert_text.available)
        self.assertEqual(res_legit.adaptive_weight_audio, 0.0)
        self.assertEqual(res_legit.adaptive_weight_text, 1.0)

        # 2. Scam transcript
        scam_txt = self.cs_manual_dir / "test" / "scam" / "transcripts" / "scam_1.txt"
        res_scam = self.inference_svc.analyze_call(
            transcript_text=scam_txt.read_text(encoding="utf-8"),
            mode="transcript_only",
        )
        self.assertEqual(res_scam.inference_mode, "transcript_only")
        self.assertTrue(res_scam.distilbert_text.available)

    def test_08_mode_c_multimodal_on_cybersorceress(self):
        """Test Mode C (Adaptive Multimodal) with paired audio and transcript."""
        scam_audio = self.cs_manual_dir / "test" / "scam" / "audio" / "scam_1.aac"
        scam_trans = self.cs_manual_dir / "test" / "scam" / "transcripts" / "scam_1.txt"

        res = self.inference_svc.analyze_call(
            audio_bytes=scam_audio.read_bytes(),
            file_extension=".aac",
            transcript_text=scam_trans.read_text(encoding="utf-8"),
            mode="multimodal",
        )
        self.assertEqual(res.inference_mode, "multimodal")
        self.assertTrue(res.audio_cnn.available)
        self.assertTrue(res.distilbert_text.available)
        self.assertTrue(res.adaptive_fusion.available)
        self.assertFalse(res.fallback_occurred)
        self.assertIsNotNone(res.ensemble_details)

    def test_09_mode_c_fallback_telemetry(self):
        """Verify fallback handling when audio or transcript is missing in Mode C."""
        # A. Missing transcript fallback -> Audio CNN
        wav_path = self.cs_manual_dir / "test" / "legitimate" / "audio" / "normal_17.wav"
        res_a = self.inference_svc.analyze_call(
            audio_bytes=wav_path.read_bytes(),
            file_extension=".wav",
            transcript_text="",
            use_asr=False,
            mode="multimodal",
        )
        self.assertTrue(res_a.fallback_occurred)
        self.assertIn("fallback", res_a.fallback_reason.lower())
        self.assertTrue(res_a.audio_cnn.available)
        self.assertFalse(res_a.distilbert_text.available)

        # B. Missing audio fallback -> DistilBERT
        txt_path = self.cs_manual_dir / "test" / "legitimate" / "transcripts" / "normal_17.txt"
        res_b = self.inference_svc.analyze_call(
            audio_bytes=None,
            transcript_text=txt_path.read_text(encoding="utf-8"),
            mode="multimodal",
        )
        self.assertTrue(res_b.fallback_occurred)
        self.assertIn("fallback", res_b.fallback_reason.lower())
        self.assertFalse(res_b.audio_cnn.available)
        self.assertTrue(res_b.distilbert_text.available)

    # =========================================================================
    # PART 3: Privacy, Security & Robustness Audits
    # =========================================================================

    def test_10_privacy_temporary_file_cleanup(self):
        """Verify that temporary workspaces are deleted even if errors occur."""
        temp_dir = create_temp_workspace(prefix="audit_privacy_")
        self.assertTrue(temp_dir.exists())
        dummy_file = temp_dir / "secret_audio.wav"
        dummy_file.write_bytes(b"sensitive_audio_content")
        self.assertTrue(dummy_file.exists())

        cleanup_temp_workspace(temp_dir)
        self.assertFalse(temp_dir.exists())
        self.assertFalse(dummy_file.exists())

    def test_11_invalid_audio_security_rejection(self):
        """Verify corrupted audio inputs are rejected safely without crashing."""
        corrupted = b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00CORRUPT_BYTES"
        with self.assertRaises((ValueError, Exception)):
            self.inference_svc.analyze_call(
                audio_bytes=corrupted,
                file_extension=".wav",
                mode="audio_only",
            )

    def test_12_empty_transcript_handling(self):
        """Verify empty transcripts raise clear validation errors in Mode B."""
        with self.assertRaises(ValueError):
            self.inference_svc.analyze_call(
                transcript_text="   \n\t  ",
                mode="transcript_only",
            )

    # =========================================================================
    # PART 4: Model Checkpoint Integrity Audit
    # =========================================================================

    def test_13_checkpoint_integrity_audit(self):
        """Verify all 20 checkpoints match Phase 15 manifest hashes bit-identically."""
        manifest_path = PROJECT_ROOT / "experiments" / "phase_15" / "phase_15_checkpoint_manifest.json"
        self.assertTrue(manifest_path.exists())
        with open(manifest_path) as f:
            manifest = json.load(f)

        mismatches = []
        for name, meta in manifest["checkpoints"].items():
            p = Path(meta["absolute_path"])
            if not p.exists():
                mismatches.append(f"{name}: MISSING")
                continue
            curr_hash = compute_sha256(p)
            if curr_hash != meta["sha256_hash"]:
                mismatches.append(f"{name}: hash mismatch ({curr_hash} != {meta['sha256_hash']})")

        self.assertEqual(len(mismatches), 0, f"Checkpoint hash integrity failed: {mismatches}")

    # =========================================================================
    # PART 5: FastAPI HTTP API Endpoint Verification
    # =========================================================================

    def test_14_api_health_endpoint(self):
        """Test GET /api/health returns healthy operational status."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["api_status"], "healthy")
        self.assertEqual(data["model_suite"], "strategy_c")
        self.assertTrue(data["models_loaded"])

    def test_15_api_models_status_endpoint(self):
        """Test GET /api/models/status returns readiness for all models."""
        response = self.client.get("/api/models/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["suite"], "strategy_c")
        self.assertTrue(data["all_ready"])
        self.assertGreaterEqual(len(data["models"]), 12)

    def test_16_api_analyze_multimodal_endpoint(self):
        """Test POST /api/analyze with valid audio and transcript."""
        wav_path = self.cs_manual_dir / "test" / "legitimate" / "audio" / "normal_17.wav"
        txt_path = self.cs_manual_dir / "test" / "legitimate" / "transcripts" / "normal_17.txt"

        with open(wav_path, "rb") as a_f:
            response = self.client.post(
                "/api/analyze",
                files={"audio": ("normal_17.wav", a_f, "audio/wav")},
                data={
                    "transcript": txt_path.read_text(encoding="utf-8"),
                    "mode": "multimodal",
                    "use_asr": "false",
                },
            )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["processing_status"], "success")
        self.assertEqual(data["inference_mode"], "multimodal")
        self.assertTrue(data["adaptive_fusion"]["available"])
        self.assertIsNotNone(data["overall_classification"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()

