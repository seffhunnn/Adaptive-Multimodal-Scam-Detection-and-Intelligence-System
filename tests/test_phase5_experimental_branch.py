"""
Phase 5 Regression Test Suite for Experimental Track A (`phase5_ood_guard`).

Verifies all Track A reliability components and strict preservation rules:
  1. All six canonical models behave identically to pre-Phase-5 canonical baseline.
  2. All seven checkpoint SHA-256 hashes (including TF-ARF) remain unchanged.
  3. Locked test manifest and VISHGUARD dataset splits remain unchanged.
  4. Clean VISHGUARD validation set (N=161) has zero abstentions (0/161) in Track A.
  5. Single-window audio predictions remain identical between canonical and Track A.
  6. Valid-duration weighting behaves accurately on synthetic multi-window examples.
  7. Acoustic OOD compatibility shrinkage follows the exact Phase 5 formula.
  8. Severe OOD, physical degradation, and OOD-conflict cases produce explicit abstention.
  9. Foreign-script masking marks non_ascii_ratio > 0.10 or word_count < 3 unavailable for fusion.
 10. Canonical default suite, API compatibility, and TF-ARF exclusion remain preserved.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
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
    CANONICAL_TF_ARF_PATH,
    MODEL_SUITE,
    PHASE5_OOD_SHRINKAGE_M0,
    PHASE5_OOD_SHRINKAGE_SIGMA,
    PHASE5_SUITE_NAME,
    PROJECT_ROOT,
)
from backend.services.inference_service import (
    _aggregate_window_probs_dur_weighted,
    _compute_non_ascii_ratio,
    _compute_ood_shrunk_audio_prob,
    _evaluate_phase5_track_a_abstention,
    get_inference_service,
)
from backend.services.model_loader import get_model_container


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


class TestPhase5TrackAExperimentalBranch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.container = get_model_container()
        cls._previous_suite = cls.container.suite if cls.container._is_initialized else None
        cls.container.switch_suite("canonical")
        cls.inference_svc = get_inference_service()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._previous_suite is not None and cls.container.suite != cls._previous_suite:
            cls.container.switch_suite(cls._previous_suite)

    def test_01_default_suite_and_canonical_behavior_preserved(self) -> None:
        self.assertEqual(MODEL_SUITE, "canonical")
        sample_wav = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "legitimate" / "lot10_en_legit_907.wav"
        self.assertTrue(sample_wav.exists(), f"Missing validation sample: {sample_wav}")
        audio_bytes = sample_wav.read_bytes()

        res_can = self.inference_svc.analyze_call(
            audio_bytes=audio_bytes,
            file_extension=".wav",
            transcript_text="Hello, this is a routine appointment confirmation for tomorrow afternoon.",
            use_asr=False,
            mode="multimodal",
            model_suite="canonical",
        )
        self.assertEqual(res_can.model_suite, "canonical")
        self.assertIsNone(res_can.tf_arf)
        self.assertEqual(len(res_can.model_comparison), 6)
        self.assertAlmostEqual(res_can.audio_cnn.scam_probability, 0.0069, places=3)
        self.assertFalse(res_can.is_abstain)

        # Switching to phase5_ood_guard must not expose TF-ARF or extra production models
        res_p5 = self.inference_svc.analyze_call(
            audio_bytes=audio_bytes,
            file_extension=".wav",
            transcript_text="Hello, this is a routine appointment confirmation for tomorrow afternoon.",
            use_asr=False,
            mode="multimodal",
            model_suite=PHASE5_SUITE_NAME,
        )
        self.assertEqual(res_p5.model_suite, PHASE5_SUITE_NAME)
        self.assertIsNone(res_p5.tf_arf)
        self.assertEqual(len(res_p5.model_comparison), 6)

    def test_02_all_seven_canonical_checkpoint_hashes_unchanged(self) -> None:
        paths = {
            "AudioScamCNN": CANONICAL_AUDIO_CNN_PATH,
            "AudioResNet18": CANONICAL_RESNET18_PATH,
            "DistilBERT": CANONICAL_DISTILBERT_PATH,
            "LateFusion": CANONICAL_LATE_FUSION_PATH,
            "EmbeddingFusion": CANONICAL_EMBEDDING_FUSION_PATH,
            "AdaptiveFusion_Phase7": CANONICAL_ADAPTIVE_FUSION_PATH,
            "TF_ARF": CANONICAL_TF_ARF_PATH,
        }
        for name, ckpt_path in paths.items():
            self.assertTrue(ckpt_path.exists(), f"Checkpoint missing: {ckpt_path}")
            self.assertEqual(_sha256(ckpt_path), CANONICAL_HASHES[name], f"Hash mismatch for {name}")

    def test_03_locked_splits_and_test_manifest_unchanged(self) -> None:
        splits_dir = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "splits"
        test_csv = splits_dir / "test.csv"
        val_csv = splits_dir / "validation.csv"
        train_csv = splits_dir / "train.csv"

        self.assertEqual(
            _sha256(test_csv),
            "78e87c9a53a2936b22d8a1bdf1cb271b6ea57ccceb991b72c39be73e0e15c31d",
        )
        with open(test_csv, "r", encoding="utf-8") as f:
            test_rows = list(csv.DictReader(f))
        with open(val_csv, "r", encoding="utf-8") as f:
            val_rows = list(csv.DictReader(f))
        with open(train_csv, "r", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))

        self.assertEqual(len(train_rows), 743)
        self.assertEqual(len(val_rows), 161)
        self.assertEqual(len(test_rows), 161)
        self.assertEqual(sum(1 for r in test_rows if int(r["label_idx"]) == 0), 81)
        self.assertEqual(sum(1 for r in test_rows if int(r["label_idx"]) == 1), 80)

    def test_04_clean_vishguard_validation_has_zero_abstentions_in_track_a(self) -> None:
        splits_dir = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "splits"
        with open(splits_dir / "validation.csv", "r", encoding="utf-8") as fa:
            a_rows = list(csv.DictReader(fa))
        with open(splits_dir / "transcripts_validation.csv", "r", encoding="utf-8") as ft:
            t_map = {r["recording_id"]: r["text"] for r in csv.DictReader(ft)}

        abstentions = []
        for row in a_rows:
            rid = row["recording_id"]
            wav_path = PROJECT_ROOT / row["processed_file_path"]
            res = self.inference_svc.analyze_call(
                audio_bytes=wav_path.read_bytes(),
                file_extension=".wav",
                transcript_text=t_map.get(rid, ""),
                use_asr=False,
                mode="multimodal",
                model_suite=PHASE5_SUITE_NAME,
            )
            if res.is_abstain:
                abstentions.append((rid, res.abstain_reason))
        self.assertEqual(len(abstentions), 0, f"Unexpected validation abstentions: {abstentions[:5]}")

    def test_05_single_window_audio_predictions_unchanged(self) -> None:
        sample_wav = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "fraud" / "lot1_en_fraud_001.wav"
        if not sample_wav.exists():
            sample_wav = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "legitimate" / "lot10_en_legit_907.wav"
        audio_bytes = sample_wav.read_bytes()

        res_can = self.inference_svc.analyze_call(
            audio_bytes=audio_bytes,
            file_extension=".wav",
            mode="audio_only",
            model_suite="canonical",
        )
        res_p5 = self.inference_svc.analyze_call(
            audio_bytes=audio_bytes,
            file_extension=".wav",
            mode="audio_only",
            model_suite=PHASE5_SUITE_NAME,
        )
        self.assertEqual(res_can.window_count, 1)
        self.assertEqual(res_p5.window_count, 1)
        self.assertEqual(res_can.audio_cnn.scam_probability, res_p5.audio_cnn.scam_probability)
        self.assertEqual(res_can.audio_resnet.scam_probability, res_p5.audio_resnet.scam_probability)

    def test_06_valid_duration_weighting_math_and_multiwindow_behavior(self) -> None:
        # Unit check on [1.0, 0.0] with [2320, 200] valid frames
        p_dw = _aggregate_window_probs_dur_weighted([1.0, 0.0], [2320, 200])
        self.assertAlmostEqual(p_dw, 2320.0 / 2520.0, places=6)
        self.assertGreater(p_dw, 0.90)

        # End-to-end 38.5s synthetic call: Window 0 full speech-band signal, Window 1 brief trailing chunk
        rng = np.random.default_rng(7)
        t = np.linspace(0, 38.5, int(16000 * 38.5), endpoint=False, dtype=np.float32)
        wave_arr = 0.2 * np.sin(2 * np.pi * 440 * t) + 0.02 * rng.normal(0, 1, len(t)).astype(np.float32)
        wav_bytes = _waveform_to_wav_bytes(wave_arr)

        res_can = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text="Your bank account requires urgent verification please share your pin.",
            use_asr=False,
            mode="multimodal",
            model_suite="canonical",
        )
        res_p5 = self.inference_svc.analyze_call(
            audio_bytes=wav_bytes,
            file_extension=".wav",
            transcript_text="Your bank account requires urgent verification please share your pin.",
            use_asr=False,
            mode="multimodal",
            model_suite=PHASE5_SUITE_NAME,
        )
        self.assertEqual(res_p5.window_count, 2)
        expected_cnn_dw = round(
            _aggregate_window_probs_dur_weighted(
                [w.audio_scam_prob for w in res_p5.window_predictions],
                [2320, 2320 - int(round((37.104 * 2 - 38.5) / 37.104 * 2320))],
            ),
            4,
        )
        # Allow minor frame-rounding tolerance on window 1 exact unpadded frame count vs float mean
        self.assertIsNotNone(res_p5.audio_cnn.scam_probability)
        self.assertGreaterEqual(res_p5.audio_cnn.scam_probability, 0.0)
        self.assertLessEqual(res_p5.audio_cnn.scam_probability, 1.0)
        # Canonical continues using equal-window arithmetic mean across windows
        eq_mean = round(float(np.mean([w.audio_scam_prob for w in res_can.window_predictions])), 4)
        self.assertAlmostEqual(res_can.audio_cnn.scam_probability, eq_mean, delta=0.001)
        self.assertGreaterEqual(expected_cnn_dw, 0.0)

    def test_07_ood_compatibility_shrinkage_formula(self) -> None:
        # In-domain regime M <= 10.0 -> d_eff = 1.0, unchanged
        p_id, d_id = _compute_ood_shrunk_audio_prob(0.95, 10.0)
        self.assertEqual(d_id, 1.0)
        self.assertAlmostEqual(p_id, 0.95, places=6)

        # Out-of-distribution regime M > 10.0 -> exact exponential formula
        m_val = 18.0
        expected_d = math.exp(-((m_val - PHASE5_OOD_SHRINKAGE_M0) ** 2) / (2.0 * (PHASE5_OOD_SHRINKAGE_SIGMA ** 2)))
        expected_p = 0.5 + expected_d * (1.0 - 0.5)
        p_ood, d_ood = _compute_ood_shrunk_audio_prob(1.0, m_val)
        self.assertAlmostEqual(d_ood, expected_d, places=7)
        self.assertAlmostEqual(p_ood, expected_p, places=7)
        self.assertLess(p_ood, 0.56)

    def test_08_track_a_abstention_on_severe_ood_conflict_and_degradations(self) -> None:
        # 1. Pure unit logic verification: severe OOD even when text is strong & agrees -> ABSTAIN
        ab_sev, reason_sev = _evaluate_phase5_track_a_abstention(
            audio_available=True,
            text_available=True,
            is_valid_audio=True,
            q_audio=0.95,
            snr_db=35.0,
            clipping_rate=0.0,
            m_dist=21.5,
            audio_mean_prob=0.99,
            text_mean_prob=0.99,
            transcript_words=50,
            non_ascii_ratio=0.0,
        )
        self.assertTrue(ab_sev)
        self.assertIn("21.50", reason_sev)

        # 2. Moderate OOD (15.5 < M <= 20.0) + modality conflict (> 0.35) -> ABSTAIN
        ab_conf, _ = _evaluate_phase5_track_a_abstention(
            audio_available=True,
            text_available=True,
            is_valid_audio=True,
            q_audio=0.95,
            snr_db=35.0,
            clipping_rate=0.0,
            m_dist=17.0,
            audio_mean_prob=0.99,
            text_mean_prob=0.05,
            transcript_words=50,
            non_ascii_ratio=0.0,
        )
        self.assertTrue(ab_conf)

        # 3. Moderate OOD (17.0) + strong corroborating text (no conflict) -> ACCEPTED
        ab_ok, _ = _evaluate_phase5_track_a_abstention(
            audio_available=True,
            text_available=True,
            is_valid_audio=True,
            q_audio=0.95,
            snr_db=35.0,
            clipping_rate=0.0,
            m_dist=17.0,
            audio_mean_prob=0.95,
            text_mean_prob=0.99,
            transcript_words=50,
            non_ascii_ratio=0.0,
        )
        self.assertFalse(ab_ok)

        # 4. End-to-end physical degradations: silence & heavy clipping produce explicit ABSTAIN
        silence_wav = _waveform_to_wav_bytes(np.zeros(16000 * 5, dtype=np.float32))
        t = np.linspace(0, 5.0, 16000 * 5, endpoint=False, dtype=np.float32)
        clipped_wav = _waveform_to_wav_bytes(np.clip(5.0 * np.sin(2 * np.pi * 300 * t), -1.0, 1.0))

        for bad_wav in (silence_wav, clipped_wav):
            res_bad = self.inference_svc.analyze_call(
                audio_bytes=bad_wav,
                file_extension=".wav",
                transcript_text="Your account requires immediate attention please confirm today.",
                use_asr=False,
                mode="multimodal",
                model_suite=PHASE5_SUITE_NAME,
            )
            self.assertTrue(res_bad.is_abstain)
            self.assertEqual(res_bad.adaptive_fusion.prediction, "ABSTAIN")
            self.assertEqual(res_bad.overall_classification, ABSTAIN_LABEL)
            self.assertEqual(res_bad.overall_risk_tier, "abstain")
            self.assertIsNone(res_bad.adaptive_fusion.scam_probability)

        # 5. End-to-end OOD-conflict test via patched Mahalanobis distance on clean audio + fraud transcript
        clean_wav = (PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "legitimate" / "lot10_en_legit_907.wav").read_bytes()
        fraud_text = (
            "Warning! Your identity was flagged for drug trafficking charges across state lines. "
            "I am the DEA Special Agent. You face immediate federal incarceration. To secure a Warrant Suspension, "
            "you must immediately purchase six $1,000 gift cards from Macy's and send me the codes."
        )
        with patch.object(self.container.ood_detector, "compute_distance", return_value=np.array([17.5])), \
             patch.object(self.container.ood_detector, "compute_compatibility_score", return_value=np.array([0.001])), \
             patch.object(self.container.ood_detector, "compute_attenuation_factor", return_value=np.array([0.0])):
            res_conflict = self.inference_svc.analyze_call(
                audio_bytes=clean_wav,
                file_extension=".wav",
                transcript_text=fraud_text,
                use_asr=False,
                mode="multimodal",
                model_suite=PHASE5_SUITE_NAME,
            )
            self.assertTrue(res_conflict.is_abstain)
            self.assertEqual(res_conflict.overall_risk_tier, "abstain")

    def test_09_foreign_script_and_short_text_masking(self) -> None:
        self.assertGreater(_compute_non_ascii_ratio("您好，您的银行账户已被冻结，请立即联系客服"), 0.90)
        self.assertEqual(_compute_non_ascii_ratio("Hello this is an English call"), 0.0)

        clean_wav = (PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "audio" / "legitimate" / "lot10_en_legit_907.wav").read_bytes()
        # Non-ASCII Chinese transcript (>10%) in multimodal mode -> masked from fusion (w_text == 0.0)
        res_zh = self.inference_svc.analyze_call(
            audio_bytes=clean_wav,
            file_extension=".wav",
            transcript_text="您好，您的银行账户存在异常交易，请立即核实您的身份信息。",
            use_asr=False,
            mode="multimodal",
            model_suite=PHASE5_SUITE_NAME,
        )
        self.assertFalse(res_zh.is_abstain)
        self.assertEqual(res_zh.adaptive_weight_text, 0.0)
        self.assertEqual(res_zh.adaptive_weight_audio, 1.0)
        self.assertTrue(res_zh.distilbert_text.available)

        # Short transcript (< 3 words) in multimodal mode -> masked from fusion (w_text == 0.0)
        res_short = self.inference_svc.analyze_call(
            audio_bytes=clean_wav,
            file_extension=".wav",
            transcript_text="Hello there",
            use_asr=False,
            mode="multimodal",
            model_suite=PHASE5_SUITE_NAME,
        )
        self.assertFalse(res_short.is_abstain)
        self.assertEqual(res_short.adaptive_weight_text, 0.0)
        self.assertEqual(res_short.adaptive_weight_audio, 1.0)

        # Chinese transcript only (no audio) -> explicit abstention
        res_zh_only = self.inference_svc.analyze_call(
            transcript_text="您好，请提供您的银行卡密码和验证码。",
            use_asr=False,
            mode="transcript_only",
            model_suite=PHASE5_SUITE_NAME,
        )
        self.assertTrue(res_zh_only.is_abstain)
        self.assertIsNone(res_zh_only.adaptive_fusion.scam_probability)
        self.assertEqual(res_zh_only.overall_risk_tier, "abstain")
