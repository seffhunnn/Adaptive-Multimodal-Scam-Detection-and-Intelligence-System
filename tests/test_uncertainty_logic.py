"""
VISHGUARD Phase 9.2 Regression Tests
Uncertainty-Aware Decision Bands and Confidence-Aware Consensus Logic.
"""

import io
import wave
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import (
    UNCERTAINTY_LOW_THRESHOLD,
    UNCERTAINTY_HIGH_THRESHOLD,
    classify_scam_probability,
)
from backend.services.inference_service import evaluate_modality_consensus


@pytest.fixture(scope="module")
def client():
    """Shared FastAPI TestClient instance."""
    with TestClient(app) as c:
        yield c


def _generate_synthetic_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Create a minimal 16-bit PCM mono WAV file in memory."""
    num_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_samples)
    return buf.getvalue()


# =========================================================================
# Unit Tests: Decision Bands and Boundary Values
# =========================================================================

def test_decision_bands_boundary_values():
    """Verify calibrated decision bands and boundary thresholds."""
    # Under low threshold (< 0.35) -> Likely Legitimate
    lbl, tier = classify_scam_probability(0.0)
    assert lbl == "Likely Legitimate"
    assert tier == "low_risk"

    lbl, tier = classify_scam_probability(0.3499)
    assert lbl == "Likely Legitimate"
    assert tier == "low_risk"

    # Exactly low threshold (0.35) -> Indeterminate
    lbl, tier = classify_scam_probability(0.35)
    assert lbl == "Indeterminate"
    assert tier == "indeterminate"

    # Midpoint (0.50) -> Indeterminate
    lbl, tier = classify_scam_probability(0.50)
    assert lbl == "Indeterminate"
    assert tier == "indeterminate"

    # Exactly high threshold (0.65) -> Indeterminate
    lbl, tier = classify_scam_probability(0.65)
    assert lbl == "Indeterminate"
    assert tier == "indeterminate"

    # Above high threshold (> 0.65) -> Elevated Scam Risk
    lbl, tier = classify_scam_probability(0.6501)
    assert lbl == "Elevated Scam Risk"
    assert tier == "elevated_risk"

    lbl, tier = classify_scam_probability(0.99)
    assert lbl == "Elevated Scam Risk"
    assert tier == "elevated_risk"


# =========================================================================
# Unit Tests: 7 Consensus & Uncertainty Test Cases
# =========================================================================

def test_case_1_strong_agreement_scam():
    """Case 1: Audio 90%, Text 88% -> Strong Agreement on Elevated Scam Risk."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.90,
        text_prob=0.88,
        audio_available=True,
        text_available=True,
    )
    assert status == "agreement"
    assert "Model Consensus" in msg
    assert "Elevated Scam Risk" in msg
    assert "90.0%" in msg
    assert "88.0%" in msg


def test_case_2_audio_indeterminate_text_scam():
    """Case 2: Audio 50%, Text 88% -> Audio Indeterminate; No Consensus."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.50,
        text_prob=0.88,
        audio_available=True,
        text_available=True,
    )
    assert status == "uncertainty"
    assert "No Model Consensus" in msg
    assert "Acoustic Indeterminate" in msg
    assert "indeterminate (50.0%)" in msg
    assert "transcript markers (88.0%)" in msg
    # Must NOT claim agreement or consensus
    assert "Both" not in msg or "agree" not in msg


def test_case_3_modality_contradiction():
    """Case 3: Audio 15%, Text 88% -> Modality Contradiction."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.15,
        text_prob=0.88,
        audio_available=True,
        text_available=True,
    )
    assert status == "disagreement"
    assert "Modality Contradiction" in msg
    assert "15.0%" in msg
    assert "88.0%" in msg

    # Inverse contradiction: Audio 88%, Text 15%
    status2, msg2 = evaluate_modality_consensus(
        audio_prob=0.88,
        text_prob=0.15,
        audio_available=True,
        text_available=True,
    )
    assert status2 == "disagreement"
    assert "Modality Contradiction" in msg2


def test_case_4_strong_agreement_legitimate():
    """Case 4: Audio 12%, Text 18% -> Strong Agreement on Likely Legitimate."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.12,
        text_prob=0.18,
        audio_available=True,
        text_available=True,
    )
    assert status == "agreement"
    assert "Model Consensus" in msg
    assert "Likely Legitimate" in msg
    assert "12.0%" in msg
    assert "18.0%" in msg


def test_case_5_single_modality_audio_only():
    """Case 5: Audio 80%, Missing text -> Single-Modality Acoustic Assessment."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.80,
        text_prob=None,
        audio_available=True,
        text_available=False,
    )
    assert status == "single_modality"
    assert "Acoustic-Only Mode" in msg


def test_case_6_single_modality_text_only():
    """Case 6: Missing audio, Text 90% -> Single-Modality Text Assessment."""
    status, msg = evaluate_modality_consensus(
        audio_prob=None,
        text_prob=0.90,
        audio_available=False,
        text_available=True,
    )
    assert status == "single_modality"
    assert "Transcript-Only Mode" in msg


def test_case_7_both_modalities_indeterminate():
    """Case 7: Both audio and text in [0.35, 0.65] -> High Modality Uncertainty."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.48,
        text_prob=0.52,
        audio_available=True,
        text_available=True,
    )
    assert status == "uncertainty"
    assert "High Modality Uncertainty" in msg
    assert "35%–65%" in msg


def test_case_text_indeterminate_audio_elevated():
    """Transcript indeterminate (45%), Audio elevated (85%)."""
    status, msg = evaluate_modality_consensus(
        audio_prob=0.85,
        text_prob=0.45,
        audio_available=True,
        text_available=True,
    )
    assert status == "uncertainty"
    assert "Transcript Indeterminate" in msg
    assert "driven primarily by acoustic frequency features" in msg


# =========================================================================
# Case normal_5.3gp: Diagnostic Reproduction Test
# =========================================================================

def test_normal_5_false_positive_reproduction():
    """
    Simulate exact model scores observed in Phase 9.1 investigation of normal_5.3gp:
    - Audio CNN scam probability: 0.5002 (Indeterminate, silence-padded)
    - DistilBERT scam probability: 0.8824 (Elevated Scam Risk)
    - Late Fusion scam probability: 0.9831 (Elevated Scam Risk)

    Verify that:
    1. Audio is classified as 'Indeterminate' (NOT 'Scam' consensus).
    2. Modality consensus status is 'uncertainty' (NOT 'agreement').
    3. The message clearly informs the operator that text drives the elevated risk
       without acoustic corroboration.
    """
    audio_prob = 0.5002
    text_prob = 0.8824

    a_label, a_tier = classify_scam_probability(audio_prob)
    assert a_label == "Indeterminate"
    assert a_tier == "indeterminate"

    t_label, t_tier = classify_scam_probability(text_prob)
    assert t_label == "Elevated Scam Risk"
    assert t_tier == "elevated_risk"

    status, msg = evaluate_modality_consensus(
        audio_prob=audio_prob,
        text_prob=text_prob,
        audio_available=True,
        text_available=True,
    )

    # Consensus must NOT be reported as agreement
    assert status == "uncertainty"
    assert status != "agreement"
    assert "No Model Consensus (Acoustic Indeterminate)" in msg
    assert "Acoustic features are indeterminate (50.0%)" in msg
    assert "conversational transcript markers (88.2%)" in msg


# =========================================================================
# Integration Test: Live API Response Structure
# =========================================================================

def test_api_uncertainty_fields_in_response(client):
    """
    Verify /api/analyze returns calibrated decision band fields:
    - overall_classification
    - overall_risk_tier
    - consensus_status
    - consensus_message
    - classification & risk_tier on all modality results
    - audio_classification & risk_tier on all window items
    """
    wav_bytes = _generate_synthetic_wav_bytes(duration_sec=2.0)
    files = {"audio": ("test_calibrated.wav", wav_bytes, "audio/wav")}
    data = {
        "transcript": "Hello, this is a routine legitimate customer verification call.",
        "use_asr": "false",
    }

    resp = client.post("/api/analyze", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()

    assert res["processing_status"] == "success"
    assert res["overall_classification"] in ["Likely Legitimate", "Indeterminate", "Elevated Scam Risk"]
    assert res["overall_risk_tier"] in ["low_risk", "indeterminate", "elevated_risk"]
    assert res["consensus_status"] in ["agreement", "uncertainty", "disagreement", "single_modality"]
    assert isinstance(res["consensus_message"], str) and len(res["consensus_message"]) > 0

    # Check individual modalities
    for mod_key in ["audio_cnn", "distilbert_text", "embedding_fusion", "late_fusion"]:
        mod = res[mod_key]
        if mod["available"]:
            assert mod["classification"] in ["Likely Legitimate", "Indeterminate", "Elevated Scam Risk"]
            assert mod["risk_tier"] in ["low_risk", "indeterminate", "elevated_risk"]
            # Backward compatibility check
            assert mod["prediction"] in ["Scam", "Legitimate"]

    # Check window predictions
    assert len(res["window_predictions"]) > 0
    for w in res["window_predictions"]:
        assert w["audio_classification"] in ["Likely Legitimate", "Indeterminate", "Elevated Scam Risk"]
        assert w["risk_tier"] in ["low_risk", "indeterminate", "elevated_risk"]
        assert w["audio_prediction"] in ["Scam", "Legitimate"]

