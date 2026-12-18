"""
VISHGUARD Phase 8 Integration & Parity Test Suite
Validates Phase 7 Adaptive Reliability Fusion integration into FastAPI backend,
model loader, fusion service, API schemas, and parity against Phase 7 evaluations.
"""

import io
import json
import wave
import struct
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.model_loader import get_model_container
from backend.services.fusion_service import get_fusion_service


@pytest.fixture(scope="module")
def client():
    """Create a test client with application lifespan management."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def dummy_wav_bytes():
    """Generate in-memory 20-second 16kHz mono 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    sample_rate = 16000
    num_samples = sample_rate * 20
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        data = struct.pack(f"<{num_samples}h", *[int(500 * (i % 40)) for i in range(num_samples)])
        wf.writeframes(data)
    buf.seek(0)
    return buf.read()


def test_phase8_models_status_all_five(client):
    """Verify /api/models/status lists all 5 models as loaded and ready."""
    res = client.get("/api/models/status")
    assert res.status_code == 200
    data = res.json()
    assert data["all_ready"] is True
    assert data["total_models"] in (5, 7)

    model_names = [m["name"] for m in data["models"]]
    assert any("Audio 2D CNN" in n for n in model_names)
    assert any("DistilBERT" in n for n in model_names)
    assert any("Embedding Fusion" in n for n in model_names)
    assert any("Late Fusion" in n for n in model_names)
    assert any("Adaptive Reliability Fusion" in n for n in model_names)

    # Verify Adaptive model specifically
    adaptive_meta = next(m for m in data["models"] if "Adaptive" in m["name"])
    assert adaptive_meta["loaded"] is True
    assert "[batch, 12]" in adaptive_meta["input_dimension"]


def test_phase8_audio_only_fallback_inference(client, dummy_wav_bytes):
    """Verify audio-only inference activates Phase 7 learned fallback routing."""
    files = {"audio": ("test_call.wav", dummy_wav_bytes, "audio/wav")}
    data_form = {"use_asr": "false"}

    res = client.post("/api/analyze", files=files, data=data_form)
    assert res.status_code == 200
    payload = res.json()

    assert payload["processing_status"] == "success"
    assert payload["audio_cnn"]["available"] is True
    assert payload["distilbert_text"]["available"] is False
    assert payload["embedding_fusion"]["available"] is False
    assert payload["late_fusion"]["available"] is False

    # Adaptive fusion MUST be available via learned fallback
    assert payload["adaptive_fusion"]["available"] is True
    assert payload["adaptive_weight_audio"] is not None
    assert payload["adaptive_weight_text"] is not None

    wa = payload["adaptive_weight_audio"]
    wt = payload["adaptive_weight_text"]
    assert wa > 0.70, f"Expected heavy audio routing on learned fallback, got wa={wa}"
    assert wt < 0.30, f"Expected small text weight on learned fallback, got wt={wt}"
    assert abs(wa + wt - 1.0) < 1e-3, f"Gating weights must sum to 1.0, got {wa + wt}"

    # Verify overall classification aligns with primary model (adaptive fusion or TF-ARF)
    assert payload["overall_classification"] in (
        payload["adaptive_fusion"]["classification"],
        payload.get("tf_arf", {}).get("classification", "")
    )


def test_phase8_multimodal_manual_transcript_inference(client, dummy_wav_bytes):
    """Verify multimodal analysis with manual transcript evaluates all 5 models."""
    files = {"audio": ("test_call.wav", dummy_wav_bytes, "audio/wav")}
    transcript = "This is an urgent call regarding your bank account. Immediate transfer required."
    data_form = {
        "transcript": transcript,
        "use_asr": "false",
        "transcript_source": "user_edited",
    }

    res = client.post("/api/analyze", files=files, data=data_form)
    assert res.status_code == 200
    payload = res.json()

    assert payload["processing_status"] == "success"
    assert payload["transcript_provided"] is True
    assert payload["transcript_source"] == "user_edited"

    # All 5 models must be available
    assert payload["audio_cnn"]["available"] is True
    assert payload["distilbert_text"]["available"] is True
    assert payload["embedding_fusion"]["available"] is True
    assert payload["late_fusion"]["available"] is True
    assert payload["adaptive_fusion"]["available"] is True

    # Check routing weights and disagreement
    wa = payload["adaptive_weight_audio"]
    wt = payload["adaptive_weight_text"]
    assert wa is not None and wt is not None
    assert abs(wa + wt - 1.0) < 1e-3

    expected_disagreement = round(
        abs(payload["audio_cnn"]["scam_probability"] - payload["distilbert_text"]["scam_probability"]), 4
    )
    assert abs(payload["modality_disagreement"] - expected_disagreement) < 1e-4


def test_phase8_dynamic_gating_behavior():
    """Verify AdaptiveReliabilityFusion responds dynamically to modality agreement and disagreement."""
    container = get_model_container()
    container.load_all_models()
    fusion_svc = get_fusion_service()

    # Agreement Case: both indicate scam
    prob_agree, wa_agree, wt_agree = fusion_svc.run_adaptive_fusion(
        audio_mean_prob=0.92,
        text_prob=0.95,
        duration_seconds=25.0,
        word_count=50,
        is_text_valid=True,
        is_audio_valid=True,
    )
    assert prob_agree > 0.90
    assert abs(wa_agree + wt_agree - 1.0) < 1e-3

    # Disagreement Case: Cloaked Scam (Audio high scam, Text benign)
    prob_cloak, wa_cloak, wt_cloak = fusion_svc.run_adaptive_fusion(
        audio_mean_prob=0.98,
        text_prob=0.01,
        duration_seconds=28.0,
        word_count=35,
        is_text_valid=True,
        is_audio_valid=True,
    )
    # The adaptive fusion network allocates non-zero routing to audio
    assert wa_cloak > 0.15, f"Expected non-zero audio weight for cloaked scam, got {wa_cloak}"
    assert abs(wa_cloak + wt_cloak - 1.0) < 1e-3


def test_phase8_parity_verification_results():
    """Verify that the parity summary generated across 1,615 samples passed strict bounds."""
    summary_path = Path("experiments/phase_8/application_integration/model_parity_summary.json")
    assert summary_path.exists(), "Parity summary file does not exist. Run verify_parity.py first."

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["parity_assert_passed"] is True
    assert summary["overall_total_samples"] == 1615
    assert summary["overall_max_prob_diff"] < 1e-4
    assert summary["overall_mean_prob_diff"] < 1e-5
    assert summary["overall_max_weight_diff"] < 1e-3
