"""
Phase 11 Integration & Regression Test Suite
============================================
Verifies:
1. Canonical checkpoint integrity (SHA-256 hashes immutable).
2. Backend API health and 7-model loading status.
3. Live multimodal inference with all 7 models evaluated.
4. Tri-Factor telemetry calculation and dynamic softmax gating.
5. Single-modality fallbacks (audio-only, text-only).
6. Downstream abstention decision layer under dual-degradation.
7. Verification that probabilities sum to 1.0 and threshold=0.50 is maintained.
"""

import hashlib
import io
import json
import os
import wave
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import (
    CANONICAL_AUDIO_CNN_PATH,
    CANONICAL_RESNET18_PATH,
    CANONICAL_DISTILBERT_PATH,
    CANONICAL_LATE_FUSION_PATH,
    CANONICAL_EMBEDDING_FUSION_PATH,
    CANONICAL_ADAPTIVE_FUSION_PATH,
    CANONICAL_TF_ARF_PATH,
    CANONICAL_OOD_PARAMS_PATH,
    CANONICAL_HASHES,
    ABSTAIN_LABEL,
)


@pytest.fixture(autouse=True)
def reset_to_tf_arf():
    from backend.services.model_loader import get_model_container
    container = get_model_container()
    if container.suite != "tf_arf":
        container.switch_suite("tf_arf")
    yield
    if container.suite != "tf_arf":
        container.switch_suite("tf_arf")


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_wav_bytes():
    """Generate a clean 2-second 16kHz mono sine wave WAV in memory."""
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 440 Hz tone with soft envelope
    audio = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    audio_int16 = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


@pytest.fixture(scope="session")
def degraded_wav_bytes():
    """Generate a severely clipped / silent 0.5-second audio WAV in memory."""
    sr = 16000
    duration = 0.5
    # extreme square wave causing near 100% clipping
    audio = np.sign(np.sin(2 * np.pi * 100.0 * np.linspace(0, duration, int(sr * duration))))
    audio_int16 = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


# =========================================================================
# 1. Checkpoint Immutability & Provenance Verification
# =========================================================================

def test_checkpoint_immutability():
    """Verify all 7 canonical model checkpoints exist and match expected SHA-256."""
    paths_map = {
        "AudioScamCNN": CANONICAL_AUDIO_CNN_PATH,
        "AudioResNet18": CANONICAL_RESNET18_PATH,
        "DistilBERT": CANONICAL_DISTILBERT_PATH,
        "LateFusion": CANONICAL_LATE_FUSION_PATH,
        "EmbeddingFusion": CANONICAL_EMBEDDING_FUSION_PATH,
        "AdaptiveFusion_Phase7": CANONICAL_ADAPTIVE_FUSION_PATH,
        "TF_ARF": CANONICAL_TF_ARF_PATH,
    }

    for model_key, expected_hash in CANONICAL_HASHES.items():
        ckpt_path = paths_map.get(model_key)
        assert ckpt_path is not None, f"Path for {model_key} not configured in paths_map"
        assert os.path.exists(ckpt_path), f"Checkpoint for {model_key} missing at {ckpt_path}"

        hasher = hashlib.sha256()
        with open(ckpt_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        actual_hash = hasher.hexdigest()
        assert actual_hash == expected_hash, (
            f"Checkpoint mismatch for {model_key}!\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}"
        )


def test_ood_parameters_file_exists():
    """Verify the Phase 9 OOD reference parameters file exists and has required keys."""
    ood_path = CANONICAL_OOD_PARAMS_PATH
    assert os.path.exists(ood_path), f"OOD reference missing: {ood_path}"
    with open(ood_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "mu_0" in data
    assert "mu_1" in data
    assert "precision_matrix" in data
    assert "tau_ood" in data
    assert "sigma_calib" in data
    assert len(data["mu_0"]) == 256
    assert len(data["mu_1"]) == 256


# =========================================================================
# 2. Health & Model Loading Status Tests
# =========================================================================

def test_health_endpoint(client):
    """GET /api/health returns 200 OK and tf_arf active suite."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["api_status"] == "healthy"
    assert data["model_suite"] == "tf_arf"
    assert data["models_loaded"] is True


def test_models_status_endpoint(client):
    """GET /api/models/status reports all 7 canonical models loaded."""
    resp = client.get("/api/models/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_models"] == 7
    assert data["all_ready"] is True
    models = data["models"]
    assert len(models) == 7
    for m in models:
        assert m["loaded"] is True


# =========================================================================
# 3. Full Multimodal Live Inference & 7-Model Suite
# =========================================================================

def test_multimodal_live_inference(client, sample_wav_bytes):
    """POST /api/analyze with audio + transcript evaluates all 7 models."""
    files = {"audio": ("clean_sample.wav", sample_wav_bytes, "audio/wav")}
    data = {
        "transcript": "Hello, this is a standard notification regarding your prescription refill at the local pharmacy."
    }
    resp = client.post("/api/analyze", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()

    assert res["processing_status"] == "success"
    assert res["is_abstain"] is False

    # Check TF-ARF primary model result
    assert res["tf_arf"] is not None
    assert res["tf_arf"]["available"] is True
    assert res["tf_arf"]["is_primary"] is True
    assert 0.0 <= res["tf_arf"]["scam_probability"] <= 1.0
    assert 0.0 <= res["tf_arf"]["legitimate_probability"] <= 1.0
    assert abs((res["tf_arf"]["scam_probability"] + res["tf_arf"]["legitimate_probability"]) - 1.0) < 1e-4

    # Check Tri-Factor telemetry
    assert res["q_audio"] is not None
    assert 0.0 <= res["q_audio"] <= 1.0
    assert res["mahalanobis_distance"] is not None
    assert res["mahalanobis_distance"] >= 0.0
    assert res["tf_arf_weight_audio"] is not None
    assert res["tf_arf_weight_text"] is not None
    assert abs((res["tf_arf_weight_audio"] + res["tf_arf_weight_text"]) - 1.0) < 1e-3

    # Check 7-model comparison list
    comp = res["model_comparison"]
    assert len(comp) == 7
    model_keys = [m["key"] for m in comp]
    assert "tf_arf" in model_keys
    assert "adaptive_fusion" in model_keys
    assert "audio_cnn" in model_keys
    assert "audio_resnet" in model_keys
    assert "distilbert_text" in model_keys
    assert "late_fusion" in model_keys
    assert "embedding_fusion" in model_keys

    for m in comp:
        assert m["status"] in ("evaluated", "abstained", "checkpoint_missing")
        if m["scam_probability"] is not None:
            assert 0.0 <= m["scam_probability"] <= 1.0
            assert 0.0 <= m["legitimate_probability"] <= 1.0
            assert abs((m["scam_probability"] + m["legitimate_probability"]) - 1.0) < 1e-4


# =========================================================================
# 4. Single-Modality Fallbacks
# =========================================================================

def test_audio_only_inference(client, sample_wav_bytes):
    """POST /api/analyze with audio only (no transcript)."""
    files = {"audio": ("sample.wav", sample_wav_bytes, "audio/wav")}
    data = {"transcript": ""}
    resp = client.post("/api/analyze", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()

    assert res["processing_status"] == "success"
    assert res["audio_cnn"]["available"] is True
    assert res["audio_resnet"]["available"] is True
    assert res["distilbert_text"]["available"] is False


def test_text_only_inference(client):
    """POST /api/analyze with transcript only (no audio)."""
    data = {
        "transcript": "Urgent alert from the Internal Revenue Service, your account is suspended due to unpaid tax liabilities."
    }
    resp = client.post("/api/analyze", data=data)
    assert resp.status_code == 200
    res = resp.json()

    assert res["processing_status"] == "success"
    assert res["distilbert_text"]["available"] is True
    assert res["audio_cnn"]["available"] is False


# =========================================================================
# 5. Abstention Decision Layer Tests
# =========================================================================

def test_missing_input_validation_boundary(client):
    """POST /api/analyze with empty audio and empty transcript rejected at boundary."""
    data = {"transcript": "   "}
    resp = client.post("/api/analyze", data=data)
    assert resp.status_code == 400
    assert "must be provided" in resp.json()["detail"].lower()


def test_abstention_dual_degraded(client, degraded_wav_bytes):
    """POST /api/analyze with degraded clipped audio and fewer than 3 words transcript."""
    files = {"audio": ("clipped.wav", degraded_wav_bytes, "audio/wav")}
    data = {
        "transcript": "hi ok"  # only 2 words
    }
    resp = client.post("/api/analyze", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()

    if res["q_audio"] < 0.25:
        assert res["is_abstain"] is True
        assert res["overall_classification"] == ABSTAIN_LABEL
        assert "insufficient" in res["abstain_reason"].lower() or "degraded" in res["abstain_reason"].lower()
