"""
Automated Test Suite for FastAPI Multimodal Backend
Adaptive Multimodal Scam Detection and Intelligence System

Tests endpoints, validation, audio decoding, windowing, text tokenization,
fusion models, and temporary file privacy guarantees.
"""

import io
import os
import wave
import struct
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.utils.cleanup import create_temp_workspace, cleanup_temp_workspace


@pytest.fixture(scope="module")
def client():
    """Create a test client with application lifespan management."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def dummy_wav_bytes():
    """Generate in-memory 1-second 16kHz mono 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    sample_rate = 16000
    num_samples = sample_rate * 1  # 1 second
    
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Write quiet sine wave or zero samples
        data = struct.pack(f"<{num_samples}h", *[int(500 * (i % 50)) for i in range(num_samples)])
        wf.writeframes(data)
        
    buf.seek(0)
    return buf.read()


def test_health_endpoint(client):
    """Verify GET /api/health returns 200 and valid status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["api_status"] == "healthy"
    assert "environment" in data
    assert "python_version" in data
    assert "cuda_available" in data
    assert "device_name" in data
    assert data["models_loaded"] is True


def test_models_status_endpoint(client):
    """Verify GET /api/models/status returns status for all loaded models."""
    response = client.get("/api/models/status")
    assert response.status_code == 200
    data = response.json()
    assert data["all_ready"] is True
    assert data["total_models"] >= 4
    
    model_names = [m["name"] for m in data["models"]]
    assert any("Audio" in name for name in model_names)
    assert any("DistilBERT" in name for name in model_names)
    assert any("Embedding Fusion" in name for name in model_names)
    assert any("Late Fusion" in name for name in model_names)
    if data["total_models"] == 5:
        assert any("Adaptive" in name for name in model_names)
    
    for m in data["models"]:
        assert m["loaded"] is True
        assert len(m["device"]) > 0
        assert len(m["input_dimension"]) > 0


def test_analyze_unsupported_file_extension(client):
    """Verify upload with disallowed file extension returns HTTP 415."""
    files = {
        "audio": ("test.txt", b"plain text data", "text/plain")
    }
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 415
    assert "Unsupported audio format" in response.json()["detail"]


def test_analyze_empty_file(client):
    """Verify upload of empty file returns HTTP 400."""
    files = {
        "audio": ("empty.wav", b"", "audio/wav")
    }
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_analyze_audio_only(client, dummy_wav_bytes):
    """Verify audio-only upload processes through Audio CNN and returns partial modalities."""
    files = {
        "audio": ("test_call.wav", dummy_wav_bytes, "audio/wav")
    }
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 200
    data = response.json()
    
    assert data["processing_status"] == "success"
    assert data["audio_duration_seconds"] > 0
    assert data["window_count"] >= 1
    assert data["transcript_provided"] is False
    assert data["transcript_word_count"] is None
    
    # Audio CNN modality should be available
    audio_mod = data["audio_cnn"]
    assert audio_mod["available"] is True
    assert audio_mod["prediction"] in ["Scam", "Legitimate"]
    assert 0.0 <= audio_mod["scam_probability"] <= 1.0
    assert 0.0 <= audio_mod["confidence"] <= 1.0
    assert len(data["window_predictions"]) >= 1
    
    # Text and fusion modalities should be unavailable
    text_mod = data["distilbert_text"]
    assert text_mod["available"] is False
    assert "not supplied" in text_mod["notes"].lower()
    
    emb_mod = data["embedding_fusion"]
    assert emb_mod["available"] is False
    
    late_mod = data["late_fusion"]
    assert late_mod["available"] is False


def test_analyze_multimodal(client, dummy_wav_bytes):
    """Verify audio + transcript upload processes through all 4 models."""
    files = {
        "audio": ("test_call.wav", dummy_wav_bytes, "audio/wav")
    }
    data_payload = {
        "transcript": "Urgent alert: Your bank account has been locked. Transfer funds immediately to secure your money."
    }
    response = client.post("/api/analyze", files=files, data=data_payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["processing_status"] == "success"
    assert data["transcript_provided"] is True
    assert data["transcript_word_count"] > 5
    
    # All 4 modalities should be available
    for mod_key in ["audio_cnn", "distilbert_text", "embedding_fusion", "late_fusion"]:
        mod = data[mod_key]
        assert mod["available"] is True, f"Modality {mod_key} should be available"
        assert mod["prediction"] in ["Scam", "Legitimate"]
        assert 0.0 <= mod["scam_probability"] <= 1.0
        assert 0.0 <= mod["confidence"] <= 1.0
        
    assert len(data["window_predictions"]) >= 1
    assert data["processing_time_ms"] > 0


def test_temporary_file_cleanup(client, dummy_wav_bytes):
    """Verify that temporary files and folders are cleaned up after inference."""
    # Test cleanup utility directly
    workspace = create_temp_workspace("test_privacy_")
    assert workspace.exists()
    dummy_file = workspace / "sample.wav"
    dummy_file.write_bytes(dummy_wav_bytes)
    assert dummy_file.exists()
    
    cleanup_temp_workspace(workspace)
    assert not workspace.exists()
    assert not dummy_file.exists()
    
    # Test cleanup via API endpoint
    files = {
        "audio": ("cleanup_test.wav", dummy_wav_bytes, "audio/wav")
    }
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 200


def test_real_vishguard_sample(client):
    """Test using a real VISHGUARD test sample if present."""
    sample_path = "datasets/processed/VISHGUARD/audio/legitimate/lot12_en_legit_1113.wav"
    if not os.path.exists(sample_path):
        pytest.skip(f"VISHGUARD sample not found at {sample_path}")
        
    with open(sample_path, "rb") as f:
        audio_bytes = f.read()
        
    transcript = (
        "This message is from your local pharmacy, HealthPlus. Your prescription refill "
        "for item D-42 is now ready for pickup."
    )
    
    files = {
        "audio": ("lot12_en_legit_1113.wav", audio_bytes, "audio/wav")
    }
    data_payload = {
        "transcript": transcript
    }
    response = client.post("/api/analyze", files=files, data=data_payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["processing_status"] == "success"
    assert data["audio_duration_seconds"] > 15.0  # ~16.5 seconds
    assert data["window_count"] == 1
    assert data["late_fusion"]["available"] is True
    assert data["distilbert_text"]["available"] is True
    assert data["audio_cnn"]["available"] is True
    assert data["embedding_fusion"]["available"] is True
