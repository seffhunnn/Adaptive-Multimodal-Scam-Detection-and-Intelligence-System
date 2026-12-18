"""
Phase 8C: Comprehensive End-to-End Integration Test Suite
Adaptive Multimodal Scam Detection and Intelligence System

Exercises the complete workflow:
Client/Frontend -> FastAPI Routes -> Services -> Preprocessing/Windowing ->
Models (Audio CNN, DistilBERT, Embedding MLP, Late Fusion) -> Aggregation ->
Structured Response -> Ephemeral Privacy Cleanup.
"""

import io
import os
import wave
import struct
import tempfile
import pytest
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.model_loader import get_model_container
from backend.utils.cleanup import create_temp_workspace, cleanup_temp_workspace


@pytest.fixture(scope="module")
def client():
    """Create test client with FastAPI application lifespan (models preloaded)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def make_wav_bytes():
    """Helper factory generating valid 16kHz mono PCM WAV bytes of custom duration."""
    def _generator(duration_sec: float = 2.0, freq: float = 440.0) -> bytes:
        sample_rate = 16000
        num_samples = int(sample_rate * duration_sec)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            t = np.linspace(0, duration_sec, num_samples, endpoint=False)
            sine = (np.sin(2 * np.pi * freq * t) * 10000).astype(np.int16)
            wf.writeframes(sine.tobytes())
        buf.seek(0)
        return buf.read()
    return _generator


# ==============================================================================
# 1. Startup & Application Route Tests
# ==============================================================================

def test_startup_health_route(client):
    """Verify GET /api/health returns HTTP 200 with all models initialized."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["api_status"] == "healthy"
    assert data["models_loaded"] is True
    assert data["cuda_available"] in [True, False]
    assert len(data["device_name"]) > 0


def test_startup_models_status_route(client):
    """Verify GET /api/models/status lists all models as ready."""
    res = client.get("/api/models/status")
    assert res.status_code == 200
    data = res.json()
    assert data["all_ready"] is True
    assert data["total_models"] >= 4
    names = [m["name"] for m in data["models"]]
    assert any("Audio" in n for n in names)
    assert any("DistilBERT" in n for n in names)
    assert any("Embedding Fusion" in n for n in names)
    assert any("Late Fusion" in n for n in names)
    if data["total_models"] == 5:
        assert any("Adaptive" in n for n in names)


def test_startup_frontend_app_route(client):
    """Verify GET /app serves the frontend HTML5 Single Page Application."""
    res = client.get("/app")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert "Adaptive Multimodal Scam Detection &amp; Intelligence" in res.text
    assert "Analyse Call for Scam Risk" in res.text


def test_startup_static_assets_serving(client):
    """Verify static CSS and JS modules are served with valid headers."""
    css_res = client.get("/static/css/base.css")
    assert css_res.status_code == 200
    assert len(css_res.text) > 500

    js_res = client.get("/static/js/app.js")
    assert js_res.status_code == 200
    assert len(js_res.text) > 500


# ==============================================================================
# 2. Supported Audio Format Decoding Tests
# ==============================================================================

def test_format_wav_decoding(client, make_wav_bytes):
    """Verify WAV format decoding and inference."""
    wav_bytes = make_wav_bytes(duration_sec=3.0)
    files = {"audio": ("sample.wav", wav_bytes, "audio/wav")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 200
    data = res.json()
    assert data["processing_status"] == "success"
    assert abs(data["audio_duration_seconds"] - 3.0) < 0.2


def test_format_flac_decoding(client):
    """Verify FLAC format decoding via SoundFile."""
    sr = 16000
    samples = (np.sin(2 * np.pi * 440 * np.linspace(0, 2, sr * 2)) * 0.5).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="FLAC")
    flac_bytes = buf.getvalue()

    files = {"audio": ("sample.flac", flac_bytes, "audio/flac")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 200
    assert res.json()["processing_status"] == "success"


def test_format_ogg_decoding(client):
    """Verify OGG Vorbis format decoding via SoundFile."""
    sr = 16000
    samples = (np.sin(2 * np.pi * 330 * np.linspace(0, 2, sr * 2)) * 0.5).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="OGG")
    ogg_bytes = buf.getvalue()

    files = {"audio": ("sample.ogg", ogg_bytes, "audio/ogg")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 200
    assert res.json()["processing_status"] == "success"


def test_format_real_cybersorceress_3gp_aac(client):
    """Verify real AAC/3GP mobile call recordings from CyberSorceress dataset if present."""
    raw_dir = "datasets/raw/CyberSorceress"
    if not os.path.exists(raw_dir):
        pytest.skip("CyberSorceress raw dataset not present")

    # Find a .3gp or .aac file
    sample_path = None
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if f.lower().endswith((".3gp", ".aac", ".mp3", ".wav")):
                sample_path = os.path.join(root, f)
                break
        if sample_path:
            break

    if sample_path:
        with open(sample_path, "rb") as f:
            raw_bytes = f.read()
        filename = os.path.basename(sample_path)
        files = {"audio": (filename, raw_bytes, "application/octet-stream")}
        res = client.post("/api/analyze", files=files)
        assert res.status_code == 200
        assert res.json()["processing_status"] == "success"


# ==============================================================================
# 3. Audio-Only Analysis Workflow Tests
# ==============================================================================

def test_audio_only_workflow(client, make_wav_bytes):
    """Verify audio-only input returns Audio CNN and marks text/fusion unavailable."""
    wav_bytes = make_wav_bytes(duration_sec=10.0)
    files = {"audio": ("audio_only.wav", wav_bytes, "audio/wav")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 200
    data = res.json()

    assert data["transcript_provided"] is False
    assert data["transcript_word_count"] is None

    # Audio CNN must be available
    assert data["audio_cnn"]["available"] is True
    assert data["audio_cnn"]["prediction"] in ["Scam", "Legitimate"]
    assert 0.0 <= data["audio_cnn"]["scam_probability"] <= 1.0

    # Text and fusion must be unavailable
    assert data["distilbert_text"]["available"] is False
    assert data["distilbert_text"]["prediction"] is None
    assert data["embedding_fusion"]["available"] is False
    assert data["late_fusion"]["available"] is False

    # Window count and predictions
    assert data["window_count"] == 1
    assert len(data["window_predictions"]) == 1
    assert data["window_predictions"][0]["is_padded"] is True


# ==============================================================================
# 4. Multimodal Analysis Workflow Tests
# ==============================================================================

def test_multimodal_workflow(client, make_wav_bytes):
    """Verify multimodal input executes all 4 models and returns full telemetry."""
    wav_bytes = make_wav_bytes(duration_sec=12.0)
    transcript = (
        "Hello, this is IRS special agent Michael Davis. You have unpaid back taxes "
        "of 4,500 dollars. A warrant has been issued. Pay immediately with gift cards to avoid arrest."
    )
    files = {"audio": ("irs_call.wav", wav_bytes, "audio/wav")}
    data_payload = {"transcript": transcript}

    res = client.post("/api/analyze", files=files, data=data_payload)
    assert res.status_code == 200
    data = res.json()

    assert data["transcript_provided"] is True
    assert data["transcript_word_count"] > 10

    # All 4 models must be available
    for mod_key in ["audio_cnn", "distilbert_text", "embedding_fusion", "late_fusion"]:
        mod = data[mod_key]
        assert mod["available"] is True, f"{mod_key} must be available"
        assert mod["prediction"] in ["Scam", "Legitimate"]
        assert 0.0 <= mod["scam_probability"] <= 1.0
        assert 0.0 <= mod["confidence"] <= 1.0

    assert data["processing_time_ms"] > 0
    assert len(data["window_predictions"]) == 1


# ==============================================================================
# 5. Long Audio & Multi-Window Aggregation Tests
# ==============================================================================

def test_long_audio_multi_window_slicing(client, make_wav_bytes):
    """
    Verify audio longer than 37.1s is sliced into multiple contiguous windows
    and aggregated via arithmetic mean.
    Duration: 75 seconds -> 2 full 37.1s windows + 1 partial padded window (total 3 windows).
    """
    wav_bytes = make_wav_bytes(duration_sec=75.0)
    files = {"audio": ("long_call_75s.wav", wav_bytes, "audio/wav")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 200
    data = res.json()

    assert data["audio_duration_seconds"] >= 74.9
    assert data["window_count"] == 3
    assert len(data["window_predictions"]) == 3

    # Windows 0 and 1 should not be padded; Window 2 should be padded
    assert data["window_predictions"][0]["is_padded"] is False
    assert data["window_predictions"][1]["is_padded"] is False
    assert data["window_predictions"][2]["is_padded"] is True

    # Check arithmetic mean aggregation
    window_probs = [w["audio_scam_prob"] for w in data["window_predictions"]]
    expected_mean = round(float(np.mean(window_probs)), 4)
    assert abs(data["audio_cnn"]["scam_probability"] - expected_mean) <= 0.001


# ==============================================================================
# 6. Edge Cases & Error Handling Tests
# ==============================================================================

def test_edge_case_empty_transcript(client, make_wav_bytes):
    """Verify empty/whitespace transcript gracefully falls back to audio-only."""
    wav_bytes = make_wav_bytes(duration_sec=2.0)
    files = {"audio": ("call.wav", wav_bytes, "audio/wav")}
    data_payload = {"transcript": "   "}

    res = client.post("/api/analyze", files=files, data=data_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["transcript_provided"] is False
    assert data["audio_cnn"]["available"] is True
    assert data["distilbert_text"]["available"] is False


def test_edge_case_very_long_transcript(client, make_wav_bytes):
    """Verify transcript longer than 512 tokens is truncated safely without crash."""
    wav_bytes = make_wav_bytes(duration_sec=2.0)
    long_transcript = "security alert transfer money now " * 200  # 1200 words
    files = {"audio": ("call.wav", wav_bytes, "audio/wav")}
    data_payload = {"transcript": long_transcript}

    res = client.post("/api/analyze", files=files, data=data_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["transcript_provided"] is True
    assert data["distilbert_text"]["available"] is True


def test_edge_case_unsupported_format_rejection(client):
    """Verify disallowed file extension returns HTTP 415."""
    files = {"audio": ("exploit.exe", b"\x4d\x5a\x90\x00", "application/octet-stream")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 415
    assert "Unsupported audio format" in res.json()["detail"]


def test_edge_case_corrupted_audio_file(client):
    """Verify unparseable corrupted audio returns HTTP 422 with clear diagnostic."""
    corrupted_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00corrupted garbage data payload"
    files = {"audio": ("corrupted.wav", corrupted_bytes, "audio/wav")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code in [400, 422]
    assert "detail" in res.json()


# ==============================================================================
# 7. Privacy & Ephemeral Workspace Cleanup Tests
# ==============================================================================

def test_privacy_cleanup_on_success(client, make_wav_bytes):
    """Verify no temporary analysis files linger after successful inference."""
    temp_root = tempfile.gettempdir()
    initial_scam_dirs = [d for d in os.listdir(temp_root) if d.startswith("scam_")]

    wav_bytes = make_wav_bytes(duration_sec=2.0)
    files = {"audio": ("privacy_test.wav", wav_bytes, "audio/wav")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 200

    current_scam_dirs = [d for d in os.listdir(temp_root) if d.startswith("scam_")]
    assert len(current_scam_dirs) <= len(initial_scam_dirs)


def test_privacy_cleanup_on_failure(client):
    """Verify temporary directory is cleaned up even when an upload error occurs."""
    temp_root = tempfile.gettempdir()
    initial_scam_dirs = [d for d in os.listdir(temp_root) if d.startswith("scam_")]

    files = {"audio": ("empty.wav", b"", "audio/wav")}
    res = client.post("/api/analyze", files=files)
    assert res.status_code == 400

    current_scam_dirs = [d for d in os.listdir(temp_root) if d.startswith("scam_")]
    assert len(current_scam_dirs) <= len(initial_scam_dirs)
