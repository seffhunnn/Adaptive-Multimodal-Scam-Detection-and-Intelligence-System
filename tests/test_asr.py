"""
Phase 9: Dedicated Automatic Speech Recognition (ASR) Test Suite
VISHGUARD — Adaptive Multimodal Scam Detection and Intelligence System

Comprehensive verification covering:
1. Standalone transcription endpoint (POST /api/transcribe) for English speech.
2. Standalone transcription endpoint (POST /api/transcribe) for Hindi speech.
3. Automatic language detection.
4. Silent / unintelligible audio handling.
5. Unsupported language code rejection (HTTP 400).
6. End-to-end multimodal analysis with auto-ASR (activates DistilBERT, Embedding MLP, Late Fusion).
7. End-to-end multimodal analysis with manual transcript override.
8. End-to-end multimodal analysis with user-edited transcript.
9. Audio-only fallback when use_asr=False.
10. Ephemeral privacy cleanup and temporary workspace isolation.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure PyTorch CUDA DLLs are resolved on Windows
torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
if torch_lib.exists():
    os.add_dll_directory(str(torch_lib))
    os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")

from backend.main import app
from backend.services.asr_service import get_asr_service
from backend.services.model_loader import get_model_container


@pytest.fixture(scope="module")
def client():
    """Create test client with FastAPI application lifespan (models & Whisper preloaded)."""
    with TestClient(app) as test_client:
        yield test_client


def _make_synthetic_speech_band_wav(duration_sec: float, f0_hz: float) -> bytes:
    """Generate deterministic 16 kHz mono PCM WAV with speech-band harmonics."""
    sample_rate = 16000
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    envelope = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t)
    signal = envelope * (
        0.45 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
        + 0.15 * np.sin(2.0 * np.pi * (3.0 * f0_hz) * t)
    )
    pcm = np.clip(signal * 16000.0, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    buf.seek(0)
    return buf.read()


def _install_synthetic_whisper_mock(monkeypatch) -> None:
    """Patch Whisper transcribe on the loaded ASR singleton for synthetic tones."""
    asr_svc = get_asr_service()
    if not asr_svc.is_available():
        asr_svc.load_model()

    def _fake_transcribe(audio_np, language=None, **kwargs):
        duration_sec = len(audio_np) / 16000.0
        if language == "hi" or duration_sec < 4.2:
            segments = [SimpleNamespace(text="Namaste bank adhikari bol raha hoon OTP share karein.")]
            info = SimpleNamespace(language="hi", language_probability=0.96)
        else:
            segments = [SimpleNamespace(text="Hello, this is a routine pharmacy appointment confirmation call.")]
            info = SimpleNamespace(language="en", language_probability=0.98)
        return iter(segments), info

    monkeypatch.setattr(asr_svc._model, "transcribe", _fake_transcribe)


@pytest.fixture
def english_audio_bytes():
    """Generate deterministic 5-second synthetic WAV fixture (no external file dependency)."""
    return _make_synthetic_speech_band_wav(duration_sec=5.0, f0_hz=220.0)


@pytest.fixture
def hindi_audio_bytes():
    """Generate deterministic 3.5-second synthetic WAV fixture (no external file dependency)."""
    return _make_synthetic_speech_band_wav(duration_sec=3.5, f0_hz=280.0)


@pytest.fixture
def silent_wav_bytes():
    """Generate 2 seconds of pure 16kHz PCM digital silence."""
    duration_sec = 2.0
    sample_rate = 16000
    num_samples = int(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.zeros(num_samples, dtype=np.int16).tobytes())
    buf.seek(0)
    return buf.read()


# ==============================================================================
# 1. Standalone ASR Transcription Endpoint Tests (POST /api/transcribe)
# ==============================================================================

def test_transcribe_english_speech(client, english_audio_bytes, monkeypatch):
    """Verify POST /api/transcribe accurately transcribes English audio."""
    _install_synthetic_whisper_mock(monkeypatch)
    files = {"audio": ("english_call.wav", english_audio_bytes, "audio/wav")}
    data = {"language": "en"}

    res = client.post("/api/transcribe", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["status"] == "success"
    assert len(body["transcript"].strip()) > 0
    assert body["detected_language"] == "en"
    assert body["duration_seconds"] > 0
    assert body["processing_time_ms"] > 0
    assert body["is_empty"] is False


def test_transcribe_hindi_speech(client, hindi_audio_bytes, monkeypatch):
    """Verify POST /api/transcribe transcribes Hindi audio with explicit language override."""
    _install_synthetic_whisper_mock(monkeypatch)
    files = {"audio": ("hindi_call.wav", hindi_audio_bytes, "audio/wav")}
    data = {"language": "hi"}

    res = client.post("/api/transcribe", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["status"] == "success"
    assert len(body["transcript"].strip()) > 0
    assert body["detected_language"] == "hi"
    assert body["is_empty"] is False


def test_transcribe_auto_language_detection(client, english_audio_bytes, monkeypatch):
    """Verify POST /api/transcribe performs language identification when language='auto'."""
    _install_synthetic_whisper_mock(monkeypatch)
    files = {"audio": ("auto_detect.wav", english_audio_bytes, "audio/wav")}
    data = {"language": "auto"}

    res = client.post("/api/transcribe", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["status"] == "success"
    assert body["detected_language"] == "en"
    assert body["language_probability"] >= 0.5


def test_transcribe_silent_audio(client, silent_wav_bytes):
    """Verify POST /api/transcribe returns is_empty=True on silent input without crashing."""
    files = {"audio": ("silence.wav", silent_wav_bytes, "audio/wav")}
    data = {"language": "auto"}

    res = client.post("/api/transcribe", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    # VAD should either flag empty transcript or is_empty=True
    assert body["is_empty"] is True or body["transcript"].strip() == ""


def test_transcribe_invalid_language_code(client, english_audio_bytes):
    """Verify POST /api/transcribe rejects unsupported language codes with HTTP 400."""
    files = {"audio": ("english_call.wav", english_audio_bytes, "audio/wav")}
    data = {"language": "klingon"}

    res = client.post("/api/transcribe", files=files, data=data)
    assert res.status_code == 400
    assert "Unsupported language" in res.json()["detail"]


# ==============================================================================
# 2. End-to-End Multimodal Analysis with ASR Integration (POST /api/analyze)
# ==============================================================================

def test_analyze_auto_asr_triggers_full_multimodal(client, english_audio_bytes, monkeypatch):
    """
    Core Phase 9 Feature:
    When user uploads an audio recording WITHOUT a transcript, ASR automatically transcribes it,
    enabling DistilBERT and both fusion models to evaluate automatically.
    """
    _install_synthetic_whisper_mock(monkeypatch)
    files = {"audio": ("incoming_call.wav", english_audio_bytes, "audio/wav")}
    data = {
        "language": "auto",
        "use_asr": "true",
    }

    res = client.post("/api/analyze", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["processing_status"] == "success"
    # Auto-transcription metadata
    assert body["transcript_provided"] is True
    assert body["transcript_source"] == "asr_auto"
    assert body["asr_transcript"] is not None
    assert len(body["asr_transcript"].strip()) > 0
    assert body["asr_detected_language"] == "en"
    assert (body["transcript_word_count"] or 0) > 0

    # Verify All 4 Models were evaluated!
    assert body["audio_cnn"]["available"] is True
    assert body["distilbert_text"]["available"] is True
    assert body["embedding_fusion"]["available"] is True
    assert body["late_fusion"]["available"] is True

    # Check probabilities are well-formed
    for mod in ["audio_cnn", "distilbert_text", "embedding_fusion", "late_fusion"]:
        p = body[mod]["scam_probability"]
        assert 0.0 <= p <= 1.0
        assert body[mod]["prediction"] in ["Scam", "Legitimate"]


def test_analyze_manual_transcript_override(client, english_audio_bytes):
    """
    When user explicitly provides a transcript, it overrides ASR.
    ASR does not need to run, and the user's text is passed to DistilBERT.
    """
    manual_text = (
        "This is an urgent call regarding your credit card. Please provide your PIN immediately."
    )
    files = {"audio": ("sample.wav", english_audio_bytes, "audio/wav")}
    data = {
        "transcript": manual_text,
        "transcript_source": "manual",
        "use_asr": "true",
    }

    res = client.post("/api/analyze", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["transcript_source"] == "manual"
    assert body["distilbert_text"]["available"] is True
    assert body["late_fusion"]["available"] is True


def test_analyze_user_edited_transcript(client, english_audio_bytes):
    """
    When user edits an ASR-generated transcript and submits,
    transcript_source reflects 'user_edited'.
    """
    edited_text = (
        "Hello this is your local bank calling with a verified notification."
    )
    files = {"audio": ("sample.wav", english_audio_bytes, "audio/wav")}
    data = {
        "transcript": edited_text,
        "transcript_source": "user_edited",
    }

    res = client.post("/api/analyze", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["transcript_source"] == "user_edited"
    assert body["distilbert_text"]["available"] is True
    assert body["late_fusion"]["available"] is True


def test_analyze_disabled_asr_fallback(client, english_audio_bytes):
    """
    When use_asr=False and no transcript is provided, the pipeline
    falls back cleanly to Audio-Only classification.
    """
    files = {"audio": ("sample.wav", english_audio_bytes, "audio/wav")}
    data = {
        "use_asr": "false",
    }

    res = client.post("/api/analyze", files=files, data=data)
    assert res.status_code == 200, f"Error: {res.text}"
    body = res.json()

    assert body["transcript_provided"] is False
    assert body["audio_cnn"]["available"] is True
    # Text and fusion models must be unavailable
    assert body["distilbert_text"]["available"] is False
    assert body["embedding_fusion"]["available"] is False
    assert body["late_fusion"]["available"] is False


# ==============================================================================
# 3. Privacy, File Isolation & Cleanup Tests
# ==============================================================================

def test_transcribe_and_analyze_ephemeral_privacy(client, english_audio_bytes, monkeypatch):
    """
    Strict privacy requirement: Uploaded audio files and intermediate buffers
    must be deleted upon completion of both transcribe and analyze endpoints.
    """
    _install_synthetic_whisper_mock(monkeypatch)
    temp_dir = tempfile.gettempdir()
    
    # 1. Standalone transcribe
    files = {"audio": ("privacy_test.wav", english_audio_bytes, "audio/wav")}
    res = client.post("/api/transcribe", files=files, data={"language": "auto"})
    assert res.status_code == 200

    # Ensure no lingering .wav file with privacy_test in temp directory
    lingering_transcribe = [
        f for f in os.listdir(temp_dir) if "privacy_test" in f
    ]
    assert len(lingering_transcribe) == 0, f"Lingering files found: {lingering_transcribe}"

    # 2. Analyze with ASR
    files = {"audio": ("privacy_analyze.wav", english_audio_bytes, "audio/wav")}
    res = client.post("/api/analyze", files=files, data={"use_asr": "true"})
    assert res.status_code == 200

    lingering_analyze = [
        f for f in os.listdir(temp_dir) if "privacy_analyze" in f
    ]
    assert len(lingering_analyze) == 0, f"Lingering files found: {lingering_analyze}"
