"""
Regression Test Suite: Audio Replacement & Sequential ASR Workflow
Verifies backend handling for:
1. Sequential file analysis without cached transcripts.
2. Auto-transcription for distinct audio files.
3. User-edited transcript override during replacement.
4. Audio-only fallback when ASR is disabled or speech is empty.
"""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure PyTorch CUDA DLLs are resolved on Windows
torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
if torch_lib.exists():
    import os
    os.add_dll_directory(str(torch_lib))
    os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")

from backend.main import app
from backend.services.asr_service import get_asr_service


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _make_synthetic_wav_bytes(duration_sec: float, f0_hz: float) -> bytes:
    """Generate deterministic 16 kHz mono PCM WAV audio for tests."""
    sample_rate = 16000
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = 0.5 * np.sin(2.0 * np.pi * f0_hz * t) + 0.2 * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
    pcm = np.clip(signal * 16000.0, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    buf.seek(0)
    return buf.read()


@pytest.fixture
def english_audio_a():
    """First synthetic audio recording (5.0s)."""
    return _make_synthetic_wav_bytes(duration_sec=5.0, f0_hz=210.0)


@pytest.fixture
def hindi_audio_b():
    """Second synthetic audio recording (3.5s, distinct duration and tone)."""
    return _make_synthetic_wav_bytes(duration_sec=3.5, f0_hz=310.0)


@pytest.fixture
def silent_audio():
    """Silent audio recording."""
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


def test_sequential_audio_analysis_independent_transcription(client, english_audio_a, hindi_audio_b, monkeypatch):
    """
    Verify that analyzing recording A, then replacing it with recording B,
    does NOT retain recording A's transcript on the server.
    """
    asr_svc = get_asr_service()
    if not asr_svc.is_available():
        asr_svc.load_model()

    def _fake_transcribe(audio_np, language=None, **kwargs):
        duration_sec = len(audio_np) / 16000.0
        if language == "hi" or duration_sec < 4.2:
            segments = [SimpleNamespace(text="Namaste kripya apna khata number confirm karein.")]
            info = SimpleNamespace(language="hi", language_probability=0.96)
        else:
            segments = [SimpleNamespace(text="Hello, this is a routine pharmacy appointment confirmation call.")]
            info = SimpleNamespace(language="en", language_probability=0.98)
        return iter(segments), info

    monkeypatch.setattr(asr_svc._model, "transcribe", _fake_transcribe)
    # 1. Analyze recording A without transcript (triggers auto ASR)
    res_a = client.post(
        "/api/analyze",
        files={"audio": ("recording_a.wav", english_audio_a, "audio/wav")},
        data={"use_asr": "true", "language": "auto"}
    )
    assert res_a.status_code == 200
    body_a = res_a.json()
    assert body_a["transcript_provided"] is True
    assert body_a["transcript_source"] == "asr_auto"
    transcript_a = body_a["asr_transcript"]
    assert len(transcript_a) > 0
    assert body_a["asr_detected_language"] == "en"

    # 2. Analyze recording B without transcript (simulates user replacing audio in frontend)
    res_b = client.post(
        "/api/analyze",
        files={"audio": ("recording_b.wav", hindi_audio_b, "audio/wav")},
        data={"use_asr": "true", "language": "hi"}
    )
    assert res_b.status_code == 200
    body_b = res_b.json()
    assert body_b["transcript_provided"] is True
    assert body_b["transcript_source"] == "asr_auto"
    transcript_b = body_b["asr_transcript"]
    assert len(transcript_b) > 0
    assert body_b["asr_detected_language"] == "hi"

    # Transcripts must be completely distinct
    assert transcript_a != transcript_b


def test_audio_replacement_with_user_edited_transcript(client, english_audio_a):
    """
    Verify that when user edits a transcript after replacing audio,
    the edited transcript is respected and marked as user_edited.
    """
    user_edited_text = "Verified pharmacy customer service notice regarding prescription refill."
    res = client.post(
        "/api/analyze",
        files={"audio": ("recording_replaced.wav", english_audio_a, "audio/wav")},
        data={
            "transcript": user_edited_text,
            "transcript_source": "user_edited",
            "use_asr": "true"
        }
    )
    assert res.status_code == 200
    body = res.json()
    assert body["transcript_provided"] is True
    assert body["transcript_source"] == "user_edited"
    assert body["distilbert_text"]["available"] is True


def test_audio_replacement_audio_only_fallback(client, silent_audio):
    """
    Verify clean fallback to audio-only when speech is silent or unintelligible.
    """
    res = client.post(
        "/api/analyze",
        files={"audio": ("silent.wav", silent_audio, "audio/wav")},
        data={"use_asr": "true"}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["audio_cnn"]["available"] is True

