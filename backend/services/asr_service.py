"""
Local Automatic Speech Recognition (ASR) Service using faster-whisper.
Adaptive Multimodal Scam Detection and Intelligence System.

Converts speech to text locally on device without external cloud APIs.
Supports English and Hindi language detection and transcription.
"""

from __future__ import annotations

import os
import sys
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List
import numpy as np

# Ensure PyTorch CUDA DLLs are discoverable on Windows for CTranslate2
if sys.platform == "win32":
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.exists():
        try:
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

from faster_whisper import WhisperModel
from backend.config import (
    WHISPER_MODEL_SIZE,
    WHISPER_DEVICE,
    WHISPER_COMPUTE_TYPE,
    SUPPORTED_ASR_LANGUAGES,
)
from backend.services.audio_service import get_audio_service

logger = logging.getLogger("backend_asr_service")


@dataclass
class ASRTranscriptionResult:
    """Structured transcription output from local ASR model."""
    transcript: str
    detected_language: Optional[str]
    language_probability: Optional[float]
    duration_seconds: float
    processing_time_ms: float
    is_empty: bool
    warning: Optional[str] = None


class ASRService:
    """Encapsulates local faster-whisper ASR inference."""

    def __init__(self) -> None:
        self.model_size = WHISPER_MODEL_SIZE
        self.device = WHISPER_DEVICE
        self.compute_type = WHISPER_COMPUTE_TYPE
        self._model: Optional[WhisperModel] = None
        self._is_loaded = False

    def load_model(self) -> None:
        """Initialize Whisper model on the target compute device."""
        if self._is_loaded and self._model is not None:
            return

        logger.info(
            f"Loading faster-whisper '{self.model_size}' model on {self.device} "
            f"({self.compute_type})..."
        )
        t0 = time.perf_counter()
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._is_loaded = True
            t_load = (time.perf_counter() - t0) * 1000
            logger.info(f"Whisper ASR successfully loaded in {t_load:.1f} ms.")
        except Exception as e:
            logger.error(f"Failed to load Whisper ASR model: {e}", exc_info=True)
            # Graceful CPU fallback if CUDA fails
            if self.device == "cuda":
                logger.warning("Attempting Whisper CPU fallback...")
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                    )
                    self._is_loaded = True
                    self.device = "cpu"
                    logger.info("Whisper ASR loaded successfully on CPU fallback.")
                except Exception as e_cpu:
                    logger.error(f"Whisper CPU fallback also failed: {e_cpu}")
                    raise e_cpu
            else:
                raise e

    def is_available(self) -> bool:
        """Check if ASR model is loaded and ready for transcription."""
        return self._is_loaded and self._model is not None

    def transcribe(
        self,
        audio_input: np.ndarray | bytes,
        file_extension: str = ".wav",
        language: Optional[str] = None,
    ) -> ASRTranscriptionResult:
        """
        Transcribe audio input to text using local Whisper ASR.
        
        Args:
            audio_input: 1D float32 numpy array or raw audio file bytes.
            file_extension: Format extension if passing bytes (e.g. '.wav', '.mp3').
            language: Explicit ISO language code ('en', 'hi') or None for auto-detection.

        Returns:
            ASRTranscriptionResult with transcript text and language telemetry.
        """
        if not self.is_available():
            self.load_model()

        assert self._model is not None

        # 1. Prepare 1D float32 mono 16 kHz numpy waveform
        if isinstance(audio_input, bytes):
            audio_svc = get_audio_service()
            audio_np, duration_sec = audio_svc.decode_and_resample(audio_input, file_extension)
        elif isinstance(audio_input, np.ndarray):
            audio_np = audio_input
            duration_sec = float(len(audio_np) / 16000.0)
        else:
            raise ValueError(f"Unsupported audio_input type: {type(audio_input)}")

        if len(audio_np) == 0:
            return ASRTranscriptionResult(
                transcript="",
                detected_language=None,
                language_probability=None,
                duration_seconds=0.0,
                processing_time_ms=0.0,
                is_empty=True,
                warning="Audio waveform contains zero samples.",
            )

        # Normalize explicit language filter if provided (None triggers Whisper auto-detection)
        target_lang = None
        if language and language.strip():
            lang_code = language.strip().lower()
            if lang_code in ("auto", "none", ""):
                target_lang = None
            elif lang_code in SUPPORTED_ASR_LANGUAGES:
                target_lang = lang_code
            else:
                target_lang = lang_code  # Allow whisper's full ISO list

        t0 = time.perf_counter()
        warning_msg: Optional[str] = None

        try:
            segments, info = self._model.transcribe(
                audio_np,
                language=target_lang,
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=True,  # Filter out extended non-speech silence
            )

            # Assemble segments text
            transcript_parts: List[str] = []
            for segment in segments:
                text_clean = segment.text.strip()
                if text_clean:
                    transcript_parts.append(text_clean)

            final_transcript = " ".join(transcript_parts).strip()
            t_inf_ms = (time.perf_counter() - t0) * 1000

            is_empty = len(final_transcript) == 0
            if is_empty:
                warning_msg = "No intelligible speech detected in audio recording."

            return ASRTranscriptionResult(
                transcript=final_transcript,
                detected_language=info.language if info else target_lang,
                language_probability=round(float(info.language_probability), 4) if info else None,
                duration_seconds=round(duration_sec, 2),
                processing_time_ms=round(t_inf_ms, 2),
                is_empty=is_empty,
                warning=warning_msg,
            )

        except Exception as e:
            t_inf_ms = (time.perf_counter() - t0) * 1000
            logger.error(f"ASR transcription error: {e}", exc_info=True)
            return ASRTranscriptionResult(
                transcript="",
                detected_language=None,
                language_probability=None,
                duration_seconds=round(duration_sec, 2),
                processing_time_ms=round(t_inf_ms, 2),
                is_empty=True,
                warning=f"Transcription failed: {str(e)}",
            )


# Global singleton instance
_asr_service = ASRService()


def get_asr_service() -> ASRService:
    """Dependency provider returning initialized ASRService instance."""
    return _asr_service
