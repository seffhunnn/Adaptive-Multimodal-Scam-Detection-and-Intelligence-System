"""
Multimodal Scam Call Analysis API Endpoints.
"""

from __future__ import annotations

import logging
from typing import Optional
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status

from backend.config import SUPPORTED_ASR_LANGUAGES
from backend.schemas.response import AnalysisResponse, TranscriptionResponse
from backend.services.inference_service import get_inference_service
from backend.services.asr_service import get_asr_service
from backend.utils.file_validation import validate_audio_upload
from backend.utils.cleanup import create_temp_workspace, cleanup_temp_workspace

logger = logging.getLogger("backend_analysis_route")

router = APIRouter(prefix="/api", tags=["Analysis"])


def _validate_language_code(language: Optional[str]) -> Optional[str]:
    """Validate and normalize optional spoken language hint."""
    if not language or not language.strip():
        return None
    cleaned = language.strip().lower()
    if cleaned in ("auto", "none", ""):
        return None
    if cleaned not in SUPPORTED_ASR_LANGUAGES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported language code '{language}'. Supported options: 'auto', {', '.join(sorted(SUPPORTED_ASR_LANGUAGES))}.",
        )
    return cleaned


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Transcribe Audio Recording via Local Whisper ASR",
    description=(
        "Converts uploaded audio recording into text using local faster-whisper ASR. "
        "Supports English and Hindi spoken language detection and transcription."
    ),
)
async def transcribe_audio_call(
    audio: UploadFile = File(..., description="Audio recording (WAV, MP3, AAC, 3GP, FLAC, OGG, M4A)"),
    language: Optional[str] = Form(None, description="Optional spoken language hint ('en', 'hi', or auto)"),
) -> TranscriptionResponse:
    # 1. Validate Audio Upload
    file_extension, audio_bytes = await validate_audio_upload(audio)
    target_lang = _validate_language_code(language)

    # 2. Privacy Lifecycle: Isolated Temp Workspace
    temp_workspace: Optional[Path] = None
    try:
        temp_workspace = create_temp_workspace(prefix="scam_transcribe_")

        asr_svc = get_asr_service()
        result = asr_svc.transcribe(
            audio_input=audio_bytes,
            file_extension=file_extension,
            language=target_lang,
        )

        return TranscriptionResponse(
            status="success",
            transcript=result.transcript,
            detected_language=result.detected_language,
            language_probability=result.language_probability,
            duration_seconds=result.duration_seconds,
            processing_time_ms=result.processing_time_ms,
            is_empty=result.is_empty,
            warning=result.warning,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error during audio transcription: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Speech transcription failed: {str(exc)}",
        )
    finally:
        cleanup_temp_workspace(temp_workspace)


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze Phone Call for Scam Likelihood",
    description=(
        "Uploads an audio recording and/or dialogue transcript to perform acoustic, lexical, "
        "and multimodal fusion scam classification. Supports Mode A (Audio Only), Mode B (Transcript Only), "
        "and Mode C (Adaptive Multimodal Fusion)."
    ),
)
async def analyze_call(
    audio: Optional[UploadFile] = File(None, description="Optional audio recording (WAV, MP3, AAC, 3GP, FLAC, OGG, M4A)"),
    transcript: Optional[str] = Form(None, description="Optional dialogue transcript (auto-transcribed if omitted and audio provided)"),
    language: Optional[str] = Form(None, description="Optional spoken language hint ('en', 'hi', or auto)"),
    use_asr: bool = Form(True, description="Whether to automatically transcribe if transcript is omitted"),
    transcript_source: Optional[str] = Form(None, description="Source tag ('manual', 'user_edited', 'asr_auto')"),
    mode: str = Form("auto", description="Operational mode ('auto', 'multimodal', 'audio_only', 'transcript_only')"),
    model_suite: Optional[str] = Form(None, description="Model suite ('canonical', 'phase5_ood_guard', 'strategy_c', 'baseline', 'control')"),
) -> AnalysisResponse:
    # 1. Input Validation
    has_audio = audio is not None and getattr(audio, "filename", "") != ""
    has_transcript = transcript is not None and len(transcript.strip()) > 0

    if not has_audio and not has_transcript:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either an audio recording or a dialogue transcript must be provided for analysis.",
        )

    audio_bytes: Optional[bytes] = None
    file_extension: Optional[str] = None

    if has_audio and audio is not None:
        file_extension, audio_bytes = await validate_audio_upload(audio)

    target_lang = _validate_language_code(language)

    # 2. Privacy Lifecycle: Create Isolated Temp Workspace
    temp_workspace: Optional[Path] = None
    try:
        temp_workspace = create_temp_workspace(prefix="scam_call_")

        # 3. Run Inference Pipeline
        inference_svc = get_inference_service()
        response = inference_svc.analyze_call(
            audio_bytes=audio_bytes,
            file_extension=file_extension,
            transcript_text=transcript,
            language=target_lang,
            use_asr=use_asr,
            transcript_source=transcript_source,
            mode=mode,
            model_suite=model_suite,
        )
        return response

    except HTTPException:
        raise
    except ValueError as ve:
        logger.warning(f"Validation error during analysis: {ve}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Analysis validation failed: {str(ve)}",
        )
    except Exception as exc:
        logger.error(f"Internal error during multimodal analysis: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during audio processing or model inference. Please verify file integrity.",
        )
    finally:
        # Strict Privacy Guarantee: Enforce zero audio or transcript retention
        cleanup_temp_workspace(temp_workspace)
