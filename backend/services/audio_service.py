"""
Audio Processing Service for Multi-format Decoding, Resampling, Windowing,
and Standardized Condition B Log-Mel Feature Extraction.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from backend.config import (
    F_MAX,
    F_MIN,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    PAD_VALUE,
    SAMPLE_RATE,
    TARGET_TIME_FRAMES,
    TOP_DB,
    WIN_LENGTH,
    WINDOW_SAMPLES,
    USE_CONDITION_B,
)
from experiments.phase_11.preprocessing.condition_b_audio import ConditionBAudioPreprocessor

logger = logging.getLogger("backend_audio_service")


class AudioService:
    """
    Production audio ingestion engine enforcing Condition B standards:
      - Multi-format decoding (WAV, MP3, AAC, 3GP, FLAC, OGG, M4A).
      - Deterministic downmixing to float32 mono [-1.0, 1.0].
      - Band-limited sinc resampling to 16 kHz.
      - 8th-order Butterworth low-pass filtering at 3.8 kHz cutoff.
      - 128-bin Log-Mel Spectrogram extraction with contiguous window tiling.
    """

    def __init__(self) -> None:
        self.preprocessor = ConditionBAudioPreprocessor(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=F_MIN,
            f_max=F_MAX,
            top_db=TOP_DB,
            target_frames=TARGET_TIME_FRAMES,
            pad_value=PAD_VALUE,
            apply_lowpass=USE_CONDITION_B,
        )

    def decode_and_resample(self, audio_bytes: bytes, file_extension: str) -> Tuple[np.ndarray, float]:
        """
        Decode raw audio bytes and resample to 16 kHz Mono float32 array in [-1.0, 1.0].
        Returns (mono_audio_16k, total_duration_seconds).
        """
        return self.preprocessor.decode_and_resample(audio_bytes, file_extension)

    def extract_mel_tensor(self, audio_slice: np.ndarray) -> Tuple[torch.Tensor, bool, int]:
        """
        Transform a 1D audio slice into a standardized Log-Mel tensor of shape [1, 128, 2320].
        Returns (mel_tensor, is_padded, unpadded_frames).
        """
        mel_tensor, unpadded_frames, is_padded = self.preprocessor.extract_mel_spectrogram(audio_slice)
        return mel_tensor, is_padded, unpadded_frames

    def process_audio(
        self,
        audio_bytes: bytes,
        file_extension: str,
        apply_condition_b: Optional[bool] = None,
    ) -> Tuple[List[torch.Tensor], List[Dict[str, Any]], float]:
        """
        Process uploaded audio into a list of window tensors.
        If apply_condition_b is True (or None with USE_CONDITION_B enabled),
        applies 8th-order Butterworth low-pass filter (3.8 kHz cutoff).
        If apply_condition_b is False, preserves native Phase 9 wideband audio.
        Returns:
          - window_tensors: List[torch.Tensor], each of shape [1, 128, 2320]
          - window_metadata: List[Dict] with start_sec, end_sec, is_padded, unpadded_frames
          - duration_seconds: float
        """
        mono_16k, total_duration = self.decode_and_resample(audio_bytes, file_extension)

        should_filter = apply_condition_b if apply_condition_b is not None else USE_CONDITION_B
        if should_filter:
            filtered_16k = self.preprocessor.apply_butterworth_filter(mono_16k)
        else:
            filtered_16k = mono_16k

        total_samples = len(filtered_16k)

        # Contiguous window tiling across 37.1s (WINDOW_SAMPLES) blocks
        if total_samples <= WINDOW_SAMPLES:
            slices = [(0, total_samples)]
        else:
            slices = []
            start = 0
            while start < total_samples:
                end = min(start + WINDOW_SAMPLES, total_samples)
                slices.append((start, end))
                start = end

        window_tensors: List[torch.Tensor] = []
        window_metadata: List[Dict[str, Any]] = []

        for idx, (s_idx, e_idx) in enumerate(slices):
            slice_data = filtered_16k[s_idx:e_idx]
            mel_tensor, is_padded, unpadded_frames = self.extract_mel_tensor(slice_data)
            window_tensors.append(mel_tensor)

            window_metadata.append({
                "window_index": idx,
                "start_sec": round(s_idx / SAMPLE_RATE, 2),
                "end_sec": round(e_idx / SAMPLE_RATE, 2),
                "is_padded": is_padded,
                "unpadded_frames": unpadded_frames,
            })

        return window_tensors, window_metadata, round(total_duration, 2)


_audio_service = AudioService()


def get_audio_service() -> AudioService:
    return _audio_service
