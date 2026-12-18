"""
Adaptive Multimodal Scam Detection and Intelligence System Configuration Registry.
Re-exports application configuration constants, paths, and hyperparameters.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    DEVICE,
    MODEL_SUITE,
    SAMPLE_RATE,
    N_FFT,
    WIN_LENGTH,
    HOP_LENGTH,
    N_MELS,
    F_MIN,
    F_MAX,
    TOP_DB,
    TARGET_TIME_FRAMES,
    PAD_VALUE,
    BUTTERWORTH_ORDER,
    BUTTERWORTH_CUTOFF_HZ,
    WINDOW_SAMPLES,
    MAX_TEXT_LENGTH,
    MAX_FILE_SIZE_BYTES,
    ALLOWED_AUDIO_EXTENSIONS,
    DECISION_THRESHOLD,
    UNCERTAINTY_LOW_THRESHOLD,
    UNCERTAINTY_HIGH_THRESHOLD,
    classify_scam_probability,
    WHISPER_MODEL_SIZE,
    WHISPER_DEVICE,
    WHISPER_COMPUTE_TYPE,
    STRATEGY_C_AUDIO_PATHS,
    STRATEGY_C_TEXT_DIRS,
    STRATEGY_C_TEXT_WEIGHTS,
    STRATEGY_C_FUSION_PATHS,
)

__all__ = [
    "DEVICE",
    "MODEL_SUITE",
    "SAMPLE_RATE",
    "N_FFT",
    "WIN_LENGTH",
    "HOP_LENGTH",
    "N_MELS",
    "F_MIN",
    "F_MAX",
    "TOP_DB",
    "TARGET_TIME_FRAMES",
    "PAD_VALUE",
    "BUTTERWORTH_ORDER",
    "BUTTERWORTH_CUTOFF_HZ",
    "WINDOW_SAMPLES",
    "MAX_TEXT_LENGTH",
    "MAX_FILE_SIZE_BYTES",
    "ALLOWED_AUDIO_EXTENSIONS",
    "DECISION_THRESHOLD",
    "UNCERTAINTY_LOW_THRESHOLD",
    "UNCERTAINTY_HIGH_THRESHOLD",
    "classify_scam_probability",
    "WHISPER_MODEL_SIZE",
    "WHISPER_DEVICE",
    "WHISPER_COMPUTE_TYPE",
    "STRATEGY_C_AUDIO_PATHS",
    "STRATEGY_C_TEXT_DIRS",
    "STRATEGY_C_TEXT_WEIGHTS",
    "STRATEGY_C_FUSION_PATHS",
]
