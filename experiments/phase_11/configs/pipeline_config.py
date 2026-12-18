"""
Phase 11 — Data Preparation & Training Pipeline Configuration.
Defines hardware parameters, audio Condition B specifications,
text tokenization settings, dataset paths, and deterministic seeds.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any
import torch

# Base Directory Resolution
PHASE_11_DIR = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PHASE_11_DIR.parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent

# Hardware & Device Settings
CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
DEVICE_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "CPU"
VRAM_TOTAL_GB = (
    torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if CUDA_AVAILABLE
    else 0.0
)
VRAM_BUDGET_LIMIT_GB = 3.5  # RTX 2050 4 GB limit safeguard

# Determinism
RANDOM_SEED = 42

# Condition B Audio Preprocessing Parameters
AUDIO_SAMPLE_RATE: int = 16000
AUDIO_N_FFT: int = 1024
AUDIO_WIN_LENGTH: int = 1024
AUDIO_HOP_LENGTH: int = 256
AUDIO_N_MELS: int = 128
AUDIO_F_MIN: float = 0.0
AUDIO_F_MAX: float = 8000.0
AUDIO_TOP_DB: float = 80.0
AUDIO_TARGET_TIME_FRAMES: int = 2320
AUDIO_PAD_VALUE: float = -80.0
AUDIO_WINDOW_SAMPLES: int = (AUDIO_TARGET_TIME_FRAMES - 1) * AUDIO_HOP_LENGTH  # 593,664

# Condition B 3.8 kHz Butterworth Filter Specifications
BUTTERWORTH_ORDER: int = 8
BUTTERWORTH_CUTOFF_HZ: float = 3800.0
BUTTERWORTH_NORMALIZED_CUTOFF: float = BUTTERWORTH_CUTOFF_HZ / (AUDIO_SAMPLE_RATE / 2.0)  # 0.475
BUTTERWORTH_FILTER_TYPE: str = "low"
BUTTERWORTH_OUTPUT_TYPE: str = "sos"  # Second-order sections for numerical stability

# Mel Filterbank Diagnostic Cutoff Bins (Empirically mapped)
# Passband: Bins 0–93 (< 3,765.6 Hz)
# Transition Band: Bins 94–95 (~3,800 Hz)
# Stopband: Bins 96–127 (> 3,800 Hz)
MEL_STOPBAND_BIN_START: int = 96
MEL_STOPBAND_BIN_END: int = 128
MIN_STOPBAND_ATTENUATION_DB: float = 30.0

# Text Preprocessing & Tokenization Parameters
TOKENIZER_NAME: str = "distilbert-base-uncased"
MAX_TEXT_LENGTH: int = 128

# DataLoader & Training Batching Parameters
DEFAULT_BATCH_SIZE: int = 8
EVAL_BATCH_SIZE: int = 8
GRADIENT_ACCUMULATION_STEPS: int = 2  # Effective batch size = 16
NUM_WORKERS: int = 0  # Deterministic, safe for Windows CUDA multiprocessing
PIN_MEMORY: bool = CUDA_AVAILABLE

# Controlled Sampling Strategy
DEFAULT_CYBERSORCERESS_SAMPLING_WEIGHT: float = 2.0  # Max proposed 2.0x
VISHGUARD_SAMPLING_WEIGHT: float = 1.0

# Supported Audio Formats for PyAV / Soundfile Ingestion
SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".aac",
    ".3gp",
    ".flac",
    ".ogg",
    ".m4a",
}

# Dataset File Paths
DATASETS_DIR = PROJECT_ROOT / "datasets"
VISHGUARD_PROCESSED_DIR = DATASETS_DIR / "processed" / "VISHGUARD"
VISHGUARD_SPLITS_DIR = VISHGUARD_PROCESSED_DIR / "splits"

VISHGUARD_TRAIN_AUDIO_CSV = VISHGUARD_SPLITS_DIR / "train.csv"
VISHGUARD_VAL_AUDIO_CSV = VISHGUARD_SPLITS_DIR / "validation.csv"
VISHGUARD_TEST_AUDIO_CSV = VISHGUARD_SPLITS_DIR / "test.csv"

VISHGUARD_TRAIN_TEXT_CSV = VISHGUARD_SPLITS_DIR / "transcripts_train.csv"
VISHGUARD_VAL_TEXT_CSV = VISHGUARD_SPLITS_DIR / "transcripts_validation.csv"
VISHGUARD_TEST_TEXT_CSV = VISHGUARD_SPLITS_DIR / "transcripts_test.csv"

CYBERSORCERESS_PROCESSED_DIR = DATASETS_DIR / "processed" / "CyberSorceress"
CYBERSORCERESS_PROCESSED_MANIFEST = CYBERSORCERESS_PROCESSED_DIR / "cybersorceress_manifest.csv"
CYBERSORCERESS_CV_MANIFEST = (
    PHASE_11_DIR / "dataset_design" / "proposed_strategy_b_cross_validation_manifest.csv"
)

# Output Paths for Checkpoints and Logs
CHECKPOINTS_DIR = PHASE_11_DIR / "checkpoints"
CONTROL_CKPT_DIR = CHECKPOINTS_DIR / "control"
FOLD_CKPT_DIRS = {
    1: CHECKPOINTS_DIR / "fold_1",
    2: CHECKPOINTS_DIR / "fold_2",
    3: CHECKPOINTS_DIR / "fold_3",
    4: CHECKPOINTS_DIR / "fold_4",
}
LOGS_DIR = PHASE_11_DIR / "logs"


def get_pipeline_config() -> Dict[str, Any]:
    """Return dictionary summary of pipeline configurations."""
    return {
        "device": str(DEVICE),
        "device_name": DEVICE_NAME,
        "vram_total_gb": round(VRAM_TOTAL_GB, 2),
        "sample_rate": AUDIO_SAMPLE_RATE,
        "butterworth_cutoff_hz": BUTTERWORTH_CUTOFF_HZ,
        "butterworth_order": BUTTERWORTH_ORDER,
        "mel_bins": AUDIO_N_MELS,
        "target_time_frames": AUDIO_TARGET_TIME_FRAMES,
        "max_text_length": MAX_TEXT_LENGTH,
        "batch_size": DEFAULT_BATCH_SIZE,
        "grad_accum_steps": GRADIENT_ACCUMULATION_STEPS,
        "effective_batch_size": DEFAULT_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
        "cybersorceress_weight": DEFAULT_CYBERSORCERESS_SAMPLING_WEIGHT,
        "seed": RANDOM_SEED,
    }

