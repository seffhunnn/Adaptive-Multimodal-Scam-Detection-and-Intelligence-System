"""
Application Configuration Settings for the Scam Detection Backend.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Set, Optional, Dict
import torch

# Base Directory Resolution
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Compute Device Selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model Suite Selection ("canonical" [Original Six-Model Suite], "phase5_ood_guard" [Experimental Track A], "strategy_c", "control", "baseline", "tf_arf")
MODEL_SUITE: str = os.getenv("VISHGUARD_MODEL_SUITE", "canonical").lower()

# Checkpoint Base Directory
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
PHASE11_CKPT_DIR = EXPERIMENTS_DIR / "phase_11" / "checkpoints"

# -------------------------------------------------------------------------
# Primary Canonical System: Seven Evaluated Models (Phase 9 & 10 Evaluation)
# -------------------------------------------------------------------------
CANONICAL_AUDIO_CNN_PATH = PROJECT_ROOT / "models" / "audio" / "best_audio_cnn.pt"
CANONICAL_RESNET18_PATH = EXPERIMENTS_DIR / "model_comparison" / "resnet18" / "best_resnet18.pt"
CANONICAL_DISTILBERT_DIR = PROJECT_ROOT / "models" / "text" / "best_distilbert"
CANONICAL_DISTILBERT_PATH = CANONICAL_DISTILBERT_DIR / "pytorch_model.bin"
CANONICAL_LATE_FUSION_PATH = PROJECT_ROOT / "models" / "fusion" / "best_late_fusion.pt"
CANONICAL_EMBEDDING_FUSION_PATH = PROJECT_ROOT / "models" / "fusion" / "best_embedding_fusion.pt"
CANONICAL_ADAPTIVE_FUSION_PATH = EXPERIMENTS_DIR / "phase_7" / "adaptive_fusion" / "checkpoints" / "best_adaptive_fusion_phase7.pt"
CANONICAL_TF_ARF_PATH = EXPERIMENTS_DIR / "phase_9" / "checkpoints" / "best_trifactor_adaptive_fusion.pt"
CANONICAL_OOD_PARAMS_PATH = EXPERIMENTS_DIR / "phase_9" / "ood_reference_parameters.json"

CANONICAL_HASHES: Dict[str, str] = {
    "AudioScamCNN": "36f91cb15f89433f6cfd50ea4c6fa0d9e6d35de757386769c6bd8748bd2cba89",
    "AudioResNet18": "ee7af73256792ad5f5beccd903afa5d405cd0002e12e23c70b16a780e7e4172e",
    "DistilBERT": "0a668b5910711f019a6656e80e4a41172dc0329c99d503cc8c76fdf586a78f07",
    "LateFusion": "4f0f4a8edd017b785bbcb609e38a95a2be5fd86ec8d0ddbef3ef80d0d1dd8faa",
    "EmbeddingFusion": "7578eb95fe7508f8c48edf4523d3a3f1b325babd6af0009baba8c43ada88c04a",
    "AdaptiveFusion_Phase7": "25f48f732ddc0648e47fa156f0519013b2ca21f707704f259c029ce6c6670e65",
    "TF_ARF": "fac3c77e0bbd6293bcd411cfae8abfd693b334e227068e3b0ca1c4bd81d2b7d4",
}

# -------------------------------------------------------------------------
# Abstention & Insufficient Evidence Policy
# -------------------------------------------------------------------------
ABSTAIN_ENABLED: bool = True
ABSTAIN_LABEL: str = "ABSTAIN — INSUFFICIENT EVIDENCE"
ABSTAIN_MIN_WORDS: int = 3
ABSTAIN_Q_AUDIO_MIN: float = 0.20
ABSTAIN_MAHA_DIST_MAX: float = 50.0
ABSTAIN_TEXT_CONF_MIN: float = 0.10  # 2*|p_t - 0.5|
ABSTAIN_DUAL_DEGRADED_Q_AUDIO: float = 0.25
ABSTAIN_DUAL_DEGRADED_WORDS: int = 5

# Validated Canonical Abstention Thresholds (derived from VISHGUARD train/val + synthetic degradations)
ABSTAIN_Q_AUDIO_CANONICAL_MIN: float = 0.40
ABSTAIN_SNR_DB_MIN: float = 8.0
ABSTAIN_FLATNESS_MAX: float = 0.15
ABSTAIN_CLIPPING_RATE_MAX: float = 0.05
ABSTAIN_MAHA_DIST_CANONICAL_MAX: float = 20.0

# -------------------------------------------------------------------------
# Experimental Branch: Phase 5 Track A (phase5_ood_guard) Constants
# -------------------------------------------------------------------------
PHASE5_SUITE_NAME: str = "phase5_ood_guard"
PHASE5_OOD_SHRINKAGE_M0: float = 10.0
PHASE5_OOD_SHRINKAGE_SIGMA: float = 3.617872
PHASE5_FOREIGN_NON_ASCII_MAX: float = 0.10
PHASE5_MIN_TEXT_WORDS_FUSION: int = 3
PHASE5_AUDIO_MOD_OOD_MAX: float = 15.5
PHASE5_AUDIO_SEV_OOD_MAX: float = 20.0
PHASE5_AUDIO_LOW_QUALITY_SNR_Q_MIN: float = 0.70
PHASE5_TEXT_WEAK_MIN_WORDS: int = 12
PHASE5_TEXT_WEAK_MIN_CONF: float = 0.70
PHASE5_MODALITY_CONFLICT_MAX: float = 0.35

# -------------------------------------------------------------------------
# Primary System: Phase 13 Strategy C Four-Fold Ensemble Checkpoints
# -------------------------------------------------------------------------
STRATEGY_C_AUDIO_PATHS: Dict[str, Path] = {
    f"fold_{k}": PHASE11_CKPT_DIR / f"fold_{k}" / "audio_cnn" / f"best_audio_cnn_fold{k}.pt"
    for k in (1, 2, 3, 4)
}
STRATEGY_C_TEXT_DIRS: Dict[str, Path] = {
    f"fold_{k}": PHASE11_CKPT_DIR / f"fold_{k}" / "distilbert" / f"best_distilbert_fold{k}"
    for k in (1, 2, 3, 4)
}
STRATEGY_C_TEXT_WEIGHTS: Dict[str, Path] = {
    f"fold_{k}": STRATEGY_C_TEXT_DIRS[f"fold_{k}"] / "pytorch_model.bin"
    for k in (1, 2, 3, 4)
}
STRATEGY_C_FUSION_PATHS: Dict[str, Path] = {
    f"fold_{k}": PHASE11_CKPT_DIR / f"fold_{k}" / "adaptive_fusion" / f"best_adaptive_fusion_fold{k}.pt"
    for k in (1, 2, 3, 4)
}

# -------------------------------------------------------------------------
# Secondary System: Phase 12 VISHGUARD-Only Control Checkpoints
# -------------------------------------------------------------------------
CONTROL_DIR = PHASE11_CKPT_DIR / "control"
CONTROL_AUDIO_PATH = CONTROL_DIR / "audio_cnn" / "best_audio_cnn_control.pt"
CONTROL_TEXT_DIR = CONTROL_DIR / "distilbert" / "best_distilbert_control"
CONTROL_TEXT_WEIGHTS = CONTROL_TEXT_DIR / "pytorch_model.bin"
CONTROL_FUSION_PATH = CONTROL_DIR / "adaptive_fusion" / "best_adaptive_fusion_control.pt"

# -------------------------------------------------------------------------
# Historical Baseline: Phase 9 / Phase 7 / Phase 3 Checkpoints
# -------------------------------------------------------------------------
PHASE9_AUDIO_PATH = EXPERIMENTS_DIR / "phase_9_3" / "checkpoints" / "best_audio_cnn_improved.pt"
PHASE9_TEXT_DIR = EXPERIMENTS_DIR / "phase_9_3" / "checkpoints" / "distilbert_robust"
PHASE9_TEXT_WEIGHTS = PHASE9_TEXT_DIR / "pytorch_model.bin"
PHASE7_ADAPTIVE_FUSION_PATH = EXPERIMENTS_DIR / "phase_7" / "adaptive_fusion" / "checkpoints" / "best_adaptive_fusion_phase7.pt"
PHASE3_EMBEDDING_FUSION_PATH = EXPERIMENTS_DIR / "phase_3" / "checkpoints" / "best_embedding_fusion_phase3.pt"
PHASE3_LATE_FUSION_PATH = EXPERIMENTS_DIR / "phase_3" / "checkpoints" / "best_late_fusion_phase3.pt"

# Backward compatibility paths pointing to active suite
if MODEL_SUITE == "control":
    AUDIO_MODEL_PATH = CONTROL_AUDIO_PATH
    TEXT_MODEL_DIR = CONTROL_TEXT_DIR
    TEXT_WEIGHTS_PATH = CONTROL_TEXT_WEIGHTS
    ADAPTIVE_FUSION_PATH = CONTROL_FUSION_PATH
    EMBEDDING_FUSION_PATH = PHASE3_EMBEDDING_FUSION_PATH
    LATE_FUSION_PATH = PHASE3_LATE_FUSION_PATH
elif MODEL_SUITE in ("phase9", "phase7", "phase3", "baseline"):
    AUDIO_MODEL_PATH = PHASE9_AUDIO_PATH
    TEXT_MODEL_DIR = PHASE9_TEXT_DIR
    TEXT_WEIGHTS_PATH = PHASE9_TEXT_WEIGHTS
    ADAPTIVE_FUSION_PATH = PHASE7_ADAPTIVE_FUSION_PATH
    EMBEDDING_FUSION_PATH = PHASE3_EMBEDDING_FUSION_PATH
    LATE_FUSION_PATH = PHASE3_LATE_FUSION_PATH
elif MODEL_SUITE == "strategy_c":
    AUDIO_MODEL_PATH = STRATEGY_C_AUDIO_PATHS["fold_1"]
    TEXT_MODEL_DIR = STRATEGY_C_TEXT_DIRS["fold_1"]
    TEXT_WEIGHTS_PATH = STRATEGY_C_TEXT_WEIGHTS["fold_1"]
    ADAPTIVE_FUSION_PATH = STRATEGY_C_FUSION_PATHS["fold_1"]
    EMBEDDING_FUSION_PATH = PHASE3_EMBEDDING_FUSION_PATH
    LATE_FUSION_PATH = PHASE3_LATE_FUSION_PATH
else:
    # Default: Canonical TF-ARF Suite (Phase 11 Primary)
    AUDIO_MODEL_PATH = CANONICAL_AUDIO_CNN_PATH
    TEXT_MODEL_DIR = CANONICAL_DISTILBERT_DIR
    TEXT_WEIGHTS_PATH = CANONICAL_DISTILBERT_PATH
    ADAPTIVE_FUSION_PATH = CANONICAL_TF_ARF_PATH
    EMBEDDING_FUSION_PATH = CANONICAL_EMBEDDING_FUSION_PATH
    LATE_FUSION_PATH = CANONICAL_LATE_FUSION_PATH

# Adaptive Fusion Fallback Routing Mode ("learned" [Phase 7 Native default] or "forced" [w_a=1.0, w_t=0.0])
FALLBACK_ROUTING_MODE: str = os.getenv("VISHGUARD_FALLBACK_ROUTING", "learned").lower()

# Condition B Feature & Butterworth Filter Configuration
SAMPLE_RATE: int = 16000
N_FFT: int = 1024
WIN_LENGTH: int = 1024
HOP_LENGTH: int = 256
N_MELS: int = 128
F_MIN: float = 0.0
F_MAX: float = 8000.0
TOP_DB: float = 80.0
TARGET_TIME_FRAMES: int = 2320
PAD_VALUE: float = -80.0

# Condition B Low-Pass Filter: 8th-order Butterworth with 3.8 kHz cutoff
BUTTERWORTH_ORDER: int = 8
BUTTERWORTH_CUTOFF_HZ: float = 3800.0
BUTTERWORTH_NORMALIZED_CUTOFF: float = 3800.0 / (SAMPLE_RATE / 2.0)  # 0.475
USE_CONDITION_B: bool = True

# Windowing Configuration
# (2320 frames - 1) * hop_length = 593,664 samples ~= 37.104 seconds
WINDOW_SAMPLES: int = (TARGET_TIME_FRAMES - 1) * HOP_LENGTH

# Text Tokenization Configuration
MAX_TEXT_LENGTH: int = 128

# File Upload Constraints
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB
ALLOWED_AUDIO_EXTENSIONS: Set[str] = {
    ".wav",
    ".mp3",
    ".aac",
    ".3gp",
    ".flac",
    ".ogg",
    ".m4a",
}

# Decision Thresholds & Uncertainty Bands
DECISION_THRESHOLD: float = 0.50
UNCERTAINTY_LOW_THRESHOLD: float = 0.35    # Below 35%: Low Risk / Likely Legitimate
UNCERTAINTY_HIGH_THRESHOLD: float = 0.65   # Above 65%: Elevated Scam Risk (35%–65%: Indeterminate)
CONSENSUS_MIN_CONFIDENCE: float = 0.65     # Minimum decisive threshold for consensus


def classify_scam_probability(prob: Optional[float]) -> tuple[str, str]:
    """
    Classify scam probability into three-level uncertainty decision bands.
    Returns (classification_label, risk_tier).

    Bands:
      - prob < 0.35: ('Likely Legitimate', 'low_risk')
      - 0.35 <= prob <= 0.65: ('Indeterminate', 'indeterminate')
      - prob > 0.65: ('Elevated Scam Risk', 'elevated_risk')
    """
    if prob is None:
        return ("Not Evaluated", "unavailable")
    if prob < UNCERTAINTY_LOW_THRESHOLD:
        return ("Likely Legitimate", "low_risk")
    elif prob > UNCERTAINTY_HIGH_THRESHOLD:
        return ("Elevated Scam Risk", "elevated_risk")
    else:
        return ("Indeterminate", "indeterminate")


# ASR (Automatic Speech Recognition - Whisper) Configuration
WHISPER_MODEL_SIZE: str = "base"
WHISPER_DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_COMPUTE_TYPE: str = "float16" if torch.cuda.is_available() else "int8"
SUPPORTED_ASR_LANGUAGES: Set[str] = {"en", "hi"}

# API Metadata
API_TITLE = "Adaptive Multimodal Scam Detection and Intelligence System"
API_VERSION = "2.0.0"
API_DESCRIPTION = (
    "Production-grade backend service delivering real-time acoustic, lexical, and multimodal "
    "fusion scam detection using deep learning models trained on voice and transcript benchmarks."
)
