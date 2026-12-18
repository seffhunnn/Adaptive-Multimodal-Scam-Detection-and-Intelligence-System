"""
Adaptive Multimodal Scam Detection and Intelligence System Inference Services Registry.
Re-exports the core inference orchestrators and ModelContainer.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.model_loader import ModelContainer, get_model_container
from backend.services.inference_service import InferenceService
from backend.services.asr_service import ASRService
from backend.services.audio_service import AudioService
from backend.services.text_service import TextService
from backend.services.fusion_service import FusionService

__all__ = [
    "ModelContainer",
    "get_model_container",
    "InferenceService",
    "ASRService",
    "AudioService",
    "TextService",
    "FusionService",
]
