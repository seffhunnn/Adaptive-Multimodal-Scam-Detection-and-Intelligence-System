"""
Adaptive Multimodal Scam Detection and Intelligence System Preprocessing Registry.
Re-exports Condition B audio preprocessing, Butterworth filtering, and text preprocessing.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.phase_11.preprocessing.condition_b_audio import ConditionBAudioPreprocessor
from src.text.text_preprocessing import TextPreprocessor

__all__ = [
    "ConditionBAudioPreprocessor",
    "TextPreprocessor",
]
