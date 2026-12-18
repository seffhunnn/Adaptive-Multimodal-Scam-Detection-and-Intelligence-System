"""
Adaptive Multimodal Scam Detection and Intelligence System Model Architectures Registry.
Re-exports the 5 core neural network architectures.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is available in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.cnn_model import AudioScamCNN
from src.text.distilbert_model import DistilBertScamClassifier
from src.fusion.adaptive_fusion_model import AdaptiveReliabilityFusion, compute_reliability_features
from src.fusion.fusion_model import EmbeddingFusionMLP, ConfidenceAwareLateFusion

__all__ = [
    "AudioScamCNN",
    "DistilBertScamClassifier",
    "AdaptiveReliabilityFusion",
    "compute_reliability_features",
    "EmbeddingFusionMLP",
    "ConfidenceAwareLateFusion",
]
