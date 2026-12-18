"""
Multimodal Fusion Model Architectures for Scam Detection.

Implements two complementary fusion paradigms:
  1. EmbeddingFusionMLP (Intermediate/Early-Late Representation Fusion):
     Takes 1,024-dimensional concatenated embeddings (256-dim audio CNN + 768-dim DistilBERT),
     passing through multi-layer perceptron blocks with Batch Normalization,
     ReLU activations, and Dropout regularization.

  2. ConfidenceAwareLateFusion (Decision-Level Calibration Fusion):
     Takes a 5-dimensional decision signal vector:
     [audio_scam_prob, text_scam_prob, audio_confidence, text_confidence, disagreement]
     to produce a calibrated final scam prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple


class EmbeddingFusionMLP(nn.Module):
    """
    Multimodal Concatenated Embedding Classifier (1,024 -> 256 -> 64 -> 2).
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim1: int = 256,
        hidden_dim2: int = 64,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.BatchNorm1d(hidden_dim1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
        )

        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.BatchNorm1d(hidden_dim2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.75),
        )

        self.classifier = nn.Linear(hidden_dim2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits."""
        h1 = self.layer1(x)
        h2 = self.layer2(h1)
        logits = self.classifier(h2)
        return logits


class ConfidenceAwareLateFusion(nn.Module):
    """
    Decision-Level Confidence-Aware Meta-Classifier.
    Input features (dim=5):
      [0]: audio_scam_prob  (in [0, 1])
      [1]: text_scam_prob   (in [0, 1])
      [2]: audio_confidence (in [0.5, 1.0])
      [3]: text_confidence  (in [0.5, 1.0])
      [4]: disagreement     (|p_audio - p_text| in [0, 1])
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 16,
        num_classes: int = 2,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, late_features: torch.Tensor) -> torch.Tensor:
        """Forward pass returning class logits."""
        return self.net(late_features)


if __name__ == "__main__":
    # Sanity checks
    emb_model = EmbeddingFusionMLP()
    dummy_joint = torch.randn(4, 1024)
    out_emb = emb_model(dummy_joint)

    late_model = ConfidenceAwareLateFusion()
    dummy_late = torch.tensor([
        [0.1, 0.9, 0.9, 0.9, 0.8],
        [0.8, 0.85, 0.8, 0.85, 0.05],
        [0.05, 0.02, 0.95, 0.98, 0.03],
        [0.45, 0.55, 0.55, 0.55, 0.1],
    ], dtype=torch.float32)
    out_late = late_model(dummy_late)

    print("Fusion Models Sanity Check Passed:")
    print(f"  EmbeddingFusionMLP Output Shape:      {list(out_emb.shape)}")
    print(f"  ConfidenceAwareLateFusion Out Shape:  {list(out_late.shape)}")

