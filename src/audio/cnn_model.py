"""
Custom 2D Convolutional Neural Network (CNN) for Audio Scam Classification.

Designed for Log-Mel spectrogram input tensors of shape [batch, 1, 128, 2320].
The architecture extracts hierarchical acoustic representations across spectral
and temporal axes while avoiding large parameter footprints via global pooling.

Architecture:
  - Input: [B, 1, 128, 2320]
  - Block 1: Conv2d(1->32, 3x3) + BatchNorm + ReLU + MaxPool(2x2) -> [B, 32, 64, 1160]
  - Block 2: Conv2d(32->64, 3x3) + BatchNorm + ReLU + MaxPool(2x2) -> [B, 64, 32, 580]
  - Block 3: Conv2d(64->128, 3x3) + BatchNorm + ReLU + MaxPool(2x2) -> [B, 128, 16, 290]
  - Block 4: Conv2d(128->256, 3x3) + BatchNorm + ReLU -> [B, 256, 16, 290]
  - Global Pooling: AdaptiveAvgPool2d((1, 1)) -> [B, 256, 1, 1]
  - Regularization: Dropout(p=0.3)
  - Classifier: Linear(256 -> 2)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple


class AudioScamCNN(nn.Module):
    """
    4-Block 2D CNN classifier for audio scam detection from Log-Mel spectrograms.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # Convolutional Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Convolutional Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Convolutional Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Convolutional Block 4
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Adaptive Average Pooling
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Regularization and Classifier
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(256, num_classes)

    def extract_features(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Extract the 256-dimensional pooled acoustic embedding prior to classification.

        If lengths is provided, performs Active-Speech Masked Average Pooling,
        accounting for the 8x temporal downsampling across blocks 1-3.
        If lengths is None, falls back to standard AdaptiveAvgPool2d((1, 1)).

        lengths can be:
          - 1D tensor [B]: active frame counts per sample (speech starts at frame 0).
          - 2D tensor [B, 2]: [start_frame, end_frame] active bounds per sample.
        """
        x = self.block1(x)  # stride 2 temporal
        x = self.block2(x)  # stride 2 temporal
        x = self.block3(x)  # stride 2 temporal
        x = self.block4(x)  # no temporal downsampling -> total factor = 8

        if lengths is None:
            x = self.adaptive_pool(x)
            x = torch.flatten(x, 1)
            return x

        # Masked temporal pooling over active feature frames
        # x shape: [B, 256, 16, T_feat]
        b_size, c_dim, h_dim, t_feat = x.shape
        freq_avg = x.mean(dim=2)  # [B, 256, T_feat]
        device = x.device
        max_feat = torch.tensor(t_feat, device=device)

        if lengths.ndim == 1:
            start_feat = torch.zeros(b_size, dtype=torch.long, device=device)
            raw_end = (lengths + 7) // 8
            end_feat = torch.clamp(raw_end, min=1, max=t_feat)
        elif lengths.ndim == 2:
            start_feat = torch.clamp(lengths[:, 0] // 8, min=0, max=t_feat - 1)
            min_end = start_feat + 1
            raw_end = (lengths[:, 1] + 7) // 8
            end_feat = torch.minimum(torch.maximum(raw_end, min_end), max_feat)
        else:
            raise ValueError(f"Unsupported lengths tensor dimensions: {lengths.ndim}")

        time_idx = torch.arange(t_feat, device=device).unsqueeze(0)  # [1, T_feat]
        mask = (time_idx >= start_feat.unsqueeze(1)) & (time_idx < end_feat.unsqueeze(1))  # [B, T_feat]
        mask_float = mask.unsqueeze(1).float()  # [B, 1, T_feat]

        sum_feat = (freq_avg * mask_float).sum(dim=-1)  # [B, 256]
        valid_counts = mask_float.sum(dim=-1).clamp(min=1.0)  # [B, 1]
        pooled = sum_feat / valid_counts  # [B, 256]
        return pooled

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning unnormalized class logits."""
        embedding = self.extract_features(x, lengths=lengths)
        embedding = self.dropout(embedding)
        logits = self.classifier(embedding)
        return logits

    def get_num_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


if __name__ == "__main__":
    # Sanity check
    model = AudioScamCNN()
    total_p, train_p = model.get_num_parameters()
    dummy_input = torch.randn(2, 1, 128, 2320)
    out = model(dummy_input)
    emb = model.extract_features(dummy_input)
    print("Sanity Check Passed:")
    print(f"  Input Shape:     {list(dummy_input.shape)}")
    print(f"  Embedding Shape: {list(emb.shape)}")
    print(f"  Logits Shape:    {list(out.shape)}")
    print(f"  Parameters:      Total={total_p:,}, Trainable={train_p:,}")

