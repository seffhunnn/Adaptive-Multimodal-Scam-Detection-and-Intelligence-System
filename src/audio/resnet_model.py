"""
ResNet18 2D Convolutional Neural Network for Audio Scam Classification.

Established baseline architecture adapting standard ResNet-18 (He et al., 2016)
for Log-Mel spectrogram input tensors of shape [batch, 1, 128, 2320].
Trained entirely from scratch (weights=None) for fair scientific comparison
against the custom AudioScamCNN.

Architecture:
  - Input: [B, 1, 128, 2320]
  - Adapted Conv1: Conv2d(1->64, 7x7, stride=2, padding=3, bias=False)
  - BatchNorm + ReLU + MaxPool(3x3, stride=2, padding=1) -> [B, 64, 32, 580]
  - Residual Layer 1: 2 BasicBlocks (64 channels) -> [B, 64, 32, 580]
  - Residual Layer 2: 2 BasicBlocks (128 channels, stride=2) -> [B, 128, 16, 290]
  - Residual Layer 3: 2 BasicBlocks (256 channels, stride=2) -> [B, 256, 8, 145]
  - Residual Layer 4: 2 BasicBlocks (512 channels, stride=2) -> [B, 512, 4, 73]
  - Global Pooling: AdaptiveAvgPool2d((1, 1)) -> [B, 512, 1, 1] -> Flatten -> [B, 512]
  - Regularization: Dropout(p=dropout_rate)
  - Classification Head: Linear(512 -> num_classes)
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
from torchvision.models import resnet18


class AudioResNet18(nn.Module):
    """
    Standard ResNet-18 adapted for single-channel Log-Mel audio spectrogram classification.
    Trained strictly from scratch without ImageNet pretraining for fair research comparison.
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

        # Initialize torchvision ResNet-18 backbone strictly from scratch (weights=None)
        backbone = resnet18(weights=None)

        # Adapt first convolutional layer to accept single-channel spectrograms
        self.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        # Kaiming normal initialization for newly initialized conv1 layer
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        # Residual Stages (18 layers deep across blocks)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Global Average Pooling across spatial/temporal dimensions
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Regularization & Binary Classification Head
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.fc = nn.Linear(512, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the 512-dimensional pooled acoustic embedding prior to the classification head.

        Args:
            x: Log-Mel spectrogram tensor of shape [B, 1, 128, 2320] or [B, 1, 128, T].

        Returns:
            Pooled feature embedding tensor of shape [B, 512].
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        embedding = torch.flatten(x, 1)  # [B, 512]
        return embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning unnormalized class logits.

        Args:
            x: Log-Mel spectrogram tensor of shape [B, 1, 128, 2320].

        Returns:
            Logits tensor of shape [B, 2] (Class 0: Legitimate, Class 1: Scam).
        """
        embedding = self.extract_features(x)
        embedding = self.dropout(embedding)
        logits = self.fc(embedding)
        return logits

    def get_num_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


if __name__ == "__main__":
    # Model sanity check
    model = AudioResNet18(in_channels=1, num_classes=2, dropout_rate=0.3)
    total_p, train_p = model.get_num_parameters()
    dummy_input = torch.randn(2, 1, 128, 2320)
    out = model(dummy_input)
    emb = model.extract_features(dummy_input)
    print("ResNet18 Sanity Check Passed:")
    print(f"  Input Shape:     {list(dummy_input.shape)}")
    print(f"  Embedding Shape: {list(emb.shape)}")
    print(f"  Logits Shape:    {list(out.shape)}")
    print(f"  Parameters:      Total={total_p:,}, Trainable={train_p:,}")
