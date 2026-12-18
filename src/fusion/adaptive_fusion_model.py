"""
Adaptive Reliability Multimodal Fusion Architecture (Phase 7).

Implements an entropy-aware, uncertainty-calibrated, dynamic gating network
for multimodal scam detection. Designed to address modality collapse and
over-reliance on overconfident text models when processing acoustically
distinguishable robocalls and cloaked social engineering scripts.

Features:
  - 12-dimensional decision & reliability state vector:
    [p_a, p_t, c_a, c_t, H_a, H_t, |p_a - p_t|, p_a - p_t, L_norm, T_norm, I_t, I_a]
  - Temperature-calibrated log-odds conversion for both modalities.
  - Dynamic Softmax routing predicting interpretable gating weights [w_a, w_t].
  - Residual non-linear cross-modal interaction head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any


class AdaptiveReliabilityFusion(nn.Module):
    """
    Dynamic Reliability Gating Network for Multimodal Fusion.
    
    Dynamically balances acoustic and lexical predictions according to:
      1. Modality scam probabilities (p_a, p_t)
      2. Modality confidences (c_a, c_t)
      3. Shannon entropy of predictions (H_a, H_t)
      4. Signed and unsigned modality disagreement
      5. Contextual transcript word count and audio duration
      6. Modality validity indicators (handling missing/corrupted modalities)
    """

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 32,
        init_temp_a: float = 1.2,
        init_temp_t: float = 2.2,
        dropout_rate: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Learnable calibration temperatures (ensures positive scaling via Softplus)
        self.temp_a = nn.Parameter(torch.tensor(init_temp_a, dtype=torch.float32))
        self.temp_t = nn.Parameter(torch.tensor(init_temp_t, dtype=torch.float32))

        # Gating network: maps 12-dim reliability vector to 2-dim modality logits
        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 2),
        )

        # Residual interaction network: captures non-linear cross-modal synergies
        self.residual_net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 2),
        )
        self.gamma = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def forward(
        self,
        features: torch.Tensor,
        forced_weights: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            features: [B, 12] reliability feature tensor.
            forced_weights: Optional [B, 2] tensor to force specific modality weights (used for ablations).
            
        Returns:
            fused_logits: [B, 2] unnormalized class logits (class 0 = legit, class 1 = scam).
            weights: [B, 2] dynamic modality gating weights [w_audio, w_text].
        """
        # Feature slicing:
        # col 0: p_audio, col 1: p_text
        p_a = features[:, 0].clamp(0.01, 0.99)
        p_t = features[:, 1].clamp(0.01, 0.99)

        # Temperature calibration: softplus ensures t > 0.1
        t_a = F.softplus(self.temp_a) + 0.1
        t_t = F.softplus(self.temp_t) + 0.1

        # Compute calibrated modality log-odds [B, 2]
        # Class 0: log(1 - p), Class 1: log(p)
        logit_a = torch.stack([torch.log(1.0 - p_a), torch.log(p_a)], dim=-1) / t_a
        logit_t = torch.stack([torch.log(1.0 - p_t), torch.log(p_t)], dim=-1) / t_t

        # Compute dynamic gating weights via Softmax [B, 2]
        if forced_weights is not None:
            weights = forced_weights
        else:
            g_logits = self.gate_net(features)
            weights = F.softmax(g_logits, dim=-1)

        w_a = weights[:, 0:1]
        w_t = weights[:, 1:2]

        # Residual cross-modal adjustment [B, 2]
        res = self.residual_net(features)

        # Synthesize fused logit vector
        fused_logits = w_a * logit_a + w_t * logit_t + self.gamma * res
        return fused_logits, weights

    def predict_proba(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict calibrated scam probability and return gating weights."""
        logits, weights = self.forward(features)
        probs = F.softmax(logits, dim=-1)[:, 1]
        return probs, weights


def compute_reliability_features(
    audio_prob: float | np.ndarray | torch.Tensor,
    text_prob: float | np.ndarray | torch.Tensor,
    duration_seconds: float | np.ndarray | torch.Tensor,
    word_count: float | np.ndarray | torch.Tensor,
    is_text_valid: float | np.ndarray | torch.Tensor = 1.0,
    is_audio_valid: float | np.ndarray | torch.Tensor = 1.0,
) -> np.ndarray:
    """
    Standardized feature extraction pipeline generating the 12-dim reliability vector.
    """
    import numpy as np

    p_a = np.clip(np.asarray(audio_prob, dtype=np.float32), 1e-6, 1.0 - 1e-6)
    p_t = np.clip(np.asarray(text_prob, dtype=np.float32), 1e-6, 1.0 - 1e-6)

    # 1. Distances from decision boundary [0, 1]
    c_a = np.abs(p_a - 0.5) * 2.0
    c_t = np.abs(p_t - 0.5) * 2.0

    # 2. Shannon Entropy [0, 1]
    h_a = -(p_a * np.log2(p_a) + (1.0 - p_a) * np.log2(1.0 - p_a))
    h_t = -(p_t * np.log2(p_t) + (1.0 - p_t) * np.log2(1.0 - p_t))

    # 3. Disagreements
    dis = np.abs(p_a - p_t)
    diff = p_a - p_t

    # 4. Contextual normalized durations and lengths
    words = np.asarray(word_count, dtype=np.float32)
    dur = np.asarray(duration_seconds, dtype=np.float32)
    l_norm = np.tanh(words / 40.0)
    t_norm = np.tanh(dur / 20.0)

    # 5. Validity flags (broadcast if scalar)
    if np.ndim(is_text_valid) == 0:
        i_t = np.full_like(p_a, is_text_valid, dtype=np.float32)
    else:
        i_t = np.asarray(is_text_valid, dtype=np.float32)

    if np.ndim(is_audio_valid) == 0:
        i_a = np.full_like(p_a, is_audio_valid, dtype=np.float32)
    else:
        i_a = np.asarray(is_audio_valid, dtype=np.float32)

    # Stack into [N, 12]
    features = np.column_stack([
        p_a, p_t, c_a, c_t, h_a, h_t, dis, diff, l_norm, t_norm, i_t, i_a
    ])
    return features
