"""
Tri-Factor Adaptive Reliability Fusion (TF-ARF) Neural Network.

Implements the proposed improved multimodal fusion architecture for VISHGUARD:
  - Operates on the 16-dimensional Tri-Factor reliability vector:
    r_TF = [p_a, p_t, c_a, c_t, H_a, H_t, |p_a-p_t|, p_a-p_t, L_norm, T_norm,
            I_t, I_a_eff, Q_audio, D_audio, Q_text, M_atten]
  - Temperature-calibrated log-odds conversion for unimodal predictions.
  - Dynamic neural gating network with LayerNorm and Dropout.
  - Quality-gated soft fallback routing:
      s_hat_gate = s_gate + ln(m + 1e-6)
      where m = [min(Q_audio, D_audio) * I_a_eff, Q_text * I_t]
      w = Softmax(s_hat_gate)
  - Residual non-linear cross-modal interaction head.
  - Asymmetric modality fallback: drops unreliable/OOD audio without dropping text;
    drops missing/hallucinated text without dropping audio; reports uncertainty when both fail.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("trifactor_adaptive_fusion")


class TriFactorAdaptiveFusion(nn.Module):
    """
    Tri-Factor Adaptive Reliability Fusion (TF-ARF) Module.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 32,
        init_temp_a: float = 1.2,
        init_temp_t: float = 2.2,
        dropout_rate: float = 0.15,
        use_quality_masking: bool = True,
    ) -> None:
        """
        Initialize the TF-ARF model.

        Args:
            input_dim: Dimension of the reliability feature vector (default: 16).
            hidden_dim: Hidden layer dimension for gating network (default: 32).
            init_temp_a: Initial temperature for audio log-odds calibration.
            init_temp_t: Initial temperature for text log-odds calibration.
            dropout_rate: Dropout probability for gating network regularization.
            use_quality_masking: Whether to apply logarithmic soft fallback masking.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_quality_masking = use_quality_masking

        # Learnable calibration temperatures (Softplus ensures temp > 0.1)
        self.temp_a = nn.Parameter(torch.tensor(init_temp_a, dtype=torch.float32))
        self.temp_t = nn.Parameter(torch.tensor(init_temp_t, dtype=torch.float32))

        # Dynamic Gating Network: maps 16-D reliability vector to 2-D modality logits
        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 2),
        )

        # Residual Interaction Network: captures non-linear cross-modal synergies
        self.residual_net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 2),
        )
        self.gamma = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def compute_modality_log_odds(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute temperature-calibrated unimodal log-odds tensors.

        Args:
            features: [B, 16] feature tensor.

        Returns:
            Tuple of (logit_audio [B, 2], logit_text [B, 2]).
        """
        # Clamp unimodal probabilities to prevent log(0)
        p_a = features[:, 0].clamp(0.001, 0.999)
        p_t = features[:, 1].clamp(0.001, 0.999)

        # Temperature scaling
        t_a = F.softplus(self.temp_a) + 0.1
        t_t = F.softplus(self.temp_t) + 0.1

        # Log-odds: [log(1 - p), log(p)] / T
        logit_a = torch.stack([torch.log(1.0 - p_a), torch.log(p_a)], dim=-1) / t_a
        logit_t = torch.stack([torch.log(1.0 - p_t), torch.log(p_t)], dim=-1) / t_t
        return logit_a, logit_t

    def compute_fallback_mask(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute the physical and distributional fallback mask vector m = [m_audio, m_text].

        Formulation:
          m_audio = min(Q_audio, D_audio) * I_a_eff
          m_text  = Q_text * I_t

        Args:
            features: [B, 16] feature tensor.

        Returns:
            [B, 2] mask tensor clamped to [1e-6, 1.0].
        """
        # Feature indices:
        # Col 10: I_t
        # Col 11: I_a_eff
        # Col 12: Q_audio
        # Col 13: D_audio
        # Col 14: Q_text
        i_t = features[:, 10].clamp(0.0, 1.0)
        i_a_eff = features[:, 11].clamp(0.0, 1.0)
        q_a = features[:, 12].clamp(0.0, 1.0)
        d_a = features[:, 13].clamp(0.0, 1.0)
        q_t = features[:, 14].clamp(0.0, 1.0)

        # Audio reliability mask
        m_audio = torch.minimum(q_a, d_a) * i_a_eff
        # Text reliability mask
        m_text = q_t * i_t

        mask = torch.stack([m_audio, m_text], dim=-1).clamp(min=1e-6, max=1.0)
        return mask

    def forward(
        self,
        features: torch.Tensor,
        forced_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of TriFactorAdaptiveFusion.

        Args:
            features: [B, 16] Tri-Factor reliability feature tensor.
            forced_weights: Optional [B, 2] tensor to force weights (e.g. for ablations).

        Returns:
            Tuple of:
              - fused_logits: [B, 2] class logits (Class 0: Legit, Class 1: Scam)
              - weights: [B, 2] dynamic modality weights [w_audio, w_text]
        """
        if features.shape[-1] != self.input_dim:
            raise ValueError(f"Expected input dimension {self.input_dim}, got {features.shape[-1]}")

        logit_a, logit_t = self.compute_modality_log_odds(features)

        if forced_weights is not None:
            weights = forced_weights
        else:
            raw_gate_logits = self.gate_net(features)  # [B, 2]

            if self.use_quality_masking:
                # Quality-gated soft fallback masking: s_hat = s + ln(m + 1e-6)
                mask = self.compute_fallback_mask(features)  # [B, 2]
                masked_gate_logits = raw_gate_logits + torch.log(mask)
                weights = F.softmax(masked_gate_logits, dim=-1)
            else:
                weights = F.softmax(raw_gate_logits, dim=-1)

        w_a = weights[:, 0:1]
        w_t = weights[:, 1:2]

        # Residual cross-modal interaction
        res = self.residual_net(features)  # [B, 2]

        # Synthesize fused logit vector
        fused_logits = w_a * logit_a + w_t * logit_t + self.gamma * res
        return fused_logits, weights

    def predict_proba(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict calibrated scam probabilities and return modality weights.

        Args:
            features: [B, 16] feature tensor.

        Returns:
            Tuple of:
              - probs: [B] predicted scam probability in [0, 1]
              - weights: [B, 2] dynamic modality weights [w_audio, w_text]
        """
        logits, weights = self.forward(features)
        probs = F.softmax(logits, dim=-1)[:, 1]
        return probs, weights

    def get_routing_diagnostics(
        self,
        features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Return intermediate diagnostic values for forensic routing verification.

        Args:
            features: [B, 16] feature tensor.

        Returns:
            Dictionary containing intermediate tensors.
        """
        with torch.no_grad():
            raw_gate_logits = self.gate_net(features)
            mask = self.compute_fallback_mask(features)
            masked_gate_logits = raw_gate_logits + torch.log(mask)
            weights = F.softmax(masked_gate_logits, dim=-1)
            logits, _ = self.forward(features)
            probs = F.softmax(logits, dim=-1)[:, 1]

            return {
                "raw_gate_logits": raw_gate_logits,
                "fallback_mask": mask,
                "masked_gate_logits": masked_gate_logits,
                "modality_weights": weights,
                "fused_logits": logits,
                "predicted_scam_prob": probs,
            }

    def count_trainable_parameters(self) -> int:
        """Return the exact count of trainable parameters in this module."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        """Return the exact total parameter count."""
        return sum(p.numel() for p in self.parameters())
