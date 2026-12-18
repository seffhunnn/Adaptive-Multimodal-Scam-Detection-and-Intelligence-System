"""
Stage 2 Unit Test Suite for TF-ARF Architecture & Forward Routing (VISHGUARD).

Tests:
  1. 16-D Tri-Factor feature vector construction and sanitization.
  2. Input dimension, output dimension, parameter counts of TriFactorAdaptiveFusion.
  3. Clean in-domain multimodal routing dynamics.
  4. Saturated high-confidence OOD audio fallback (w_audio -> 0, w_text -> 1).
  5. Low physical audio quality fallback (Q_audio -> 0 => w_audio -> 0).
  6. Missing audio fallback (I_a = 0 => w_audio = 0).
  7. Missing text fallback (I_t = 0 => w_text -> 0, w_audio -> 1).
  8. Dual modality failure neutrality and maximum uncertainty (p_fused -> 0.50).
  9. Extreme probabilities (0.0, 1.0) and boundary safety.
 10. NaN and Inf robustness (no uncaught exceptions, finite outputs).
 11. Gating weights sum to 1.0 across all conditions.
 12. Full gradient flow and backpropagation through trainable parameters.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.trifactor_adaptive_fusion import TriFactorAdaptiveFusion
from src.fusion.trifactor_reliability_features import (
    TRIFACTOR_FEATURE_NAMES,
    compute_trifactor_reliability_features,
)


class TestTriFactorFeatures:
    """Tests for the 16-D Tri-Factor reliability feature vector."""

    def test_feature_dimension_and_names(self):
        assert len(TRIFACTOR_FEATURE_NAMES) == 16
        feats = compute_trifactor_reliability_features(
            audio_prob=0.7,
            text_prob=0.3,
            duration_seconds=12.0,
            word_count=25.0,
        )
        assert feats.shape == (1, 16)
        assert feats.dtype == np.float32

    def test_missing_audio_resets_features(self):
        feats = compute_trifactor_reliability_features(
            audio_prob=0.999,
            text_prob=0.2,
            duration_seconds=15.0,
            word_count=30.0,
            is_audio_valid=0.0,
            is_text_valid=1.0,
        )[0]
        # p_audio reset to 0.5
        assert math.isclose(feats[0], 0.5, abs_tol=1e-5)
        # c_audio reset to 0.0
        assert math.isclose(feats[2], 0.0, abs_tol=1e-5)
        # H_audio reset to 1.0 (maximum entropy)
        assert math.isclose(feats[4], 1.0, abs_tol=1e-5)
        # effective audio validity reset to 0.0
        assert math.isclose(feats[11], 0.0, abs_tol=1e-5)
        # Q_audio reset to 0.0
        assert math.isclose(feats[12], 0.0, abs_tol=1e-5)
        # D_audio reset to 0.0
        assert math.isclose(feats[13], 0.0, abs_tol=1e-5)

    def test_missing_text_resets_features(self):
        feats = compute_trifactor_reliability_features(
            audio_prob=0.8,
            text_prob=0.999,
            duration_seconds=15.0,
            word_count=30.0,
            is_audio_valid=1.0,
            is_text_valid=0.0,
        )[0]
        # p_text reset to 0.5
        assert math.isclose(feats[1], 0.5, abs_tol=1e-5)
        # c_text reset to 0.0
        assert math.isclose(feats[3], 0.0, abs_tol=1e-5)
        # H_text reset to 1.0
        assert math.isclose(feats[5], 1.0, abs_tol=1e-5)
        # I_t reset to 0.0
        assert math.isclose(feats[10], 0.0, abs_tol=1e-5)
        # Q_text reset to 0.0
        assert math.isclose(feats[14], 0.0, abs_tol=1e-5)

    def test_nan_and_inf_feature_sanitization(self):
        feats = compute_trifactor_reliability_features(
            audio_prob=float("nan"),
            text_prob=float("inf"),
            duration_seconds=-5.0,
            word_count=float("nan"),
            q_audio=float("inf"),
            d_audio=float("nan"),
        )
        assert not np.isnan(feats).any()
        assert not np.isinf(feats).any()
        assert feats.shape == (1, 16)


class TestTriFactorAdaptiveFusionModel:
    """Tests for the TriFactorAdaptiveFusion neural network architecture."""

    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        m = TriFactorAdaptiveFusion(input_dim=16, hidden_dim=32, dropout_rate=0.0)
        m.eval()
        return m

    def test_architecture_dimensions_and_parameter_count(self, model):
        assert model.input_dim == 16
        assert model.hidden_dim == 32
        param_count = model.count_trainable_parameters()
        assert param_count == 1479
        assert model.count_total_parameters() == 1479

    def test_gating_weights_sum_to_one(self, model):
        x = torch.randn(8, 16)
        # Ensure quality features are positive
        x[:, 10:15] = torch.rand(8, 5).clamp(0.01, 1.0)
        _, weights = model(x)
        assert weights.shape == (8, 2)
        sums = weights.sum(dim=-1)
        np.testing.assert_allclose(sums.detach().numpy(), 1.0, atol=1e-5)

    def test_clean_in_domain_routing(self, model):
        # Both modalities valid and high quality
        feats = compute_trifactor_reliability_features(
            audio_prob=0.85,
            text_prob=0.80,
            duration_seconds=15.0,
            word_count=35.0,
            q_audio=0.95,
            d_audio=0.92,
            q_text=1.0,
        )
        t_feats = torch.tensor(feats, dtype=torch.float32)
        _, weights = model(t_feats)
        w_a = float(weights[0, 0])
        w_t = float(weights[0, 1])
        # Both modalities should receive meaningful weight (> 10%)
        assert w_a > 0.10
        assert w_t > 0.10
        assert math.isclose(w_a + w_t, 1.0, abs_tol=1e-5)

    def test_saturated_ood_audio_rejection(self, model):
        # Audio is 0.9999 (saturated) but OOD (D_a = 0.001, Q_a = 0.10)
        feats = compute_trifactor_reliability_features(
            audio_prob=0.9999,
            text_prob=0.15,
            duration_seconds=15.0,
            word_count=35.0,
            q_audio=0.10,
            d_audio=0.001,
            q_text=1.0,
            is_audio_valid=1.0,
            is_text_valid=1.0,
        )
        t_feats = torch.tensor(feats, dtype=torch.float32)
        _, weights = model(t_feats)
        w_a = float(weights[0, 0])
        w_t = float(weights[0, 1])
        # Audio weight must drop to near zero, text weight must dominate
        assert w_a < 0.01
        assert w_t > 0.99

    def test_low_quality_audio_rejection(self, model):
        # Audio has normal D_a but physical quality is truncated (narrowband Q_a = 0.01)
        feats = compute_trifactor_reliability_features(
            audio_prob=0.90,
            text_prob=0.20,
            duration_seconds=15.0,
            word_count=35.0,
            q_audio=0.01,
            d_audio=0.90,
            q_text=1.0,
        )
        t_feats = torch.tensor(feats, dtype=torch.float32)
        _, weights = model(t_feats)
        w_a = float(weights[0, 0])
        w_t = float(weights[0, 1])
        assert w_a < 0.05
        assert w_t > 0.95

    def test_missing_audio_fallback(self, model):
        feats = compute_trifactor_reliability_features(
            audio_prob=0.5,
            text_prob=0.88,
            duration_seconds=0.0,
            word_count=30.0,
            is_audio_valid=0.0,
            is_text_valid=1.0,
        )
        t_feats = torch.tensor(feats, dtype=torch.float32)
        _, weights = model(t_feats)
        w_a = float(weights[0, 0])
        w_t = float(weights[0, 1])
        assert w_a < 0.001
        assert w_t > 0.999

    def test_missing_text_fallback(self, model):
        feats = compute_trifactor_reliability_features(
            audio_prob=0.88,
            text_prob=0.5,
            duration_seconds=15.0,
            word_count=0.0,
            q_audio=0.95,
            d_audio=0.90,
            is_audio_valid=1.0,
            is_text_valid=0.0,
        )
        t_feats = torch.tensor(feats, dtype=torch.float32)
        _, weights = model(t_feats)
        w_a = float(weights[0, 0])
        w_t = float(weights[0, 1])
        assert w_a > 0.95
        assert w_t < 0.05

    def test_dual_modality_failure_uncertainty(self, model):
        # Both modalities fail
        feats = compute_trifactor_reliability_features(
            audio_prob=0.99,
            text_prob=0.99,
            duration_seconds=0.0,
            word_count=0.0,
            is_audio_valid=0.0,
            is_text_valid=0.0,
        )
        t_feats = torch.tensor(feats, dtype=torch.float32)
        logits, weights = model(t_feats)
        prob = float(torch.softmax(logits, dim=-1)[0, 1])
        w_a = float(weights[0, 0])
        w_t = float(weights[0, 1])

        # Balanced weights and maximum uncertainty (prob near 0.50)
        assert math.isclose(w_a, 0.5, abs_tol=0.10)
        assert math.isclose(w_t, 0.5, abs_tol=0.10)
        assert math.isclose(prob, 0.5, abs_tol=0.05)

    def test_gradient_flow_trainable_parameters(self):
        trainable_model = TriFactorAdaptiveFusion(input_dim=16, hidden_dim=32, dropout_rate=0.15)
        trainable_model.train()

        x = torch.randn(4, 16, requires_grad=True)
        # Set positive validity/quality features
        x.data[:, 10:15] = torch.rand(4, 5).clamp(0.1, 1.0)

        targets = torch.tensor([1, 0, 1, 0], dtype=torch.long)
        logits, weights = trainable_model(x)

        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()

        # Check gradients for every trainable parameter
        for name, param in trainable_model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"
                assert not torch.isinf(param.grad).any(), f"Parameter {name} has Inf gradient"

    def test_extreme_probabilities_and_boundary_safety(self, model):
        # Test extreme boundary inputs (0.0 and 1.0)
        for p in [0.0, 1.0, 1e-9, 1.0 - 1e-9]:
            feats = compute_trifactor_reliability_features(
                audio_prob=p,
                text_prob=1.0 - p,
                duration_seconds=10.0,
                word_count=20.0,
                q_audio=0.9,
                d_audio=0.9,
            )
            t_feats = torch.tensor(feats, dtype=torch.float32)
            logits, weights = model(t_feats)
            assert not torch.isnan(logits).any()
            assert not torch.isnan(weights).any()
            assert not torch.isinf(logits).any()
            assert not torch.isinf(weights).any()


if __name__ == "__main__":
    pytest.main(["-v", __file__])
