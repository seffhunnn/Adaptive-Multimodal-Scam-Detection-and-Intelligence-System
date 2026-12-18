"""
Multimodal Fusion Inference Service.

Coordinates:
  1. Phase 13 Strategy C Four-Fold Adaptive Reliability Fusion Ensemble
  2. Phase 12 Control Adaptive Reliability Fusion
  3. Phase 7 Adaptive Reliability Fusion
  4. Phase 3 Intermediate (Embedding Fusion MLP) & Decision-Level (Confidence-Aware Late Fusion)
"""

from __future__ import annotations

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F

from backend.config import FALLBACK_ROUTING_MODE
from backend.services.model_loader import get_model_container
from src.fusion.adaptive_fusion_model import compute_reliability_features
from src.fusion.trifactor_reliability_features import compute_trifactor_reliability_features


class AdaptiveFusionOutput(tuple):
    """
    Tuple subclass supporting backward-compatible 3-element unpacking (prob, wa, wt)
    while preserving Strategy C fold diagnostic lists as attributes.
    """
    def __new__(cls, prob: float, wa: float, wt: float, fold_fusion_probs=None, fold_weights_audio=None, fold_weights_text=None):
        return super().__new__(cls, (prob, wa, wt))

    def __init__(self, prob: float, wa: float, wt: float, fold_fusion_probs=None, fold_weights_audio=None, fold_weights_text=None):
        self.fold_fusion_probs = fold_fusion_probs or []
        self.fold_weights_audio = fold_weights_audio or []
        self.fold_weights_text = fold_weights_text or []


class FusionService:
    """Coordinates intermediate, late, and adaptive reliability fusion inference."""

    def run_embedding_fusion(
        self,
        audio_embeddings: torch.Tensor,  # [B, 256]
        text_embedding: torch.Tensor,   # [1, 768]
    ) -> List[float]:
        """
        Pass concatenated 1,024-dim joint embeddings through EmbeddingFusionMLP.
        Returns list of scam probabilities for each window.
        """
        container = get_model_container()
        if container.embedding_model is None:
            return []

        b_size = audio_embeddings.size(0)
        expanded_text_emb = text_embedding.repeat(b_size, 1)  # [B, 768]
        joint_emb = torch.cat([audio_embeddings, expanded_text_emb], dim=-1)  # [B, 1024]

        with torch.inference_mode():
            logits = container.embedding_model(joint_emb)
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().tolist()
        return probs

    def run_late_fusion(
        self,
        audio_window_probs: List[float],
        text_prob: float,
    ) -> List[float]:
        """
        Build 5-dimensional decision vectors:
          [audio_scam_prob, text_scam_prob, audio_confidence, text_confidence, disagreement]
        and evaluate with ConfidenceAwareLateFusion.
        """
        container = get_model_container()
        if container.late_model is None:
            return []

        vectors = []
        for a_p in audio_window_probs:
            a_conf = max(a_p, 1.0 - a_p)
            t_conf = max(text_prob, 1.0 - text_prob)
            disagree = abs(a_p - text_prob)
            vectors.append([a_p, text_prob, a_conf, t_conf, disagree])

        late_features = torch.tensor(vectors, dtype=torch.float32, device=container.device)  # [B, 5]
        with torch.inference_mode():
            logits = container.late_model(late_features)
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().tolist()
        return probs

    def run_adaptive_fusion(
        self,
        audio_mean_prob: float,
        text_prob: Optional[float],
        duration_seconds: float,
        word_count: Optional[int],
        is_text_valid: bool = True,
        is_audio_valid: bool = True,
        fold_audio_probs: Optional[List[float]] = None,
        fold_text_probs: Optional[List[float]] = None,
    ) -> Tuple[float, float, float, List[float], List[float], List[float]]:
        """
        Evaluate Adaptive Reliability Fusion:
          Inputs: audio_mean_prob, text_prob, duration_seconds, word_count, validity flags.
          Optional: fold_audio_probs (length 4), fold_text_probs (length 4) for Strategy C.
          Returns:
            (mean_scam_prob, mean_weight_audio, mean_weight_text,
             fold_fusion_probs, fold_weights_audio, fold_weights_text)
        """
        container = get_model_container()

        # Handle text availability
        if not is_text_valid or text_prob is None:
            eff_text_prob = 0.5
            eff_words = 0
            text_valid_flag = 0.0
        else:
            eff_text_prob = float(text_prob)
            eff_words = int(word_count) if word_count is not None else 0
            text_valid_flag = 1.0

        # Handle audio availability
        if not is_audio_valid:
            eff_audio_prob = 0.5
            eff_duration = 0.0
            audio_valid_flag = 0.0
        else:
            eff_audio_prob = float(audio_mean_prob)
            eff_duration = float(duration_seconds)
            audio_valid_flag = 1.0

        forced_weights = None
        if not text_valid_flag and audio_valid_flag:
            # Mode A / Missing Transcript: Allocate 100% weight to Audio branch
            forced_weights = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=container.device)
        elif text_valid_flag and not audio_valid_flag:
            # Mode B / Missing Audio: Allocate 100% weight to Text branch
            forced_weights = torch.tensor([[0.0, 1.0]], dtype=torch.float32, device=container.device)

        # -------------------------------------------------------------
        # Branch 1: Primary System — Phase 13 Strategy C 4-Fold Ensemble
        # -------------------------------------------------------------
        if container.suite == "strategy_c" and len(container.strategy_c_fusion_models) == 4:
            fold_fusion_probs: List[float] = []
            fold_weights_audio: List[float] = []
            fold_weights_text: List[float] = []

            for idx, fold_k in enumerate(("fold_1", "fold_2", "fold_3", "fold_4")):
                fus_model = container.strategy_c_fusion_models[fold_k]

                # Use fold-specific audio/text probabilities if available (matching Phase 14 exactly)
                f_a = fold_audio_probs[idx] if (fold_audio_probs and len(fold_audio_probs) == 4 and audio_valid_flag) else eff_audio_prob
                f_t = fold_text_probs[idx] if (fold_text_probs and len(fold_text_probs) == 4 and text_valid_flag) else eff_text_prob

                feats = compute_reliability_features(
                    audio_prob=np.array([f_a], dtype=np.float32),
                    text_prob=np.array([f_t], dtype=np.float32),
                    duration_seconds=np.array([eff_duration], dtype=np.float32),
                    word_count=np.array([eff_words], dtype=np.float32),
                    is_text_valid=text_valid_flag,
                    is_audio_valid=audio_valid_flag,
                )
                feat_tensor = torch.tensor(feats, dtype=torch.float32, device=container.device)

                with torch.inference_mode():
                    logits, weights = fus_model(feat_tensor, forced_weights=forced_weights)
                    prob = float(F.softmax(logits, dim=-1)[0, 1].item())
                    wa = float(weights[0, 0].item())
                    wt = float(weights[0, 1].item())

                fold_fusion_probs.append(prob)
                fold_weights_audio.append(wa)
                fold_weights_text.append(wt)

            mean_scam_prob = float(np.mean(fold_fusion_probs))
            mean_wa = float(np.mean(fold_weights_audio))
            mean_wt = float(np.mean(fold_weights_text))

            return AdaptiveFusionOutput(mean_scam_prob, mean_wa, mean_wt, fold_fusion_probs, fold_weights_audio, fold_weights_text)

        # -------------------------------------------------------------
        # Branch 2: Single Model (Control or Phase 7/9)
        # -------------------------------------------------------------
        if container.adaptive_model is None:
            raise RuntimeError("Adaptive Reliability Fusion model is not initialized.")

        feats = compute_reliability_features(
            audio_prob=np.array([eff_audio_prob], dtype=np.float32),
            text_prob=np.array([eff_text_prob], dtype=np.float32),
            duration_seconds=np.array([eff_duration], dtype=np.float32),
            word_count=np.array([eff_words], dtype=np.float32),
            is_text_valid=text_valid_flag,
            is_audio_valid=audio_valid_flag,
        )
        feat_tensor = torch.tensor(feats, dtype=torch.float32, device=container.device)

        with torch.inference_mode():
            logits, weights = container.adaptive_model(feat_tensor, forced_weights=forced_weights)
            scam_prob = float(F.softmax(logits, dim=-1)[0, 1].item())
            wa = float(weights[0, 0].item())
            wt = float(weights[0, 1].item())

        return AdaptiveFusionOutput(scam_prob, wa, wt, [scam_prob], [wa], [wt])

    def run_trifactor_adaptive_fusion(
        self,
        audio_prob: float,
        text_prob: Optional[float],
        duration_seconds: float,
        word_count: Optional[int],
        q_audio: float = 1.0,
        d_audio: float = 1.0,
        m_distance: float = 0.0,
        m_atten: float = 1.0,
        is_audio_valid: bool = True,
        is_text_valid: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate Tri-Factor Adaptive Reliability Fusion (TF-ARF).
        Returns a dictionary with probabilities, gate weights, and reliability metrics.
        """
        container = get_model_container()
        if container.tf_arf_model is None:
            return {
                "scam_prob": 0.5,
                "gate_weight_audio": 0.5,
                "gate_weight_text": 0.5,
                "audio_reliability": 0.0,
                "text_reliability": 0.0,
                "q_audio": float(q_audio),
                "d_audio": float(d_audio),
                "mahalanobis_distance": float(m_distance),
            }

        eff_audio_prob = float(audio_prob) if is_audio_valid else 0.5
        eff_text_prob = float(text_prob) if (is_text_valid and text_prob is not None) else 0.5
        eff_duration = float(duration_seconds) if is_audio_valid else 0.0
        eff_words = int(word_count) if (is_text_valid and word_count is not None) else 0

        # Construct 16-D Tri-Factor reliability vector
        feats = compute_trifactor_reliability_features(
            audio_prob=np.array([eff_audio_prob], dtype=np.float32),
            text_prob=np.array([eff_text_prob], dtype=np.float32),
            duration_seconds=np.array([eff_duration], dtype=np.float32),
            word_count=np.array([eff_words], dtype=np.float32),
            q_audio=np.array([q_audio], dtype=np.float32),
            d_audio=np.array([d_audio], dtype=np.float32),
            m_distance=np.array([m_distance], dtype=np.float32),
            m_atten=np.array([m_atten], dtype=np.float32),
            is_audio_valid=1.0 if is_audio_valid else 0.0,
            is_text_valid=1.0 if is_text_valid else 0.0,
        )

        feat_tensor = torch.tensor(feats, dtype=torch.float32, device=container.device)

        with torch.inference_mode():
            logits, weights = container.tf_arf_model(feat_tensor)
            prob = float(F.softmax(logits, dim=-1)[0, 1].item())
            w_a = float(weights[0, 0].item())
            w_t = float(weights[0, 1].item())

        audio_rel = float(np.clip(q_audio * d_audio, 0.0, 1.0)) if is_audio_valid else 0.0
        text_rel = float(np.clip(feats[0, 14], 0.0, 1.0)) if is_text_valid else 0.0

        return {
            "scam_prob": prob,
            "gate_weight_audio": w_a,
            "gate_weight_text": w_t,
            "audio_reliability": audio_rel,
            "text_reliability": text_rel,
            "q_audio": float(q_audio),
            "d_audio": float(d_audio),
            "mahalanobis_distance": float(m_distance),
        }


_fusion_service = FusionService()


def get_fusion_service() -> FusionService:
    return _fusion_service
