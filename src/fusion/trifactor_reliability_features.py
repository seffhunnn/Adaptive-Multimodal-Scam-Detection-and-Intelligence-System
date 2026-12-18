"""
Tri-Factor Reliability Feature Vector Builder (VISHGUARD - TF-ARF).

Constructs the 16-dimensional Tri-Factor reliability vector (r_TF in R^16)
as specified in Phase 8 (experiments/phase_8/proposed_architecture.md).

Feature Specification (Exact Ordering):
  Col  0: p_a          - Unimodal audio scam probability in [0.0, 1.0]
  Col  1: p_t          - Unimodal text scam probability in [0.0, 1.0]
  Col  2: c_a          - Audio boundary distance / confidence 2*|p_a - 0.5| in [0.0, 1.0]
  Col  3: c_t          - Text boundary distance / confidence 2*|p_t - 0.5| in [0.0, 1.0]
  Col  4: H_a          - Audio Shannon entropy -sum(p log2 p) in [0.0, 1.0]
  Col  5: H_t          - Text Shannon entropy -sum(p log2 p) in [0.0, 1.0]
  Col  6: dis          - Absolute cross-modal disagreement |p_a - p_t| in [0.0, 1.0]
  Col  7: diff         - Signed cross-modal discrepancy (p_a - p_t) in [-1.0, 1.0]
  Col  8: L_norm       - Normalized transcript length tanh(word_count / 40.0) in [0.0, 1.0]
  Col  9: T_norm       - Normalized audio duration tanh(duration_seconds / 20.0) in [0.0, 1.0]
  Col 10: I_t          - Text validity flag in {0.0, 1.0}
  Col 11: I_a_eff      - Effective audio validity flag I_a * min(Q_audio, D_audio) in [0.0, 1.0]
  Col 12: Q_audio      - Physical acoustic signal quality index in [0.0, 1.0]
  Col 13: D_audio      - Distributional compatibility index in [0.0, 1.0]
  Col 14: Q_text       - Lexical text quality index in [0.0, 1.0]
  Col 15: M_atten      - Mahalanobis linear attenuation ReLU(1 - M / tau_ood) in [0.0, 1.0]

All features are strictly label-agnostic and guaranteed finite.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

logger = logging.getLogger("trifactor_features")

TRIFACTOR_FEATURE_NAMES: List[str] = [
    "p_audio",
    "p_text",
    "conf_audio",
    "conf_text",
    "entropy_audio",
    "entropy_text",
    "disagreement",
    "signed_difference",
    "length_norm",
    "duration_norm",
    "valid_text",
    "effective_valid_audio",
    "q_audio",
    "d_audio",
    "q_text",
    "m_attenuation",
]

DEFAULT_TAU_OOD: float = 4.259719
DEFAULT_SIGMA_CALIB: float = 3.617872


def sanitize_probability(p: Union[float, np.ndarray, torch.Tensor], eps: float = 1e-6) -> np.ndarray:
    """Clamp probabilities safely away from 0.0 and 1.0 to prevent log(0)."""
    p_arr = np.asarray(p, dtype=np.float32)
    p_arr = np.nan_to_num(p_arr, nan=0.5, posinf=1.0 - eps, neginf=eps)
    return np.clip(p_arr, eps, 1.0 - eps)


def compute_shannon_entropy(p: np.ndarray) -> np.ndarray:
    """Compute binary Shannon entropy H(p) = -p log2(p) - (1-p) log2(1-p) in [0, 1]."""
    p_clamped = np.clip(p, 1e-7, 1.0 - 1e-7)
    h = -(p_clamped * np.log2(p_clamped) + (1.0 - p_clamped) * np.log2(1.0 - p_clamped))
    return np.clip(h, 0.0, 1.0).astype(np.float32)


def compute_trifactor_reliability_features(
    audio_prob: Union[float, np.ndarray, list],
    text_prob: Union[float, np.ndarray, list],
    duration_seconds: Union[float, np.ndarray, list],
    word_count: Union[float, np.ndarray, list],
    q_audio: Optional[Union[float, np.ndarray, list]] = None,
    d_audio: Optional[Union[float, np.ndarray, list]] = None,
    q_text: Optional[Union[float, np.ndarray, list]] = None,
    m_distance: Optional[Union[float, np.ndarray, list]] = None,
    m_atten: Optional[Union[float, np.ndarray, list]] = None,
    is_audio_valid: Union[float, np.ndarray, list] = 1.0,
    is_text_valid: Union[float, np.ndarray, list] = 1.0,
    tau_ood: float = DEFAULT_TAU_OOD,
    sigma_calib: float = DEFAULT_SIGMA_CALIB,
) -> np.ndarray:
    """
    Construct the 16-dimensional Tri-Factor reliability feature matrix.

    Args:
        audio_prob: Unimodal audio scam probability in [0, 1].
        text_prob: Unimodal text scam probability in [0, 1].
        duration_seconds: Audio duration in seconds.
        word_count: Transcript word count.
        q_audio: Physical acoustic quality index in [0, 1] (defaults to 1.0 if None).
        d_audio: Distributional compatibility index in [0, 1] (computed from m_distance if provided, else 1.0).
        q_text: Lexical text quality index in [0, 1] (computed from word_count if None).
        m_distance: Mahalanobis distance to in-domain centroids (optional).
        m_atten: Direct attenuation factor (computed from m_distance and tau_ood if None).
        is_audio_valid: Binary flag indicating if audio input exists and is non-empty.
        is_text_valid: Binary flag indicating if text input exists and is non-empty.
        tau_ood: OOD decision threshold (default: 4.259719).
        sigma_calib: Calibration scale for exponential compatibility (default: 3.617872).

    Returns:
        np.ndarray of shape (N, 16) with dtype float32.
    """
    p_a = sanitize_probability(audio_prob)
    p_t = sanitize_probability(text_prob)

    # Ensure 1D arrays for vectorization
    if p_a.ndim == 0:
        p_a = np.array([p_a], dtype=np.float32)
    if p_t.ndim == 0:
        p_t = np.array([p_t], dtype=np.float32)

    N = max(len(p_a), len(p_t))
    if len(p_a) == 1 and N > 1:
        p_a = np.repeat(p_a, N)
    if len(p_t) == 1 and N > 1:
        p_t = np.repeat(p_t, N)

    dur = np.asarray(duration_seconds, dtype=np.float32)
    if dur.ndim == 0:
        dur = np.repeat(dur, N)
    dur = np.nan_to_num(dur, nan=0.0, posinf=60.0, neginf=0.0)

    words = np.asarray(word_count, dtype=np.float32)
    if words.ndim == 0:
        words = np.repeat(words, N)
    words = np.nan_to_num(words, nan=0.0, posinf=500.0, neginf=0.0)

    # Validity indicators
    i_a = np.asarray(is_audio_valid, dtype=np.float32)
    if i_a.ndim == 0:
        i_a = np.repeat(i_a, N)
    i_a = np.clip(np.nan_to_num(i_a, nan=0.0), 0.0, 1.0)

    i_t = np.asarray(is_text_valid, dtype=np.float32)
    if i_t.ndim == 0:
        i_t = np.repeat(i_t, N)
    i_t = np.clip(np.nan_to_num(i_t, nan=0.0), 0.0, 1.0)

    # Handle missing audio: when i_a == 0, reset p_a to uninformative prior 0.5
    missing_a_mask = (i_a < 0.5)
    p_a[missing_a_mask] = 0.5

    # Handle missing text: when i_t == 0, reset p_t to uninformative prior 0.5
    missing_t_mask = (i_t < 0.5)
    p_t[missing_t_mask] = 0.5

    # 1. Prediction Confidence (distance from 0.5 boundary) in [0, 1]
    c_a = np.abs(p_a - 0.5) * 2.0
    c_t = np.abs(p_t - 0.5) * 2.0
    c_a[missing_a_mask] = 0.0
    c_t[missing_t_mask] = 0.0

    # 2. Shannon Entropy in [0, 1] (maximum entropy 1.0 when missing)
    h_a = compute_shannon_entropy(p_a)
    h_t = compute_shannon_entropy(p_t)
    h_a[missing_a_mask] = 1.0
    h_t[missing_t_mask] = 1.0

    # 3. Cross-modal disagreement and signed discrepancy
    dis = np.abs(p_a - p_t)
    diff = p_a - p_t
    # If either modality is missing, disagreement is 0.0
    dis[missing_a_mask | missing_t_mask] = 0.0
    diff[missing_a_mask | missing_t_mask] = 0.0

    # 4. Contextual lengths
    l_norm = np.tanh(words / 40.0)
    t_norm = np.tanh(dur / 20.0)
    l_norm[missing_t_mask] = 0.0
    t_norm[missing_a_mask] = 0.0

    # 5. Acoustic physical quality index Q_audio
    if q_audio is None:
        q_a = np.ones(N, dtype=np.float32)
    else:
        q_a = np.asarray(q_audio, dtype=np.float32)
        if q_a.ndim == 0:
            q_a = np.repeat(q_a, N)
    q_a = np.clip(np.nan_to_num(q_a, nan=0.0), 0.0, 1.0)
    q_a[missing_a_mask] = 0.0

    # 6. Distributional compatibility index D_audio and Attenuation M_atten
    if d_audio is not None:
        d_a = np.asarray(d_audio, dtype=np.float32)
        if d_a.ndim == 0:
            d_a = np.repeat(d_a, N)
    elif m_distance is not None:
        m_dist = np.asarray(m_distance, dtype=np.float32)
        if m_dist.ndim == 0:
            m_dist = np.repeat(m_dist, N)
        d_a = np.exp(- (m_dist ** 2) / (2.0 * (sigma_calib ** 2)))
    else:
        d_a = np.ones(N, dtype=np.float32)
    d_a = np.clip(np.nan_to_num(d_a, nan=0.0), 0.0, 1.0)
    d_a[missing_a_mask] = 0.0

    # Attenuation factor M_atten
    if m_atten is not None:
        m_att = np.asarray(m_atten, dtype=np.float32)
        if m_att.ndim == 0:
            m_att = np.repeat(m_att, N)
    elif m_distance is not None:
        m_dist = np.asarray(m_distance, dtype=np.float32)
        if m_dist.ndim == 0:
            m_dist = np.repeat(m_dist, N)
        m_att = np.maximum(0.0, 1.0 - (m_dist / tau_ood))
    else:
        m_att = np.ones(N, dtype=np.float32)
    m_att = np.clip(np.nan_to_num(m_att, nan=0.0), 0.0, 1.0)
    m_att[missing_a_mask] = 0.0

    # 7. Lexical quality index Q_text
    if q_text is not None:
        q_t = np.asarray(q_text, dtype=np.float32)
        if q_t.ndim == 0:
            q_t = np.repeat(q_t, N)
    else:
        # Default text quality: penalize very short transcripts (< 5 words)
        q_t = np.clip(words / 5.0, 0.0, 1.0)
    q_t = np.clip(np.nan_to_num(q_t, nan=0.0), 0.0, 1.0)
    q_t[missing_t_mask] = 0.0

    # 8. Effective audio validity flag I_a_eff = I_a * min(Q_audio, D_audio)
    i_a_eff = i_a * np.minimum(q_a, d_a)
    i_a_eff = np.clip(np.nan_to_num(i_a_eff, nan=0.0), 0.0, 1.0)

    # Assemble into exact 16-D tensor
    features = np.column_stack([
        p_a,        # Col 0
        p_t,        # Col 1
        c_a,        # Col 2
        c_t,        # Col 3
        h_a,        # Col 4
        h_t,        # Col 5
        dis,        # Col 6
        diff,       # Col 7
        l_norm,     # Col 8
        t_norm,     # Col 9
        i_t,        # Col 10
        i_a_eff,    # Col 11
        q_a,        # Col 12
        d_a,        # Col 13
        q_t,        # Col 14
        m_att,      # Col 15
    ]).astype(np.float32)

    return features
