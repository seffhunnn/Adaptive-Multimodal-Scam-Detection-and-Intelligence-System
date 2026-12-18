"""
End-to-End Multimodal Scam Detection Inference Orchestrator.

Supports:
  - Mode A: Audio Only (Condition B -> 4 Audio CNNs -> Mean Probability)
  - Mode B: Transcript Only (Tokenization -> 4 DistilBERTs -> Mean Probability)
  - Mode C: Adaptive Multimodal Fusion (Both Branches -> 4 Adaptive Fusion models -> Mean Probability)
  - Graceful Fallback with clear provenance telemetry
  - Zero cloud dependencies, strictly local execution
"""

from __future__ import annotations

import math
import time
import uuid
import logging
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backend.config import (
    DECISION_THRESHOLD,
    TARGET_TIME_FRAMES,
    ABSTAIN_ENABLED,
    ABSTAIN_LABEL,
    ABSTAIN_MIN_WORDS,
    ABSTAIN_Q_AUDIO_MIN,
    ABSTAIN_MAHA_DIST_MAX,
    ABSTAIN_TEXT_CONF_MIN,
    ABSTAIN_DUAL_DEGRADED_Q_AUDIO,
    ABSTAIN_DUAL_DEGRADED_WORDS,
    ABSTAIN_Q_AUDIO_CANONICAL_MIN,
    ABSTAIN_SNR_DB_MIN,
    ABSTAIN_FLATNESS_MAX,
    ABSTAIN_CLIPPING_RATE_MAX,
    ABSTAIN_MAHA_DIST_CANONICAL_MAX,
    PHASE5_SUITE_NAME,
    PHASE5_OOD_SHRINKAGE_M0,
    PHASE5_OOD_SHRINKAGE_SIGMA,
    PHASE5_FOREIGN_NON_ASCII_MAX,
    PHASE5_MIN_TEXT_WORDS_FUSION,
    PHASE5_AUDIO_MOD_OOD_MAX,
    PHASE5_AUDIO_SEV_OOD_MAX,
    PHASE5_AUDIO_LOW_QUALITY_SNR_Q_MIN,
    PHASE5_TEXT_WEAK_MIN_WORDS,
    PHASE5_TEXT_WEAK_MIN_CONF,
    PHASE5_MODALITY_CONFLICT_MAX,
    classify_scam_probability,
)
from backend.services.model_loader import get_model_container
from backend.services.audio_service import get_audio_service
from backend.services.text_service import get_text_service
from backend.services.fusion_service import get_fusion_service
from backend.services.asr_service import get_asr_service
from backend.schemas.response import (
    AnalysisResponse,
    ModalityResult,
    WindowPredictionItem,
)

logger = logging.getLogger("backend_inference_service")


def evaluate_modality_consensus(
    audio_prob: Optional[float],
    text_prob: Optional[float],
    audio_available: bool = True,
    text_available: bool = True,
) -> tuple[str, str]:
    """
    Evaluate confidence-aware consensus between Audio CNN and DistilBERT text models.
    Returns (consensus_status, consensus_message).
    """
    if not text_available:
        return (
            "single_modality",
            "Acoustic-Only Mode: No dialogue transcript was supplied or evaluated. "
            "Analysis relies exclusively on the Audio CNN branch. "
            "Multimodal consensus cannot be established without lexical evidence."
        )

    if not audio_available:
        return (
            "single_modality",
            "Transcript-Only Mode: Analysis relies exclusively on the DistilBERT branch. "
            "Multimodal consensus cannot be established without acoustic evidence."
        )

    if audio_prob is None or text_prob is None:
        return ("unavailable", "Modality outputs unavailable.")

    audio_label, audio_tier = classify_scam_probability(audio_prob)
    text_label, text_tier = classify_scam_probability(text_prob)

    # Case A: Both decisively elevated scam risk (> 65%)
    if audio_tier == "elevated_risk" and text_tier == "elevated_risk":
        return (
            "agreement",
            f"Model Consensus: Both acoustic frequency features ({audio_prob*100:.1f}%) and "
            f"dialogue transcript text ({text_prob*100:.1f}%) concordantly classify this call as Elevated Scam Risk."
        )

    # Case D: Both decisively likely legitimate (< 35%)
    if audio_tier == "low_risk" and text_tier == "low_risk":
        return (
            "agreement",
            f"Model Consensus: Both acoustic frequency features ({audio_prob*100:.1f}%) and "
            f"dialogue transcript text ({text_prob*100:.1f}%) concordantly classify this call as Likely Legitimate."
        )

    # Case C: Decisive Contradiction (one elevated > 65%, one low < 35%)
    if (audio_tier == "elevated_risk" and text_tier == "low_risk") or (audio_tier == "low_risk" and text_tier == "elevated_risk"):
        return (
            "disagreement",
            f"Modality Contradiction Detected: Acoustic model indicates {audio_label.lower()} ({audio_prob*100:.1f}%), "
            f"while linguistic text model indicates {text_label.lower()} ({text_prob*100:.1f}%). "
            f"The modalities disagree; manual investigation is recommended."
        )

    # Case B: Uncertainty / Indeterminate (one or both in [35%, 65%])
    if audio_tier == "indeterminate" and text_tier == "elevated_risk":
        return (
            "uncertainty",
            f"No Model Consensus (Acoustic Indeterminate): Acoustic features are indeterminate ({audio_prob*100:.1f}%); "
            f"overall scam risk is driven by conversational transcript markers ({text_prob*100:.1f}%)."
        )
    elif audio_tier == "indeterminate" and text_tier == "low_risk":
        return (
            "uncertainty",
            f"No Model Consensus: Text model indicates likely legitimate ({text_prob*100:.1f}%), "
            f"but acoustic model is indeterminate ({audio_prob*100:.1f}%)."
        )
    elif text_tier == "indeterminate" and audio_tier == "elevated_risk":
        return (
            "uncertainty",
            f"No Model Consensus (Transcript Indeterminate): Dialogue transcript markers are indeterminate ({text_prob*100:.1f}%); "
            f"overall scam risk is driven primarily by acoustic frequency features ({audio_prob*100:.1f}%)."
        )
    elif text_tier == "indeterminate" and audio_tier == "low_risk":
        return (
            "uncertainty",
            f"No Model Consensus: Acoustic model indicates likely legitimate ({audio_prob*100:.1f}%), "
            f"but text model is indeterminate ({text_prob*100:.1f}%)."
        )
    else:  # Both indeterminate
        return (
            "uncertainty",
            f"High Modality Uncertainty: Both acoustic features ({audio_prob*100:.1f}%) and "
            f"dialogue transcript text ({text_prob*100:.1f}%) fall within the indeterminate decision band (35%–65%)."
        )


def _evaluate_canonical_abstention(
    *,
    audio_available: bool,
    text_available: bool,
    is_valid_audio: bool,
    q_audio: float,
    snr_db: Optional[float],
    spectral_flatness: Optional[float],
    clipping_rate: Optional[float],
    d_audio: float,
    m_dist: float,
    transcript_words: Optional[int],
    text_mean_prob: Optional[float],
) -> tuple[bool, Optional[str]]:
    """Evaluate validated canonical abstention rules derived from VISHGUARD train/val."""
    if not ABSTAIN_ENABLED:
        return False, None

    if not audio_available and not text_available:
        return True, "Neither acoustic recording nor conversational transcript was provided or available."

    degradation_causes: List[str] = []
    if not is_valid_audio or q_audio < ABSTAIN_Q_AUDIO_CANONICAL_MIN:
        degradation_causes.append(f"Quality Index {q_audio:.2f} < {ABSTAIN_Q_AUDIO_CANONICAL_MIN}")
    if (
        snr_db is not None
        and snr_db < ABSTAIN_SNR_DB_MIN
        and spectral_flatness is not None
        and spectral_flatness > ABSTAIN_FLATNESS_MAX
    ):
        degradation_causes.append(
            f"severe noise (SNR {snr_db:.1f} dB < {ABSTAIN_SNR_DB_MIN} dB, flatness {spectral_flatness:.2f} > {ABSTAIN_FLATNESS_MAX})"
        )
    if clipping_rate is not None and clipping_rate > ABSTAIN_CLIPPING_RATE_MAX:
        degradation_causes.append(f"waveform clipping ({clipping_rate*100:.1f}% > {ABSTAIN_CLIPPING_RATE_MAX*100:.0f}%)")
    if m_dist > ABSTAIN_MAHA_DIST_CANONICAL_MAX:
        degradation_causes.append(f"severe OOD acoustic shift (Mahalanobis distance {m_dist:.2f} > {ABSTAIN_MAHA_DIST_CANONICAL_MAX})")

    audio_degraded = len(degradation_causes) > 0
    text_conf = abs(text_mean_prob - 0.5) * 2.0 if text_mean_prob is not None else 0.0
    text_uncertain = text_mean_prob is not None and text_conf < ABSTAIN_TEXT_CONF_MIN

    if audio_available and not text_available and audio_degraded:
        return True, (
            f"Acoustic audio signal is degraded ({'; '.join(degradation_causes)}) "
            f"and no dialogue transcript was available."
        )

    if (
        text_available
        and not audio_available
        and transcript_words is not None
        and transcript_words < ABSTAIN_MIN_WORDS
        and text_uncertain
    ):
        return True, (
            f"Dialogue transcript is too brief ({transcript_words} words) with indeterminate confidence, "
            f"and no audio recording was supplied."
        )

    if (
        audio_available
        and text_available
        and (audio_degraded or d_audio < 0.05)
        and transcript_words is not None
        and transcript_words < ABSTAIN_DUAL_DEGRADED_WORDS
        and text_uncertain
    ):
        cause_str = "; ".join(degradation_causes) if degradation_causes else f"OOD compatibility {d_audio:.3f} < 0.05"
        return True, (
            f"Dual-modality severe degradation: Acoustic audio is degraded ({cause_str}) "
            f"and dialogue transcript lacks sufficient discriminatory context ({transcript_words} words)."
        )

    return False, None


def _aggregate_window_probs_dur_weighted(
    probs: List[float],
    unpadded_frames: List[int],
) -> float:
    """Compute valid-duration (unpadded frame count) weighted mean window probability."""
    if not probs:
        return 0.5
    if len(probs) == 1 or len(unpadded_frames) != len(probs):
        return float(np.mean(probs))
    p_arr = np.asarray(probs, dtype=np.float64)
    u_arr = np.maximum(np.asarray(unpadded_frames, dtype=np.float64), 1.0)
    return float(np.sum(u_arr * p_arr) / np.sum(u_arr))


def _compute_non_ascii_ratio(text: Optional[str]) -> float:
    """Compute fraction of non-whitespace characters outside 7-bit ASCII."""
    if not text:
        return 0.0
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if ord(c) > 127) / len(chars)


def _compute_ood_shrunk_audio_prob(p_audio: float, m_dist: float) -> Tuple[float, float]:
    """Shrink OOD audio scam probability toward 0.5 using Phase 5 Track A decay."""
    if m_dist <= PHASE5_OOD_SHRINKAGE_M0:
        d_eff = 1.0
    else:
        excess = float(m_dist) - PHASE5_OOD_SHRINKAGE_M0
        d_eff = float(math.exp(-(excess ** 2) / (2.0 * (PHASE5_OOD_SHRINKAGE_SIGMA ** 2))))
    p_eff = 0.5 + d_eff * (float(p_audio) - 0.5)
    return float(p_eff), float(d_eff)


def _evaluate_phase5_track_a_abstention(
    *,
    audio_available: bool,
    text_available: bool,
    is_valid_audio: bool,
    q_audio: float,
    snr_db: Optional[float],
    clipping_rate: Optional[float],
    m_dist: float,
    audio_mean_prob: Optional[float],
    text_mean_prob: Optional[float],
    transcript_words: Optional[int],
    non_ascii_ratio: float,
) -> Tuple[bool, Optional[str]]:
    """Evaluate Phase 5 Track A (phase5_ood_guard) abstention rules."""
    if not ABSTAIN_ENABLED:
        return False, None

    if not audio_available and not text_available:
        return True, "Neither acoustic recording nor conversational transcript was provided or available."

    phys_causes: List[str] = []
    if audio_available:
        if not is_valid_audio or q_audio < ABSTAIN_Q_AUDIO_CANONICAL_MIN:
            phys_causes.append(f"Quality Index {q_audio:.2f} < {ABSTAIN_Q_AUDIO_CANONICAL_MIN}")
        if clipping_rate is not None and clipping_rate > ABSTAIN_CLIPPING_RATE_MAX:
            phys_causes.append(f"waveform clipping ({clipping_rate*100:.1f}% > {ABSTAIN_CLIPPING_RATE_MAX*100:.0f}%)")
        if snr_db is not None and snr_db < ABSTAIN_SNR_DB_MIN and q_audio < PHASE5_AUDIO_LOW_QUALITY_SNR_Q_MIN:
            phys_causes.append(
                f"low SNR with degraded quality (SNR {snr_db:.1f} dB < {ABSTAIN_SNR_DB_MIN} dB, q_audio {q_audio:.2f} < {PHASE5_AUDIO_LOW_QUALITY_SNR_Q_MIN})"
            )

    audio_phys_bad = len(phys_causes) > 0
    audio_mod_ood = audio_available and ((m_dist > PHASE5_AUDIO_MOD_OOD_MAX) or audio_phys_bad)
    audio_sev_ood = audio_available and ((m_dist > PHASE5_AUDIO_SEV_OOD_MAX) or audio_phys_bad)

    words = int(transcript_words) if transcript_words is not None else 0
    text_conf = abs(text_mean_prob - 0.5) * 2.0 if text_mean_prob is not None else 0.0
    text_weak = (
        (not text_available)
        or (words < PHASE5_TEXT_WEAK_MIN_WORDS)
        or (text_conf < PHASE5_TEXT_WEAK_MIN_CONF)
        or (non_ascii_ratio > PHASE5_FOREIGN_NON_ASCII_MAX)
    )
    modality_conflict = (
        audio_available
        and text_available
        and (audio_mean_prob is not None)
        and (text_mean_prob is not None)
        and (abs(audio_mean_prob - text_mean_prob) > PHASE5_MODALITY_CONFLICT_MAX)
    )

    if audio_sev_ood:
        sev_detail = "; ".join(phys_causes) if phys_causes else f"Mahalanobis distance {m_dist:.2f} > {PHASE5_AUDIO_SEV_OOD_MAX}"
        return True, f"Track A OOD Guard Abstained: Severe acoustic degradation or OOD shift ({sev_detail})."

    if audio_mod_ood and (text_weak or modality_conflict):
        conflict_bits: List[str] = []
        if text_weak:
            conflict_bits.append("text unreliable (unavailable, brief < 12 words, conf < 0.70, or non-ASCII > 10%)")
        if modality_conflict and audio_mean_prob is not None and text_mean_prob is not None:
            conflict_bits.append(f"audio/text conflict |p_a - p_t|={abs(audio_mean_prob - text_mean_prob):.2f} > {PHASE5_MODALITY_CONFLICT_MAX}")
        return True, (
            f"Track A OOD Guard Abstained: Acoustic OOD shift (M_audio={m_dist:.2f} > {PHASE5_AUDIO_MOD_OOD_MAX}) "
            f"combined with {' and '.join(conflict_bits)}."
        )

    if not audio_available and text_available and (
        non_ascii_ratio > PHASE5_FOREIGN_NON_ASCII_MAX
        or (words < PHASE5_MIN_TEXT_WORDS_FUSION and text_conf < PHASE5_TEXT_WEAK_MIN_CONF)
    ):
        return True, (
            "Track A OOD Guard Abstained: Transcript lacks sufficient English conversational evidence "
            "(non-ASCII > 10% or < 3 words) and no audio recording was supplied."
        )

    return False, None


class InferenceService:
    """Coordinates end-to-end multimodal scam classification."""

    def analyze_call(
        self,
        audio_bytes: Optional[bytes] = None,
        file_extension: Optional[str] = None,
        transcript_text: Optional[str] = None,
        language: Optional[str] = None,
        use_asr: bool = True,
        transcript_source: Optional[str] = None,
        mode: str = "auto",  # 'auto', 'multimodal', 'audio_only', 'transcript_only'
        model_suite: Optional[str] = None,
    ) -> AnalysisResponse:
        """
        Execute inference pipeline according to specified or detected mode and model suite.
        """
        start_time = time.perf_counter()
        analysis_id = str(uuid.uuid4())
        warnings: List[str] = []
        errors: List[str] = []

        container = get_model_container()
        if model_suite:
            container.switch_suite(model_suite)

        if not container.is_ready():
            raise RuntimeError("One or more machine learning models are not initialized.")

        audio_svc = get_audio_service()
        text_svc = get_text_service()
        fusion_svc = get_fusion_service()
        asr_svc = get_asr_service()

        has_audio = audio_bytes is not None and len(audio_bytes) > 0
        has_transcript = transcript_text is not None and len(transcript_text.strip()) > 0

        # Validate inputs
        if not has_audio and not has_transcript:
            raise ValueError("Neither audio recording nor dialogue transcript was provided for analysis.")

        # Determine effective operational mode
        norm_mode = mode.lower().strip()
        if norm_mode == "audio_only":
            if not has_audio:
                raise ValueError("Mode A (Audio Only) requested, but no audio file was provided.")
            effective_mode = "audio_only"
        elif norm_mode == "transcript_only":
            if not has_transcript:
                raise ValueError("Mode B (Transcript Only) requested, but no transcript was provided.")
            effective_mode = "transcript_only"
        elif norm_mode == "multimodal":
            effective_mode = "multimodal"
        else:
            # Auto-detection
            if has_audio and (has_transcript or use_asr):
                effective_mode = "multimodal"
            elif has_audio:
                effective_mode = "audio_only"
            else:
                effective_mode = "transcript_only"

        # ---------------------------------------------------------------------
        # 1. Acoustic Branch Processing (Mode A and Mode C)
        # ---------------------------------------------------------------------
        audio_available = False
        total_duration = 0.0
        window_count = 0
        window_items: List[WindowPredictionItem] = []
        fold_audio_probs: List[float] = []
        audio_mean_prob: Optional[float] = None
        audio_embeddings: Optional[torch.Tensor] = None

        # Tri-Factor Audio Quality & OOD Telemetry
        is_valid_audio: bool = True
        q_audio: float = 1.0
        snr_db: Optional[float] = None
        spectral_flatness: Optional[float] = None
        clipping_rate: Optional[float] = None
        bandwidth_ratio: Optional[float] = None
        m_dist: float = 0.0
        d_audio: float = 1.0
        m_atten: float = 1.0
        resnet_mean_prob: Optional[float] = None

        if has_audio and effective_mode in ("audio_only", "multimodal"):
            try:
                apply_lp = container.suite not in ("baseline", "canonical", PHASE5_SUITE_NAME)
                window_tensors, window_metadata, total_duration = audio_svc.process_audio(
                    audio_bytes, file_extension or ".wav", apply_condition_b=apply_lp
                )
                window_count = len(window_tensors)
                if window_count == 0:
                    raise ValueError("Audio processing yielded 0 spectrogram windows.")

                # Extract physical audio quality features from decoded waveform
                if container.quality_estimator is not None:
                    try:
                        mono_16k, _ = audio_svc.decode_and_resample(audio_bytes, file_extension or ".wav")
                        q_res = container.quality_estimator.process_audio(mono_16k, sr=16000)
                        is_valid_audio = bool(q_res.get("is_valid_audio", True))
                        q_audio = float(q_res.get("q_audio", 1.0))
                        raw_f = q_res.get("raw_features", {})
                        snr_db = float(raw_f.get("estimated_snr_db", 0.0))
                        spectral_flatness = float(raw_f.get("spectral_flatness", 0.0))
                        clipping_rate = float(raw_f.get("clipping_rate", 0.0))
                        bandwidth_ratio = float(raw_f.get("hf_energy_ratio", 1.0))
                    except Exception as e_q:
                        logger.warning(f"Audio quality estimation error: {e_q}")

                stacked_windows = torch.stack(window_tensors, dim=0).to(container.device)
                unpadded_counts = [
                    int(m.get("unpadded_frames", TARGET_TIME_FRAMES))
                    for m in window_metadata
                ]
                bounds_list = [[0, u] for u in unpadded_counts]
                stacked_bounds = torch.tensor(bounds_list, dtype=torch.long, device=container.device)

                # AudioResNet18 baseline evaluation if loaded
                if container.audio_resnet_model is not None:
                    try:
                        with torch.inference_mode():
                            r_logits = container.audio_resnet_model(stacked_windows)
                            r_probs = F.softmax(r_logits, dim=-1)[:, 1].cpu().tolist()
                            if container.suite == PHASE5_SUITE_NAME:
                                resnet_mean_prob = _aggregate_window_probs_dur_weighted(r_probs, unpadded_counts)
                            else:
                                resnet_mean_prob = float(np.mean(r_probs))
                    except Exception as e_res:
                        logger.warning(f"ResNet18 inference error: {e_res}")

                # Strategy C: Run all 4 Audio CNN Fold Models
                if container.suite == "strategy_c" and len(container.strategy_c_audio_models) == 4:
                    all_fold_window_probs = []
                    with torch.inference_mode():
                        for fold_k in ("fold_1", "fold_2", "fold_3", "fold_4"):
                            a_model = container.strategy_c_audio_models[fold_k]
                            a_logits = a_model(stacked_windows, lengths=stacked_bounds)
                            w_probs = F.softmax(a_logits, dim=-1)[:, 1].cpu().tolist()
                            all_fold_window_probs.append(w_probs)
                            fold_audio_probs.append(float(np.mean(w_probs)))

                    # Window probabilities averaged across folds
                    avg_window_probs = np.mean(all_fold_window_probs, axis=0).tolist()
                    audio_mean_prob = float(np.mean(fold_audio_probs))

                    # Audio embedding from Fold 1 for Phase 3 backward compatibility
                    with torch.inference_mode():
                        audio_embeddings = container.strategy_c_audio_models["fold_1"].extract_features(
                            stacked_windows, lengths=stacked_bounds
                        )

                else:
                    # Single model (Canonical Six-Model Suite, Control or Historical Baseline)
                    if container.audio_model is None:
                        raise FileNotFoundError("Audio CNN model checkpoint not loaded.")
                    with torch.inference_mode():
                        # The canonical AudioScamCNN (models/audio/best_audio_cnn.pt) was trained
                        # with standard global average pooling (lengths=None). Passing active-length
                        # bounds invokes masked temporal pooling, which distorts activation scales
                        # and forces linear classifier logits into saturation.
                        cnn_lengths = stacked_bounds if container.suite == "control" else None
                        a_logits = container.audio_model(stacked_windows, lengths=cnn_lengths)
                        avg_window_probs = F.softmax(a_logits, dim=-1)[:, 1].cpu().tolist()
                        if container.suite == PHASE5_SUITE_NAME:
                            audio_mean_prob = _aggregate_window_probs_dur_weighted(avg_window_probs, unpadded_counts)
                        else:
                            audio_mean_prob = float(np.mean(avg_window_probs))
                        fold_audio_probs = [audio_mean_prob] * 4
                        audio_embeddings = container.audio_model.extract_features(
                            stacked_windows, lengths=cnn_lengths
                        )

                # Mahalanobis OOD Detection on 256-D audio embedding
                if container.ood_detector is not None and audio_embeddings is not None:
                    try:
                        emb_mean_np = audio_embeddings.mean(dim=0, keepdim=True).cpu().numpy().astype(np.float64)
                        m_dist = float(container.ood_detector.compute_distance(emb_mean_np)[0])
                        d_audio = float(container.ood_detector.compute_compatibility_score(emb_mean_np)[0])
                        m_atten = float(container.ood_detector.compute_attenuation_factor(emb_mean_np)[0])
                    except Exception as e_ood:
                        logger.warning(f"Mahalanobis OOD computation error: {e_ood}")

                audio_available = True

                # Populate Window Prediction items
                for meta, w_prob in zip(window_metadata, avg_window_probs):
                    w_class, w_tier = classify_scam_probability(w_prob)
                    window_items.append(
                        WindowPredictionItem(
                            window_index=meta["window_index"],
                            start_sec=meta["start_sec"],
                            end_sec=meta["end_sec"],
                            is_padded=meta["is_padded"],
                            audio_scam_prob=round(w_prob, 4),
                            audio_prediction="Scam" if w_prob >= DECISION_THRESHOLD else "Legitimate",
                            audio_classification=w_class,
                            risk_tier=w_tier,
                        )
                    )

            except Exception as e_audio:
                logger.warning(f"Audio processing failed: {e_audio}", exc_info=True)
                err_msg = f"Acoustic processing error: {str(e_audio)}"
                warnings.append(err_msg)
                audio_available = False
                if effective_mode == "audio_only":
                    raise ValueError(err_msg)

        # Build Audio ModalityResult
        if audio_available and audio_mean_prob is not None:
            a_pred = "Scam" if audio_mean_prob >= DECISION_THRESHOLD else "Legitimate"
            a_conf = max(audio_mean_prob, 1.0 - audio_mean_prob)
            a_class, a_tier = classify_scam_probability(audio_mean_prob)
            audio_res = ModalityResult(
                available=True,
                status="evaluated",
                prediction=a_pred,
                classification=a_class,
                risk_tier=a_tier,
                scam_probability=round(audio_mean_prob, 4),
                legitimate_probability=round(1.0 - audio_mean_prob, 4),
                confidence=round(a_conf, 4),
                is_primary=False,
                model_family="Acoustic CNN",
                notes=f"Acoustic 2D CNN model evaluated on log-Mel spectrogram representations across {window_count} window(s).",
            )
        else:
            status_str = "checkpoint_missing" if (container.suite != "strategy_c" and container.audio_model is None) else "failed"
            audio_res = ModalityResult(
                available=False,
                status=status_str,
                notes="Acoustic analysis was not performed or failed." if effective_mode != "transcript_only" else "Audio recording not supplied for acoustic analysis.",
            )

        # Build ResNet-18 Baseline ModalityResult
        if audio_available and resnet_mean_prob is not None:
            r_pred = "Scam" if resnet_mean_prob >= DECISION_THRESHOLD else "Legitimate"
            r_conf = max(resnet_mean_prob, 1.0 - resnet_mean_prob)
            r_class, r_tier = classify_scam_probability(resnet_mean_prob)
            resnet_res = ModalityResult(
                available=True,
                status="evaluated",
                prediction=r_pred,
                classification=r_class,
                risk_tier=r_tier,
                scam_probability=round(resnet_mean_prob, 4),
                legitimate_probability=round(1.0 - resnet_mean_prob, 4),
                confidence=round(r_conf, 4),
                is_primary=False,
                model_family="Acoustic CNN Baseline",
                notes=f"Standard ResNet-18 baseline evaluated on log-Mel spectrogram representations across {window_count} window(s).",
            )
        else:
            resnet_res = ModalityResult(
                available=False,
                status="not_included" if container.audio_resnet_model is None else "failed",
                notes="ResNet-18 acoustic baseline not evaluated or audio not provided.",
            )

        # ---------------------------------------------------------------------
        # 2. Transcript Branch Processing (Mode B and Mode C)
        # ---------------------------------------------------------------------
        effective_transcript: Optional[str] = None
        effective_source: Optional[str] = None
        asr_transcript_text: Optional[str] = None
        asr_detected_lang: Optional[str] = None
        asr_lang_prob: Optional[float] = None
        text_available = False
        text_mean_prob: Optional[float] = None
        fold_text_probs: List[float] = []
        text_emb: Optional[torch.Tensor] = None
        transcript_words: Optional[int] = None

        if effective_mode != "audio_only":
            if has_transcript:
                effective_transcript = transcript_text.strip()
                effective_source = transcript_source or "user_supplied"
            elif has_audio and use_asr:
                try:
                    asr_res = asr_svc.transcribe(
                        audio_input=audio_bytes,
                        file_extension=file_extension or ".wav",
                        language=language,
                    )
                    asr_detected_lang = asr_res.detected_language
                    asr_lang_prob = asr_res.language_probability

                    if not asr_res.is_empty and asr_res.transcript:
                        effective_transcript = asr_res.transcript
                        effective_source = "asr_auto"
                        asr_transcript_text = asr_res.transcript
                    else:
                        if asr_res.warning:
                            warnings.append(asr_res.warning)
                except Exception as e_asr:
                    logger.warning(f"Whisper ASR error: {e_asr}")
                    warnings.append(f"Automatic speech recognition error: {str(e_asr)}")

            # Evaluate DistilBERT if transcript available
            if effective_transcript:
                text_tokenized = text_svc.tokenize_transcript(effective_transcript)
                if text_tokenized is not None:
                    t_ids = text_tokenized["input_ids"].to(container.device)
                    t_mask = text_tokenized["attention_mask"].to(container.device)
                    transcript_words = text_tokenized["word_count"]

                    # Strategy C: Run all 4 DistilBERT Fold Models
                    if container.suite == "strategy_c" and len(container.strategy_c_text_models) == 4:
                        with torch.inference_mode():
                            for fold_k in ("fold_1", "fold_2", "fold_3", "fold_4"):
                                t_model = container.strategy_c_text_models[fold_k]
                                t_logits = t_model(t_ids, t_mask)["logits"]
                                prob = float(F.softmax(t_logits, dim=-1)[0, 1].item())
                                fold_text_probs.append(prob)

                        text_mean_prob = float(np.mean(fold_text_probs))

                        with torch.inference_mode():
                            text_emb = container.strategy_c_text_models["fold_1"].extract_features(t_ids, t_mask)

                    else:
                        if container.text_model is None:
                            raise FileNotFoundError("DistilBERT model checkpoint not loaded.")
                        with torch.inference_mode():
                            t_logits = container.text_model(t_ids, t_mask)["logits"]
                            text_mean_prob = float(F.softmax(t_logits, dim=-1)[0, 1].item())
                            fold_text_probs = [text_mean_prob] * 4
                            text_emb = container.text_model.extract_features(t_ids, t_mask)

                    text_available = True

        # Build Text ModalityResult
        if text_available and text_mean_prob is not None:
            t_pred = "Scam" if text_mean_prob >= DECISION_THRESHOLD else "Legitimate"
            t_conf = max(text_mean_prob, 1.0 - text_mean_prob)
            t_class, t_tier = classify_scam_probability(text_mean_prob)

            if effective_source == "asr_auto":
                text_notes = (
                    f"DistilBERT language model evaluated on auto-transcribed speech dialogue ({transcript_words} words, "
                    f"detected language: {asr_detected_lang or 'auto'})."
                )
            else:
                text_notes = f"DistilBERT language model evaluated on conversational dialogue ({transcript_words} words)."

            text_res = ModalityResult(
                available=True,
                status="evaluated",
                prediction=t_pred,
                classification=t_class,
                risk_tier=t_tier,
                scam_probability=round(text_mean_prob, 4),
                legitimate_probability=round(1.0 - text_mean_prob, 4),
                confidence=round(t_conf, 4),
                is_primary=False,
                model_family="Transformer Text",
                notes=text_notes,
            )
        else:
            status_str = "checkpoint_missing" if (container.suite != "strategy_c" and container.text_model is None) else "failed"
            text_res = ModalityResult(
                available=False,
                status=status_str,
                notes="Dialogue transcript not supplied or provided (empty)." if effective_mode != "audio_only" else "Dialogue transcript not supplied for text analysis.",
            )

        # ---------------------------------------------------------------------
        # 3. Fallback Handling and Multimodal Fusion
        # ---------------------------------------------------------------------
        fallback_occurred = False
        fallback_reason: Optional[str] = None

        if effective_mode == "multimodal":
            if audio_available and not text_available:
                fallback_occurred = True
                fallback_reason = "Dialogue transcript missing or unintelligible. Gracefully invoked single-modality fallback to Audio CNN."
                warnings.append(fallback_reason)
            elif text_available and not audio_available:
                fallback_occurred = True
                fallback_reason = "Audio recording missing or corrupted. Gracefully invoked single-modality fallback to DistilBERT classifier."
                warnings.append(fallback_reason)
            elif not audio_available and not text_available:
                raise ValueError("Both audio and text modalities failed processing in multimodal mode.")

        # ---------------------------------------------------------------------
        # 3b. Comparison Fusion Models: Confidence-Aware Late Fusion and Embedding Fusion MLP
        # ---------------------------------------------------------------------
        # Evaluate historical models whenever both modalities are present
        if not (audio_available and text_available):
            miss_msg = "Requires both audio and transcript inputs to evaluate."
            emb_res = ModalityResult(available=False, status="failed", notes=miss_msg)
            late_res = ModalityResult(available=False, status="failed", notes=miss_msg)
        elif container.embedding_model is None and container.late_model is None:
            emb_res = ModalityResult(available=False, status="checkpoint_missing", notes="Embedding Fusion checkpoint not found on disk.")
            late_res = ModalityResult(available=False, status="checkpoint_missing", notes="Late Fusion checkpoint not found on disk.")
        else:
            # Extract features for comparison fusion models using their original pipelines
            try:
                # 1. Audio features (native wideband 16 kHz log-mel representation)
                if container.p9_audio_model is not None and has_audio:
                    p9_windows, p9_meta, _ = audio_svc.process_audio(audio_bytes, file_extension or ".wav", apply_condition_b=False)
                    p9_stacked = torch.stack(p9_windows, dim=0).to(container.device)
                    p9_bounds = torch.tensor([[0, int(m.get("unpadded_frames", TARGET_TIME_FRAMES))] for m in p9_meta], dtype=torch.long, device=container.device)
                    with torch.inference_mode():
                        p9_a_logits = container.p9_audio_model(p9_stacked, lengths=p9_bounds)
                        p9_w_probs = F.softmax(p9_a_logits, dim=-1)[:, 1].cpu().tolist()
                        p9_audio_window_probs = p9_w_probs
                        p9_audio_mean_prob = float(np.mean(p9_w_probs))
                        p9_audio_feats = container.p9_audio_model.extract_features(p9_stacked, lengths=p9_bounds)
                else:
                    p9_audio_window_probs = avg_window_probs
                    p9_audio_mean_prob = audio_mean_prob
                    p9_audio_feats = audio_embeddings

                # 2. Text features (DistilBERT robust contextual representation)
                if container.p9_text_model is not None and effective_transcript:
                    p9_t_inputs = container.tokenizer(effective_transcript, truncation=True, max_length=128, padding="max_length", return_tensors="pt")
                    p9_t_ids = p9_t_inputs["input_ids"].to(container.device)
                    p9_t_mask = p9_t_inputs["attention_mask"].to(container.device)
                    with torch.inference_mode():
                        p9_t_logits = container.p9_text_model(p9_t_ids, p9_t_mask)["logits"]
                        p9_text_mean_prob = float(F.softmax(p9_t_logits, dim=-1)[0, 1].item())
                        p9_text_feats = container.p9_text_model.extract_features(p9_t_ids, p9_t_mask)
                else:
                    p9_text_mean_prob = text_mean_prob
                    p9_text_feats = text_emb

                # 3. Evaluate Embedding Fusion MLP
                if container.embedding_model is not None and p9_audio_feats is not None and p9_text_feats is not None:
                    emb_window_probs = fusion_svc.run_embedding_fusion(p9_audio_feats, p9_text_feats)
                    if emb_window_probs:
                        e_mean = float(np.mean(emb_window_probs))
                        e_pred = "Scam" if e_mean >= DECISION_THRESHOLD else "Legitimate"
                        e_class, e_tier = classify_scam_probability(e_mean)
                        emb_res = ModalityResult(
                            available=True,
                            status="evaluated",
                            prediction=e_pred,
                            classification=e_class,
                            risk_tier=e_tier,
                            scam_probability=round(e_mean, 4),
                            confidence=round(max(e_mean, 1.0 - e_mean), 4),
                            notes="Joint intermediate representation classifier evaluating 1,024-dimensional multimodal features.",
                        )
                    else:
                        emb_res = ModalityResult(available=False, status="failed", notes="Embedding fusion forward pass failed.")
                else:
                    emb_res = ModalityResult(available=False, status="checkpoint_missing" if container.embedding_model is None else "failed", notes="Embedding fusion unavailable.")

                # 4. Evaluate Confidence-Aware Late Fusion
                if container.late_model is not None and p9_audio_window_probs and p9_text_mean_prob is not None:
                    late_window_probs = fusion_svc.run_late_fusion(p9_audio_window_probs, p9_text_mean_prob)
                    if late_window_probs:
                        l_mean = float(np.mean(late_window_probs))
                        l_pred = "Scam" if l_mean >= DECISION_THRESHOLD else "Legitimate"
                        l_class, l_tier = classify_scam_probability(l_mean)
                        late_res = ModalityResult(
                            available=True,
                            status="evaluated",
                            prediction=l_pred,
                            classification=l_class,
                            risk_tier=l_tier,
                            scam_probability=round(l_mean, 4),
                            confidence=round(max(l_mean, 1.0 - l_mean), 4),
                            notes="Decision-level meta-classifier evaluating calibrated acoustic and textual confidence.",
                        )
                    else:
                        late_res = ModalityResult(available=False, status="failed", notes="Late fusion forward pass failed.")
                else:
                    late_res = ModalityResult(available=False, status="checkpoint_missing" if container.late_model is None else "failed", notes="Late fusion unavailable.")

            except Exception as e_comp:
                logger.warning(f"Error evaluating comparison fusion models: {e_comp}")
                emb_res = ModalityResult(available=False, status="failed", notes=f"Embedding fusion error: {e_comp}")
                late_res = ModalityResult(available=False, status="failed", notes=f"Late fusion error: {e_comp}")

        # ---------------------------------------------------------------------
        # 4. Adaptive Reliability Fusion Execution
        # ---------------------------------------------------------------------
        non_ascii_ratio = _compute_non_ascii_ratio(effective_transcript)
        text_valid_for_fusion = text_available
        audio_prob_for_fusion = audio_mean_prob if audio_available and audio_mean_prob is not None else 0.5
        ood_shrinkage_factor = 1.0
        text_masked_for_fusion = False

        if container.suite == PHASE5_SUITE_NAME:
            if audio_available and audio_mean_prob is not None:
                audio_prob_for_fusion, ood_shrinkage_factor = _compute_ood_shrunk_audio_prob(
                    audio_mean_prob, m_dist
                )
            if text_available and (
                non_ascii_ratio > PHASE5_FOREIGN_NON_ASCII_MAX
                or (transcript_words is not None and transcript_words < PHASE5_MIN_TEXT_WORDS_FUSION)
            ):
                text_valid_for_fusion = False
                text_masked_for_fusion = True
                warnings.append(
                    f"Track A ({PHASE5_SUITE_NAME}): Transcript masked from fusion "
                    f"(non-ASCII ratio {non_ascii_ratio:.2f}, words={transcript_words})."
                )

        adaptive_out = fusion_svc.run_adaptive_fusion(
            audio_mean_prob=audio_prob_for_fusion,
            text_prob=text_mean_prob if text_valid_for_fusion else 0.5,
            duration_seconds=total_duration,
            word_count=transcript_words if text_valid_for_fusion else 0,
            is_text_valid=text_valid_for_fusion,
            is_audio_valid=audio_available,
            fold_audio_probs=fold_audio_probs if len(fold_audio_probs) == 4 else None,
            fold_text_probs=fold_text_probs if len(fold_text_probs) == 4 else None,
        )
        adaptive_prob, adaptive_wa, adaptive_wt = adaptive_out[0], adaptive_out[1], adaptive_out[2]
        f_fus_probs = getattr(adaptive_out, "fold_fusion_probs", [adaptive_prob])
        f_weights_a = getattr(adaptive_out, "fold_weights_audio", [adaptive_wa])
        f_weights_t = getattr(adaptive_out, "fold_weights_text", [adaptive_wt])

        modality_disagreement = (
            round(abs(audio_mean_prob - text_mean_prob), 4)
            if (audio_available and text_available and audio_mean_prob is not None and text_mean_prob is not None)
            else None
        )

        # Assemble Adaptive Fusion ModalityResult
        ad_pred = "Scam" if adaptive_prob >= DECISION_THRESHOLD else "Legitimate"
        ad_conf = max(adaptive_prob, 1.0 - adaptive_prob)
        ad_class, ad_tier = classify_scam_probability(adaptive_prob)

        if fallback_occurred:
            notes_str = (
                f"Original Adaptive Reliability Fusion ({'Acoustic' if audio_available else 'Lexical'} Fallback Mode): "
                f"Audio influence: {adaptive_wa*100:.1f}%, Text influence: {adaptive_wt*100:.1f}%."
            )
        elif effective_mode == "audio_only":
            notes_str = f"Acoustic 2D CNN evaluation (Audio influence: {adaptive_wa*100:.1f}%)."
        elif effective_mode == "transcript_only":
            notes_str = f"DistilBERT lexical evaluation (Text influence: {adaptive_wt*100:.1f}%)."
        else:
            notes_str = (
                f"Original Adaptive Reliability Fusion (Proposed Fusion Model): "
                f"Audio influence: {adaptive_wa*100:.1f}%, Text influence: {adaptive_wt*100:.1f}%."
            )

        if container.suite == PHASE5_SUITE_NAME:
            guard_tags: List[str] = []
            if window_count > 1:
                guard_tags.append("dur-weighted windows")
            if ood_shrinkage_factor < 1.0:
                guard_tags.append(f"OOD shrinkage d_eff={ood_shrinkage_factor:.3f}")
            if text_masked_for_fusion:
                guard_tags.append("foreign/short transcript masked")
            if guard_tags:
                notes_str = f"{notes_str} [Track A phase5_ood_guard: {', '.join(guard_tags)}]"

        adaptive_status = "checkpoint_missing" if (container.suite != "strategy_c" and container.adaptive_model is None) else "evaluated"
        adaptive_res = ModalityResult(
            available=(adaptive_status == "evaluated"),
            status=adaptive_status,
            prediction=ad_pred if adaptive_status == "evaluated" else None,
            classification=ad_class if adaptive_status == "evaluated" else None,
            risk_tier=ad_tier if adaptive_status == "evaluated" else None,
            scam_probability=round(adaptive_prob, 4) if adaptive_status == "evaluated" else None,
            legitimate_probability=round(1.0 - adaptive_prob, 4) if adaptive_status == "evaluated" else None,
            confidence=round(ad_conf, 4) if adaptive_status == "evaluated" else None,
            is_primary=True,
            model_family="Adaptive Gating (Proposed)",
            notes=notes_str,
        )

        # ---------------------------------------------------------------------
        # 4b. Tri-Factor Adaptive Reliability Fusion (TF-ARF) & Abstention Layer
        # ---------------------------------------------------------------------
        tf_arf_res: Optional[ModalityResult] = None
        tf_prob = 0.5
        tf_wa = 0.5
        tf_wt = 0.5
        tf_audio_rel = 0.0
        tf_text_rel = 0.0
        is_abstain = False
        abstain_reason: Optional[str] = None

        if container.suite == "canonical":
            is_abstain, abstain_reason = _evaluate_canonical_abstention(
                audio_available=audio_available,
                text_available=text_available,
                is_valid_audio=is_valid_audio,
                q_audio=q_audio,
                snr_db=snr_db,
                spectral_flatness=spectral_flatness,
                clipping_rate=clipping_rate,
                d_audio=d_audio,
                m_dist=m_dist,
                transcript_words=transcript_words,
                text_mean_prob=text_mean_prob,
            )
        elif container.suite == PHASE5_SUITE_NAME:
            is_abstain, abstain_reason = _evaluate_phase5_track_a_abstention(
                audio_available=audio_available,
                text_available=text_available,
                is_valid_audio=is_valid_audio,
                q_audio=q_audio,
                snr_db=snr_db,
                clipping_rate=clipping_rate,
                m_dist=m_dist,
                audio_mean_prob=audio_mean_prob,
                text_mean_prob=text_mean_prob,
                transcript_words=transcript_words,
                non_ascii_ratio=non_ascii_ratio,
            )

        if container.suite in ("canonical", PHASE5_SUITE_NAME) and is_abstain:
            adaptive_res = ModalityResult(
                available=True,
                status="abstained",
                prediction="ABSTAIN",
                classification=ABSTAIN_LABEL,
                risk_tier="abstain",
                scam_probability=None,
                legitimate_probability=None,
                confidence=None,
                is_primary=True,
                model_family="Adaptive Gating (Proposed)",
                notes=f"Decision Layer Abstained: {abstain_reason}",
            )

        if container.suite == "tf_arf" and container.tf_arf_model is not None:
            tf_result = fusion_svc.run_trifactor_adaptive_fusion(
                audio_prob=audio_mean_prob if audio_available else 0.5,
                text_prob=text_mean_prob if text_available else 0.5,
                duration_seconds=total_duration if audio_available else 0.0,
                word_count=transcript_words if text_available else 0,
                q_audio=q_audio,
                d_audio=d_audio,
                m_distance=m_dist,
                m_atten=m_atten,
                is_audio_valid=audio_available,
                is_text_valid=text_available,
            )
            tf_prob = tf_result["scam_prob"]
            tf_wa = tf_result["gate_weight_audio"]
            tf_wt = tf_result["gate_weight_text"]
            tf_audio_rel = tf_result["audio_reliability"]
            tf_text_rel = tf_result["text_reliability"]

            if ABSTAIN_ENABLED:
                if not audio_available and not text_available:
                    is_abstain = True
                    abstain_reason = "Neither acoustic recording nor conversational transcript was provided or available."
                elif audio_available and not text_available and q_audio < ABSTAIN_Q_AUDIO_MIN:
                    is_abstain = True
                    abstain_reason = (
                        f"Acoustic audio signal is physically corrupted (Quality Index: {q_audio:.2f} < {ABSTAIN_Q_AUDIO_MIN}) "
                        f"and no dialogue transcript was available."
                    )
                elif text_available and not audio_available and (
                    (transcript_words is not None and transcript_words < ABSTAIN_MIN_WORDS)
                    and (text_mean_prob is not None and abs(text_mean_prob - 0.5) * 2.0 < ABSTAIN_TEXT_CONF_MIN)
                ):
                    is_abstain = True
                    abstain_reason = (
                        f"Dialogue transcript is too brief ({transcript_words} words) with indeterminate confidence, "
                        f"and no audio recording was supplied."
                    )
                elif audio_available and text_available and (
                    (q_audio < ABSTAIN_DUAL_DEGRADED_Q_AUDIO or d_audio < 0.05)
                    and (transcript_words is not None and transcript_words < ABSTAIN_DUAL_DEGRADED_WORDS)
                    and (text_mean_prob is not None and abs(text_mean_prob - 0.5) * 2.0 < ABSTAIN_TEXT_CONF_MIN)
                ):
                    is_abstain = True
                    abstain_reason = (
                        f"Dual-modality severe degradation: Acoustic audio is degraded (Quality: {q_audio:.2f}) "
                        f"and dialogue transcript lacks sufficient discriminatory context ({transcript_words} words)."
                    )

            if is_abstain:
                tf_pred = "ABSTAIN"
                tf_class = ABSTAIN_LABEL
                tf_tier = "abstain"
                tf_status = "abstained"
                tf_notes = f"Decision Layer Abstained: {abstain_reason}"
            else:
                tf_pred = "Scam" if tf_prob >= DECISION_THRESHOLD else "Legitimate"
                tf_class, tf_tier = classify_scam_probability(tf_prob)
                tf_status = "evaluated"
                tf_notes = (
                    f"Tri-Factor Adaptive Reliability Fusion (PRIMARY): "
                    f"Audio routing: {tf_wa*100:.1f}%, Text routing: {tf_wt*100:.1f}%, "
                    f"Audio Quality: {q_audio:.2f}, OOD Dist: {m_dist:.2f}."
                )

            tf_arf_res = ModalityResult(
                available=True,
                status=tf_status,
                prediction=tf_pred,
                classification=tf_class,
                risk_tier=tf_tier,
                scam_probability=round(tf_prob, 4) if not is_abstain else None,
                legitimate_probability=round(1.0 - tf_prob, 4) if not is_abstain else None,
                confidence=round(max(tf_prob, 1.0 - tf_prob), 4) if not is_abstain else None,
                is_primary=True,
                model_family="Tri-Factor Adaptive Gating",
                notes=tf_notes,
            )

        # Consensus Evaluation
        if is_abstain:
            consensus_status = "abstain"
            consensus_message = (
                f"Analysis Abstained: Insufficient acoustic and lexical evidence to produce a reliable fraud determination. "
                f"{abstain_reason}"
            )
            overall_class = ABSTAIN_LABEL
            overall_tier = "abstain"
        else:
            consensus_status, consensus_message = evaluate_modality_consensus(
                audio_prob=audio_mean_prob if audio_available else None,
                text_prob=text_mean_prob if text_available else None,
                audio_available=audio_available,
                text_available=text_available,
            )
            if container.suite == "tf_arf" and tf_arf_res is not None:
                overall_class = tf_class
                overall_tier = tf_tier
            else:
                overall_class = ad_class
                overall_tier = ad_tier

        # Build Multi-Model Live Comparison List
        if container.suite == "tf_arf" and tf_arf_res is not None:
            model_comparison = [
                {
                    "name": "Tri-Factor Adaptive Reliability Fusion (TF-ARF)",
                    "key": "tf_arf",
                    "is_primary": True,
                    "model_family": "Adaptive Gating",
                    "predicted_class": tf_arf_res.prediction,
                    "classification": tf_arf_res.classification,
                    "scam_probability": tf_arf_res.scam_probability,
                    "legitimate_probability": tf_arf_res.legitimate_probability,
                    "confidence": tf_arf_res.confidence,
                    "status": tf_arf_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "gate_weight_audio": round(tf_wa, 4),
                    "gate_weight_text": round(tf_wt, 4),
                    "audio_reliability": round(tf_audio_rel, 4),
                    "text_reliability": round(tf_text_rel, 4),
                    "q_audio": round(q_audio, 4),
                    "d_audio": round(d_audio, 4),
                    "mahalanobis_distance": round(m_dist, 4),
                    "snr_db": round(snr_db, 2) if snr_db is not None else None,
                    "clipping_rate": round(clipping_rate, 4) if clipping_rate is not None else None,
                    "bandwidth_ratio": round(bandwidth_ratio, 4) if bandwidth_ratio is not None else None,
                    "notes": tf_arf_res.notes,
                },
                {
                    "name": "Adaptive Reliability Fusion (Phase 7 12-D)",
                    "key": "adaptive_fusion",
                    "is_primary": False,
                    "model_family": "Adaptive Gating",
                    "predicted_class": adaptive_res.prediction,
                    "classification": adaptive_res.classification,
                    "scam_probability": adaptive_res.scam_probability,
                    "legitimate_probability": round(1.0 - adaptive_res.scam_probability, 4) if adaptive_res.scam_probability is not None else None,
                    "confidence": adaptive_res.confidence,
                    "status": adaptive_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "gate_weight_audio": round(adaptive_wa, 4),
                    "gate_weight_text": round(adaptive_wt, 4),
                    "notes": adaptive_res.notes,
                },
                {
                    "name": "AudioScamCNN (Custom 4-Block 2D CNN)",
                    "key": "audio_cnn",
                    "is_primary": False,
                    "model_family": "Acoustic CNN",
                    "predicted_class": audio_res.prediction,
                    "classification": audio_res.classification,
                    "scam_probability": audio_res.scam_probability,
                    "legitimate_probability": round(1.0 - audio_res.scam_probability, 4) if audio_res.scam_probability is not None else None,
                    "confidence": audio_res.confidence,
                    "status": audio_res.status,
                    "input_type": "AUDIO",
                    "notes": audio_res.notes,
                },
                {
                    "name": "AudioResNet18 (ResNet-18 Audio Baseline)",
                    "key": "audio_resnet",
                    "is_primary": False,
                    "model_family": "Acoustic CNN Baseline",
                    "predicted_class": resnet_res.prediction,
                    "classification": resnet_res.classification,
                    "scam_probability": resnet_res.scam_probability,
                    "legitimate_probability": resnet_res.legitimate_probability,
                    "confidence": resnet_res.confidence,
                    "status": resnet_res.status,
                    "input_type": "AUDIO",
                    "notes": resnet_res.notes,
                },
                {
                    "name": "DistilBERT Sequence Classifier",
                    "key": "distilbert_text",
                    "is_primary": False,
                    "model_family": "Transformer Text",
                    "predicted_class": text_res.prediction,
                    "classification": text_res.classification,
                    "scam_probability": text_res.scam_probability,
                    "legitimate_probability": text_res.legitimate_probability,
                    "confidence": text_res.confidence,
                    "status": text_res.status,
                    "input_type": "TRANSCRIPT",
                    "notes": text_res.notes,
                },
                {
                    "name": "Confidence-Aware Late Fusion",
                    "key": "late_fusion",
                    "is_primary": False,
                    "model_family": "Decision-Level Fusion",
                    "predicted_class": late_res.prediction,
                    "classification": late_res.classification,
                    "scam_probability": late_res.scam_probability,
                    "legitimate_probability": round(1.0 - late_res.scam_probability, 4) if late_res.scam_probability is not None else None,
                    "confidence": late_res.confidence,
                    "status": late_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "notes": late_res.notes,
                },
                {
                    "name": "Embedding Fusion MLP",
                    "key": "embedding_fusion",
                    "is_primary": False,
                    "model_family": "Intermediate Representation Fusion",
                    "predicted_class": emb_res.prediction,
                    "classification": emb_res.classification,
                    "scam_probability": emb_res.scam_probability,
                    "legitimate_probability": round(1.0 - emb_res.scam_probability, 4) if emb_res.scam_probability is not None else None,
                    "confidence": emb_res.confidence,
                    "status": emb_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "notes": emb_res.notes,
                },
            ]
        else:
            # Six Original Models Suite (Original Adaptive Reliability Fusion + 5 Models)
            model_comparison = [
                {
                    "name": "Original Adaptive Reliability Fusion (12-D)",
                    "key": "adaptive_fusion",
                    "is_primary": True,
                    "highlight_label": "PROPOSED FUSION MODEL",
                    "model_family": "Adaptive Gating (Proposed)",
                    "predicted_class": adaptive_res.prediction,
                    "classification": adaptive_res.classification,
                    "scam_probability": adaptive_res.scam_probability,
                    "legitimate_probability": round(1.0 - adaptive_res.scam_probability, 4) if adaptive_res.scam_probability is not None else None,
                    "confidence": adaptive_res.confidence,
                    "status": adaptive_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "gate_weight_audio": round(adaptive_wa, 4),
                    "gate_weight_text": round(adaptive_wt, 4),
                    "notes": adaptive_res.notes,
                },
                {
                    "name": "AudioResNet18 (Existing CNN Baseline)",
                    "key": "audio_resnet",
                    "is_primary": False,
                    "highlight_label": "EXISTING CNN BASELINE",
                    "model_family": "Acoustic CNN Baseline",
                    "predicted_class": resnet_res.prediction,
                    "classification": resnet_res.classification,
                    "scam_probability": resnet_res.scam_probability,
                    "legitimate_probability": resnet_res.legitimate_probability,
                    "confidence": resnet_res.confidence,
                    "status": resnet_res.status,
                    "input_type": "AUDIO",
                    "notes": resnet_res.notes,
                },
                {
                    "name": "AudioScamCNN (Custom 4-Block 2D CNN)",
                    "key": "audio_cnn",
                    "is_primary": False,
                    "model_family": "Acoustic CNN",
                    "predicted_class": audio_res.prediction,
                    "classification": audio_res.classification,
                    "scam_probability": audio_res.scam_probability,
                    "legitimate_probability": round(1.0 - audio_res.scam_probability, 4) if audio_res.scam_probability is not None else None,
                    "confidence": audio_res.confidence,
                    "status": audio_res.status,
                    "input_type": "AUDIO",
                    "notes": audio_res.notes,
                },
                {
                    "name": "DistilBERT Sequence Classifier",
                    "key": "distilbert_text",
                    "is_primary": False,
                    "model_family": "Transformer Text",
                    "predicted_class": text_res.prediction,
                    "classification": text_res.classification,
                    "scam_probability": text_res.scam_probability,
                    "legitimate_probability": text_res.legitimate_probability,
                    "confidence": text_res.confidence,
                    "status": text_res.status,
                    "input_type": "TRANSCRIPT",
                    "notes": text_res.notes,
                },
                {
                    "name": "Confidence-Aware Late Fusion",
                    "key": "late_fusion",
                    "is_primary": False,
                    "model_family": "Decision-Level Fusion",
                    "predicted_class": late_res.prediction,
                    "classification": late_res.classification,
                    "scam_probability": late_res.scam_probability,
                    "legitimate_probability": round(1.0 - late_res.scam_probability, 4) if late_res.scam_probability is not None else None,
                    "confidence": late_res.confidence,
                    "status": late_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "notes": late_res.notes,
                },
                {
                    "name": "Embedding Fusion Network",
                    "key": "embedding_fusion",
                    "is_primary": False,
                    "model_family": "Intermediate Representation Fusion",
                    "predicted_class": emb_res.prediction,
                    "classification": emb_res.classification,
                    "scam_probability": emb_res.scam_probability,
                    "legitimate_probability": round(1.0 - emb_res.scam_probability, 4) if emb_res.scam_probability is not None else None,
                    "confidence": emb_res.confidence,
                    "status": emb_res.status,
                    "input_type": "AUDIO + TRANSCRIPT",
                    "notes": emb_res.notes,
                },
            ]
        duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        # Ensemble breakdown details
        ensemble_details = None
        if container.suite == "strategy_c" and len(f_fus_probs) == 4:
            ensemble_details = {
                "fold_audio_probs": [round(p, 4) for p in fold_audio_probs] if len(fold_audio_probs) == 4 else None,
                "fold_text_probs": [round(p, 4) for p in fold_text_probs] if len(fold_text_probs) == 4 else None,
                "fold_fusion_probs": [round(p, 4) for p in f_fus_probs],
                "fold_weights_audio": [round(w, 4) for w in f_weights_a],
                "fold_weights_text": [round(w, 4) for w in f_weights_t],
            }

        return AnalysisResponse(
            analysis_id=analysis_id,
            processing_status="success",
            inference_mode=effective_mode,
            model_suite=container.suite,
            audio_duration_seconds=round(total_duration, 2),
            window_count=window_count,
            transcript_provided=text_available,
            transcript_word_count=transcript_words,
            tf_arf=tf_arf_res,
            audio_cnn=audio_res,
            audio_resnet=resnet_res,
            distilbert_text=text_res,
            embedding_fusion=emb_res,
            late_fusion=late_res,
            adaptive_fusion=adaptive_res,
            adaptive_weight_audio=round(adaptive_wa, 4),
            adaptive_weight_text=round(adaptive_wt, 4),
            tf_arf_weight_audio=round(tf_wa, 4) if (container.suite == "tf_arf" and tf_arf_res is not None) else None,
            tf_arf_weight_text=round(tf_wt, 4) if (container.suite == "tf_arf" and tf_arf_res is not None) else None,
            audio_reliability=round(tf_audio_rel, 4) if (container.suite == "tf_arf" and tf_arf_res is not None) else None,
            text_reliability=round(tf_text_rel, 4) if (container.suite == "tf_arf" and tf_arf_res is not None) else None,
            q_audio=round(q_audio, 4) if (container.suite in ("tf_arf", "canonical", PHASE5_SUITE_NAME) and container.quality_estimator is not None and audio_available) else None,
            d_audio=round(d_audio, 4) if (container.suite in ("tf_arf", "canonical", PHASE5_SUITE_NAME) and container.ood_detector is not None and audio_available) else None,
            mahalanobis_distance=round(m_dist, 4) if (container.suite in ("tf_arf", "canonical", PHASE5_SUITE_NAME) and container.ood_detector is not None and audio_available) else None,
            snr_db=round(snr_db, 2) if (container.suite in ("tf_arf", "canonical", PHASE5_SUITE_NAME) and snr_db is not None) else None,
            clipping_rate=round(clipping_rate, 4) if (container.suite in ("tf_arf", "canonical", PHASE5_SUITE_NAME) and clipping_rate is not None) else None,
            bandwidth_ratio=round(bandwidth_ratio, 4) if (container.suite in ("tf_arf", "canonical", PHASE5_SUITE_NAME) and bandwidth_ratio is not None) else None,
            is_abstain=is_abstain,
            abstain_reason=abstain_reason,
            model_comparison=model_comparison,
            modality_disagreement=modality_disagreement,
            window_predictions=window_items,
            processing_time_ms=duration_ms,
            overall_classification=overall_class,
            overall_risk_tier=overall_tier,
            consensus_status=consensus_status,
            consensus_message=consensus_message,
            asr_transcript=asr_transcript_text,
            asr_detected_language=asr_detected_lang,
            asr_language_probability=asr_lang_prob,
            transcript_source=effective_source,
            fallback_occurred=fallback_occurred,
            fallback_reason=fallback_reason,
            ensemble_details=ensemble_details,
            warnings=warnings,
            errors=errors,
        )


_inference_service = InferenceService()


def get_inference_service() -> InferenceService:
    return _inference_service
