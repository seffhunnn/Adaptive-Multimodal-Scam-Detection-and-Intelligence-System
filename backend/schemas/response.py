"""
Pydantic Response Schemas for API Endpoints.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """System health check response schema."""
    api_status: str = Field(..., description="High-level API operational status (e.g. 'healthy')")
    environment: str = Field("production", description="Environment runtime mode")
    model_suite: str = Field("canonical", description="Active model suite ('canonical', 'strategy_c', 'control', 'baseline', 'tf_arf')")
    python_version: str = Field(..., description="Installed Python runtime version")
    cuda_available: bool = Field(..., description="Whether CUDA GPU acceleration is accessible")
    device_name: str = Field(..., description="Compute device being utilized for inference")
    models_loaded: bool = Field(..., description="Whether models are initialized in memory")


class ModelStatusItem(BaseModel):
    """Individual model readiness status."""
    name: str = Field(..., description="Human-readable model name")
    loaded: bool = Field(..., description="Whether model weights are loaded and ready in memory")
    device: str = Field(..., description="Device on which model parameters currently reside")
    checkpoint_path: str = Field(..., description="File path to the model weights")
    input_dimension: str = Field(..., description="Expected input tensor or feature dimension")


class ModelsStatusResponse(BaseModel):
    """Models diagnostic status response schema."""
    device: str = Field(..., description="Current primary compute device")
    suite: str = Field("canonical", description="Active model suite ('canonical', 'strategy_c', 'control', 'baseline', 'tf_arf')")
    total_models: int = Field(6, description="Number of registered models in the multimodal pipeline")
    all_ready: bool = Field(..., description="Whether all models are ready for live inference")
    models: List[ModelStatusItem] = Field(..., description="Per-model diagnostic breakdown")


class WindowPredictionItem(BaseModel):
    """Detailed window-level prediction breakdown."""
    window_index: int = Field(..., description="Zero-based index of the audio window")
    start_sec: float = Field(..., description="Start offset in seconds")
    end_sec: float = Field(..., description="End offset in seconds")
    is_padded: bool = Field(..., description="Whether this window required silence padding")
    audio_scam_prob: float = Field(..., description="Audio CNN predicted scam probability for this window")
    audio_prediction: str = Field(..., description="'Scam' or 'Legitimate'")
    audio_classification: Optional[str] = Field(None, description="Three-level decision band ('Likely Legitimate', 'Indeterminate', 'Elevated Scam Risk')")
    risk_tier: Optional[str] = Field(None, description="'low_risk', 'indeterminate', 'elevated_risk'")


class ModalityResult(BaseModel):
    """Prediction result and confidence metrics for a single modality or fusion head."""
    available: bool = Field(..., description="Whether this modality result was computed")
    status: Optional[str] = Field("evaluated", description="Model evaluation status: 'evaluated', 'not_included', 'checkpoint_missing', 'failed', 'abstained'")
    prediction: Optional[str] = Field(None, description="'Scam', 'Legitimate', or 'ABSTAIN'")
    classification: Optional[str] = Field(None, description="Three-level decision band or abstention state")
    risk_tier: Optional[str] = Field(None, description="'low_risk', 'indeterminate', 'elevated_risk', 'abstain'")
    scam_probability: Optional[float] = Field(None, description="Model scam probability in [0.0, 1.0]")
    legitimate_probability: Optional[float] = Field(None, description="Model legitimate probability in [0.0, 1.0]")
    confidence: Optional[float] = Field(None, description="Confidence score max(p, 1-p) in [0.5, 1.0]")
    inference_time_ms: Optional[float] = Field(None, description="Model inference latency in milliseconds")
    is_primary: bool = Field(False, description="Whether this is the primary decision model")
    model_family: Optional[str] = Field(None, description="Model category (e.g. 'Acoustic CNN', 'Transformer', 'Multimodal Fusion')")
    notes: Optional[str] = Field(None, description="Contextual notes or status explanation")


class AnalysisResponse(BaseModel):
    """Structured response payload for multimodal call analysis."""
    analysis_id: str = Field(..., description="Unique UUID identifying this analysis transaction")
    processing_status: str = Field(..., description="'success' or 'failed'")
    inference_mode: str = Field("multimodal", description="'multimodal', 'audio_only', or 'transcript_only'")
    model_suite: str = Field("canonical", description="'canonical', 'phase5_ood_guard', 'strategy_c', 'control', 'baseline', or 'tf_arf'")
    audio_duration_seconds: float = Field(0.0, description="Total duration of processed audio in seconds")
    window_count: int = Field(0, description="Number of 37.1s windows analyzed")
    transcript_provided: bool = Field(False, description="Whether a text transcript was supplied or generated")
    transcript_word_count: Optional[int] = Field(None, description="Number of words in supplied transcript")

    # Primary Decision Model (Original Adaptive Reliability Fusion 12-D)
    adaptive_fusion: ModalityResult = Field(..., description="Original Adaptive Reliability Fusion (Phase 7 12-D) (PRIMARY PROPOSED FUSION MODEL)")

    # Baseline & Modality Models
    audio_cnn: ModalityResult = Field(..., description="Acoustic Log-Mel 2D CNN model prediction (Custom AudioScamCNN)")
    audio_resnet: Optional[ModalityResult] = Field(None, description="ResNet-18 acoustic baseline model prediction (EXISTING CNN BASELINE)")
    distilbert_text: ModalityResult = Field(..., description="Lexical transcript DistilBERT model prediction")
    late_fusion: ModalityResult = Field(..., description="Calibrated decision-level Late Fusion prediction")
    embedding_fusion: ModalityResult = Field(..., description="Intermediate representation Embedding Fusion MLP prediction")

    # Legacy Optional Field
    tf_arf: Optional[ModalityResult] = Field(None, description="TF-ARF prediction if evaluated")

    # Dynamic Gating & Tri-Factor Telemetry
    adaptive_weight_audio: Optional[float] = Field(None, description="Learned gating weight assigned to acoustic branch in [0, 1]")
    adaptive_weight_text: Optional[float] = Field(None, description="Learned gating weight assigned to lexical branch in [0, 1]")
    tf_arf_weight_audio: Optional[float] = Field(None, description="TF-ARF routing weight for audio in [0, 1]")
    tf_arf_weight_text: Optional[float] = Field(None, description="TF-ARF routing weight for text in [0, 1]")
    audio_reliability: Optional[float] = Field(None, description="Estimated audio reliability index Q_audio * D_audio in [0, 1]")
    text_reliability: Optional[float] = Field(None, description="Estimated text reliability index Q_text in [0, 1]")
    q_audio: Optional[float] = Field(None, description="Physical acoustic quality index in [0, 1]")
    d_audio: Optional[float] = Field(None, description="Distributional compatibility index in [0, 1]")
    mahalanobis_distance: Optional[float] = Field(None, description="Mahalanobis distance in audio embedding space")
    snr_db: Optional[float] = Field(None, description="Estimated audio SNR in dB")
    clipping_rate: Optional[float] = Field(None, description="Audio clipping fraction")
    bandwidth_ratio: Optional[float] = Field(None, description="High-frequency energy ratio")
    modality_disagreement: Optional[float] = Field(None, description="Absolute difference between audio and text scam probabilities |p_a - p_t|")

    # Abstention & Uncertainty Telemetry
    is_abstain: bool = Field(False, description="Whether the decision layer abstained due to insufficient evidence")
    abstain_reason: Optional[str] = Field(None, description="Factual description of evidence insufficiency if abstained")

    # Seven-Model Live Comparison Summary List
    model_comparison: List[Dict[str, Any]] = Field(default_factory=list, description="All 7 evaluated models with live metrics")

    # Detailed breakdowns
    window_predictions: List[WindowPredictionItem] = Field(default_factory=list, description="Per-window acoustic predictions")
    processing_time_ms: float = Field(..., description="Total server processing latency in milliseconds")

    # Uncertainty & Consensus Telemetry
    overall_classification: Optional[str] = Field(None, description="Overall risk band ('Likely Legitimate', 'Indeterminate', 'Elevated Scam Risk', or 'ABSTAIN — INSUFFICIENT EVIDENCE')")
    overall_risk_tier: Optional[str] = Field(None, description="'low_risk', 'indeterminate', 'elevated_risk', or 'abstain'")
    consensus_status: Optional[str] = Field(None, description="'agreement', 'disagreement', 'uncertainty', 'single_modality', or 'abstain'")
    consensus_message: Optional[str] = Field(None, description="Detailed explanatory text regarding modality consensus or uncertainty")

    # ASR Telemetry
    asr_transcript: Optional[str] = Field(None, description="Auto-generated ASR transcript if speech recognition was run")
    asr_detected_language: Optional[str] = Field(None, description="Detected spoken language code")
    asr_language_probability: Optional[float] = Field(None, description="Confidence of detected spoken language")
    transcript_source: Optional[str] = Field(None, description="'asr_auto', 'user_edited', 'manual', or None")

    # Fallback and Ensemble Telemetry
    fallback_occurred: bool = Field(False, description="Whether single-modality fallback was invoked in multimodal mode")
    fallback_reason: Optional[str] = Field(None, description="Reason for modality fallback if occurred")
    ensemble_details: Optional[Dict[str, Any]] = Field(None, description="Per-fold probability breakdown across the 4 fold models")

    disclaimer: str = Field(
        "Model outputs represent statistical risk scores generated by deep learning classifiers, "
        "not absolute or legal fraud determinations.",
        description="Standard empirical and regulatory disclaimer"
    )
    warnings: List[str] = Field(default_factory=list, description="Non-fatal warnings encountered during analysis")
    errors: List[str] = Field(default_factory=list, description="Error details if processing failed")


class TranscriptionResponse(BaseModel):
    """Structured response schema for standalone ASR speech-to-text transcription."""
    status: str = Field("success", description="'success' or 'failed'")
    transcript: str = Field(..., description="Transcribed dialogue text")
    detected_language: Optional[str] = Field(None, description="ISO language code (e.g. 'en', 'hi')")
    language_probability: Optional[float] = Field(None, description="Confidence score for detected language")
    duration_seconds: float = Field(..., description="Duration of analyzed audio in seconds")
    processing_time_ms: float = Field(..., description="Transcription latency in milliseconds")
    is_empty: bool = Field(False, description="Whether speech was undetected or unintelligible")
    warning: Optional[str] = Field(None, description="Optional diagnostic warning")
