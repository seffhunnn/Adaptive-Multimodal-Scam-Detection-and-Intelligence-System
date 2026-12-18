"""
Model Loader Singleton and Lifecycle Management.

Supports:
  1. Primary Suite (Phase 13 Strategy C): 4 Audio CNNs, 4 DistilBERTs, 4 Adaptive Fusion models.
  2. Secondary Suite (Phase 12 Control): 1 Audio CNN, 1 DistilBERT, 1 Adaptive Fusion model.
  3. Historical Baseline (Phase 9/7/3): Audio CNN improved, DistilBERT robust, Adaptive Fusion Phase 7,
     Embedding Fusion Phase 3, Late Fusion Phase 3.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List

import torch
from transformers import AutoTokenizer

from backend.config import (
    DEVICE,
    MODEL_SUITE,
    CANONICAL_AUDIO_CNN_PATH,
    CANONICAL_RESNET18_PATH,
    CANONICAL_DISTILBERT_DIR,
    CANONICAL_DISTILBERT_PATH,
    CANONICAL_LATE_FUSION_PATH,
    CANONICAL_EMBEDDING_FUSION_PATH,
    CANONICAL_ADAPTIVE_FUSION_PATH,
    CANONICAL_TF_ARF_PATH,
    CANONICAL_OOD_PARAMS_PATH,
    STRATEGY_C_AUDIO_PATHS,
    STRATEGY_C_TEXT_WEIGHTS,
    STRATEGY_C_FUSION_PATHS,
    CONTROL_AUDIO_PATH,
    CONTROL_TEXT_WEIGHTS,
    CONTROL_FUSION_PATH,
    PHASE9_AUDIO_PATH,
    PHASE9_TEXT_WEIGHTS,
    PHASE7_ADAPTIVE_FUSION_PATH,
    PHASE3_EMBEDDING_FUSION_PATH,
    PHASE3_LATE_FUSION_PATH,
    EXPERIMENTS_DIR,
)
from src.audio.cnn_model import AudioScamCNN
from src.audio.resnet_model import AudioResNet18
from src.audio.quality_estimator import AudioQualityEstimator
from src.text.distilbert_model import DistilBertScamClassifier
from src.fusion.fusion_model import EmbeddingFusionMLP, ConfidenceAwareLateFusion
from src.fusion.adaptive_fusion_model import AdaptiveReliabilityFusion
from src.fusion.trifactor_adaptive_fusion import TriFactorAdaptiveFusion
from src.fusion.ood_detector import MahalanobisOODDetector

logger = logging.getLogger("backend_model_loader")


class ModelContainer:
    """Encapsulates all initialized deep learning models and provides inference access."""

    def __init__(self) -> None:
        self.device = DEVICE
        self.suite = MODEL_SUITE

        # Strategy C 4-Fold Ensemble Models
        self.strategy_c_audio_models: Dict[str, AudioScamCNN] = {}
        self.strategy_c_text_models: Dict[str, DistilBertScamClassifier] = {}
        self.strategy_c_fusion_models: Dict[str, AdaptiveReliabilityFusion] = {}

        # Single / Backward-Compatible References & Historical Comparison Models
        self.p9_audio_model: Optional[AudioScamCNN] = None
        self.p9_text_model: Optional[DistilBERT] = None
        self.audio_model: Optional[AudioScamCNN] = None
        self.text_model: Optional[DistilBertScamClassifier] = None
        self.tokenizer: Optional[Any] = None
        self.embedding_model: Optional[EmbeddingFusionMLP] = None
        self.late_model: Optional[ConfidenceAwareLateFusion] = None
        self.adaptive_model: Optional[AdaptiveReliabilityFusion] = None

        # Canonical TF-ARF Suite Models (Phase 11 Primary)
        self.tf_arf_model: Optional[TriFactorAdaptiveFusion] = None
        self.audio_resnet_model: Optional[AudioResNet18] = None
        self.quality_estimator: Optional[AudioQualityEstimator] = None
        self.ood_detector: Optional[MahalanobisOODDetector] = None

        self._is_initialized = False

    def switch_suite(self, new_suite: str) -> None:
        """Switch the active model suite on demand ('canonical', 'phase5_ood_guard', 'tf_arf', 'strategy_c', 'baseline', 'control')."""
        target = new_suite.strip().lower()
        if target in ("strategy_c", "ensemble", "phase13"):
            canonical = "strategy_c"
        elif target in ("control", "phase12"):
            canonical = "control"
        elif target in ("phase9", "phase7", "phase3", "baseline", "historical"):
            canonical = "baseline"
        elif target in ("tf_arf", "phase11"):
            canonical = "tf_arf"
        elif target in ("phase5_ood_guard", "phase5", "ood_guard"):
            canonical = "phase5_ood_guard"
        else:
            canonical = "canonical"

        if not self._is_initialized:
            self.suite = canonical
            self._do_load(self.device)
            self._is_initialized = True
        elif self.suite != canonical:
            logger.info(f"Switching ModelContainer suite from '{self.suite}' to '{canonical}'...")
            self.suite = canonical
            self._clear_loaded()
            self._do_load(self.device)
            self._is_initialized = True

    def load_all_models(self) -> None:
        """Load all checkpoints into memory on the designated compute device with CPU fallback."""
        if self._is_initialized:
            logger.info("Models already loaded in memory.")
            return

        logger.info(f"Initializing ML models for suite '{self.suite}' on device: {self.device}")

        try:
            self._do_load(self.device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "CUDA" in str(e) or isinstance(e, torch.cuda.OutOfMemoryError):
                logger.warning(f"CUDA memory or initialization error: {e}. Falling back to CPU.")
                self.device = torch.device("cpu")
                self._clear_loaded()
                self._do_load(self.device)
            else:
                raise

        self._is_initialized = True
        logger.info(f"Models successfully initialized in evaluation mode on {self.device}.")

    def _clear_loaded(self) -> None:
        self.strategy_c_audio_models.clear()
        self.strategy_c_text_models.clear()
        self.strategy_c_fusion_models.clear()
        self.p9_audio_model = None
        self.p9_text_model = None
        self.audio_model = None
        self.audio_resnet_model = None
        self.text_model = None
        self.embedding_model = None
        self.late_model = None
        self.adaptive_model = None
        self.tf_arf_model = None
        self.quality_estimator = None
        self.ood_detector = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_tokenizer(self) -> None:
        if CANONICAL_DISTILBERT_DIR.exists() and (CANONICAL_DISTILBERT_DIR / "vocab.txt").exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(CANONICAL_DISTILBERT_DIR))
        else:
            tok_dir = EXPERIMENTS_DIR / "phase_9_3" / "checkpoints" / "distilbert_robust"
            if tok_dir.exists() and (tok_dir / "vocab.txt").exists():
                self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
            else:
                self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def _do_load(self, target_device: torch.device) -> None:
        # Load Shared Tokenizer
        self._load_tokenizer()

        if self.suite in ("canonical", "phase5_ood_guard"):
            logger.info(f"Loading '{self.suite}' Suite (Original Adaptive Reliability Fusion + 5 Models)...")
            # 1. Custom AudioScamCNN (Custom 4-block CNN)
            if CANONICAL_AUDIO_CNN_PATH.exists():
                self.audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(target_device)
                ckpt = torch.load(CANONICAL_AUDIO_CNN_PATH, map_location=target_device, weights_only=False)
                self.audio_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
                self.audio_model.eval()
            else:
                raise FileNotFoundError(f"Canonical AudioScamCNN checkpoint missing: {CANONICAL_AUDIO_CNN_PATH}")

            # 2. AudioResNet18 Baseline (Existing CNN baseline)
            if CANONICAL_RESNET18_PATH.exists():
                self.audio_resnet_model = AudioResNet18(in_channels=1, num_classes=2).to(target_device)
                ckpt_res = torch.load(CANONICAL_RESNET18_PATH, map_location=target_device, weights_only=False)
                self.audio_resnet_model.load_state_dict(ckpt_res["model_state_dict"] if "model_state_dict" in ckpt_res else ckpt_res)
                self.audio_resnet_model.eval()
            else:
                logger.warning(f"ResNet18 checkpoint missing: {CANONICAL_RESNET18_PATH}")
                self.audio_resnet_model = None

            # 3. Canonical DistilBERT Transcript Classifier
            if CANONICAL_DISTILBERT_PATH.exists():
                self.text_model = DistilBertScamClassifier(model_name="distilbert-base-uncased", num_classes=2).to(target_device)
                ckpt_txt = torch.load(CANONICAL_DISTILBERT_PATH, map_location=target_device, weights_only=False)
                self.text_model.load_state_dict(ckpt_txt["model_state_dict"] if "model_state_dict" in ckpt_txt else ckpt_txt)
                self.text_model.eval()
            else:
                raise FileNotFoundError(f"Canonical DistilBERT weights missing: {CANONICAL_DISTILBERT_PATH}")

            # 4. Confidence-Aware Late Fusion
            if CANONICAL_LATE_FUSION_PATH.exists():
                self.late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2).to(target_device)
                ckpt_late = torch.load(CANONICAL_LATE_FUSION_PATH, map_location=target_device, weights_only=False)
                self.late_model.load_state_dict(ckpt_late["model_state_dict"] if "model_state_dict" in ckpt_late else ckpt_late)
                self.late_model.eval()

            # 5. Embedding Fusion Network (MLP)
            if CANONICAL_EMBEDDING_FUSION_PATH.exists():
                self.embedding_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2).to(target_device)
                ckpt_emb = torch.load(CANONICAL_EMBEDDING_FUSION_PATH, map_location=target_device, weights_only=False)
                self.embedding_model.load_state_dict(ckpt_emb["model_state_dict"] if "model_state_dict" in ckpt_emb else ckpt_emb)
                self.embedding_model.eval()

            # 6. Original Adaptive Reliability Fusion (Phase 7 12-D)
            if CANONICAL_ADAPTIVE_FUSION_PATH.exists():
                self.adaptive_model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(target_device)
                ckpt_ad = torch.load(CANONICAL_ADAPTIVE_FUSION_PATH, map_location=target_device, weights_only=False)
                self.adaptive_model.load_state_dict(ckpt_ad["model_state_dict"] if "model_state_dict" in ckpt_ad else ckpt_ad)
                self.adaptive_model.eval()
            else:
                raise FileNotFoundError(f"Canonical Adaptive Fusion checkpoint missing: {CANONICAL_ADAPTIVE_FUSION_PATH}")

            self.tf_arf_model = None
            self.quality_estimator = AudioQualityEstimator()
            if CANONICAL_OOD_PARAMS_PATH.exists():
                self.ood_detector = MahalanobisOODDetector.load_parameters(CANONICAL_OOD_PARAMS_PATH)
            else:
                logger.warning(f"OOD parameters file missing: {CANONICAL_OOD_PARAMS_PATH}")
                self.ood_detector = None

        elif self.suite == "tf_arf":
            logger.info("Loading Canonical TF-ARF Suite & Seven-Model Comparison Suite...")
            # 1. Custom AudioScamCNN
            if CANONICAL_AUDIO_CNN_PATH.exists():
                self.audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(target_device)
                ckpt = torch.load(CANONICAL_AUDIO_CNN_PATH, map_location=target_device, weights_only=False)
                self.audio_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
                self.audio_model.eval()
            else:
                raise FileNotFoundError(f"Canonical AudioScamCNN checkpoint missing: {CANONICAL_AUDIO_CNN_PATH}")

            # 2. AudioResNet18 Baseline
            if CANONICAL_RESNET18_PATH.exists():
                self.audio_resnet_model = AudioResNet18(in_channels=1, num_classes=2).to(target_device)
                ckpt_res = torch.load(CANONICAL_RESNET18_PATH, map_location=target_device, weights_only=False)
                self.audio_resnet_model.load_state_dict(ckpt_res["model_state_dict"] if "model_state_dict" in ckpt_res else ckpt_res)
                self.audio_resnet_model.eval()
            else:
                logger.warning(f"ResNet18 checkpoint missing: {CANONICAL_RESNET18_PATH}")
                self.audio_resnet_model = None

            # 3. Canonical DistilBERT
            if CANONICAL_DISTILBERT_PATH.exists():
                self.text_model = DistilBertScamClassifier(model_name="distilbert-base-uncased", num_classes=2).to(target_device)
                ckpt_txt = torch.load(CANONICAL_DISTILBERT_PATH, map_location=target_device, weights_only=False)
                self.text_model.load_state_dict(ckpt_txt["model_state_dict"] if "model_state_dict" in ckpt_txt else ckpt_txt)
                self.text_model.eval()
            else:
                raise FileNotFoundError(f"Canonical DistilBERT weights missing: {CANONICAL_DISTILBERT_PATH}")

            # 4. Confidence-Aware Late Fusion
            if CANONICAL_LATE_FUSION_PATH.exists():
                self.late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2).to(target_device)
                ckpt_late = torch.load(CANONICAL_LATE_FUSION_PATH, map_location=target_device, weights_only=False)
                self.late_model.load_state_dict(ckpt_late["model_state_dict"] if "model_state_dict" in ckpt_late else ckpt_late)
                self.late_model.eval()

            # 5. Embedding Fusion MLP
            if CANONICAL_EMBEDDING_FUSION_PATH.exists():
                self.embedding_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2).to(target_device)
                ckpt_emb = torch.load(CANONICAL_EMBEDDING_FUSION_PATH, map_location=target_device, weights_only=False)
                self.embedding_model.load_state_dict(ckpt_emb["model_state_dict"] if "model_state_dict" in ckpt_emb else ckpt_emb)
                self.embedding_model.eval()

            # 6. Original Adaptive Reliability Fusion (Phase 7 12-D)
            if CANONICAL_ADAPTIVE_FUSION_PATH.exists():
                self.adaptive_model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(target_device)
                ckpt_ad = torch.load(CANONICAL_ADAPTIVE_FUSION_PATH, map_location=target_device, weights_only=False)
                self.adaptive_model.load_state_dict(ckpt_ad["model_state_dict"] if "model_state_dict" in ckpt_ad else ckpt_ad)
                self.adaptive_model.eval()

            # 7. Proposed Tri-Factor Adaptive Reliability Fusion (TF-ARF 16-D)
            if CANONICAL_TF_ARF_PATH.exists():
                self.tf_arf_model = TriFactorAdaptiveFusion(
                    input_dim=16, hidden_dim=32, init_temp_a=1.2, init_temp_t=2.2, dropout_rate=0.15, use_quality_masking=True
                ).to(target_device)
                ckpt_tf = torch.load(CANONICAL_TF_ARF_PATH, map_location=target_device, weights_only=False)
                self.tf_arf_model.load_state_dict(ckpt_tf["model_state_dict"] if "model_state_dict" in ckpt_tf else ckpt_tf)
                self.tf_arf_model.eval()
            else:
                raise FileNotFoundError(f"Canonical TF-ARF checkpoint missing: {CANONICAL_TF_ARF_PATH}")

            # 8. Stage 1 Audio Quality Estimator
            self.quality_estimator = AudioQualityEstimator()

            # 9. Stage 1 Mahalanobis OOD Detector
            if CANONICAL_OOD_PARAMS_PATH.exists():
                self.ood_detector = MahalanobisOODDetector.load_parameters(CANONICAL_OOD_PARAMS_PATH)
            else:
                logger.warning(f"OOD parameters file missing: {CANONICAL_OOD_PARAMS_PATH}")
                self.ood_detector = None

        elif self.suite == "strategy_c":
            # 1. Four Audio CNN Models
            for fold_key in ("fold_1", "fold_2", "fold_3", "fold_4"):
                path = STRATEGY_C_AUDIO_PATHS[fold_key]
                if not path.exists():
                    raise FileNotFoundError(f"Strategy C Audio CNN checkpoint missing: {path}")
                model = AudioScamCNN(in_channels=1, num_classes=2).to(target_device)
                ckpt = torch.load(path, map_location=target_device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                self.strategy_c_audio_models[fold_key] = model

            # 2. Four DistilBERT Models
            for fold_key in ("fold_1", "fold_2", "fold_3", "fold_4"):
                path = STRATEGY_C_TEXT_WEIGHTS[fold_key]
                if not path.exists():
                    raise FileNotFoundError(f"Strategy C DistilBERT weights missing: {path}")
                model = DistilBertScamClassifier(model_name="distilbert-base-uncased", num_classes=2).to(target_device)
                text_state = torch.load(path, map_location=target_device, weights_only=False)
                if isinstance(text_state, dict) and "model_state_dict" in text_state:
                    text_state = text_state["model_state_dict"]
                model.load_state_dict(text_state)
                model.eval()
                self.strategy_c_text_models[fold_key] = model

            # 3. Four Adaptive Reliability Fusion Models
            for fold_key in ("fold_1", "fold_2", "fold_3", "fold_4"):
                path = STRATEGY_C_FUSION_PATHS[fold_key]
                if not path.exists():
                    raise FileNotFoundError(f"Strategy C Adaptive Fusion checkpoint missing: {path}")
                model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(target_device)
                ckpt = torch.load(path, map_location=target_device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                self.strategy_c_fusion_models[fold_key] = model

            # Pointers to fold 1 for single-model backward compatibility
            self.audio_model = self.strategy_c_audio_models["fold_1"]
            self.text_model = self.strategy_c_text_models["fold_1"]
            self.adaptive_model = self.strategy_c_fusion_models["fold_1"]

            # 4. Historical Comparison Models for Five-Model Dashboard
            # - Phase 9 Improved Audio CNN (Wideband representation)
            if PHASE9_AUDIO_PATH.exists():
                try:
                    self.p9_audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(target_device)
                    ckpt = torch.load(PHASE9_AUDIO_PATH, map_location=target_device, weights_only=False)
                    self.p9_audio_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
                    self.p9_audio_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 9 Audio CNN for comparison: {e}")
                    self.p9_audio_model = None

            # - Phase 9 Robust DistilBERT (Lexical representation)
            if PHASE9_TEXT_WEIGHTS.exists():
                try:
                    self.p9_text_model = DistilBertScamClassifier(model_name="distilbert-base-uncased", num_classes=2).to(target_device)
                    txt_state = torch.load(PHASE9_TEXT_WEIGHTS, map_location=target_device, weights_only=False)
                    if isinstance(txt_state, dict) and "model_state_dict" in txt_state:
                        txt_state = txt_state["model_state_dict"]
                    self.p9_text_model.load_state_dict(txt_state)
                    self.p9_text_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 9 DistilBERT for comparison: {e}")
                    self.p9_text_model = None

            # - Phase 3 Embedding Fusion MLP (Joint feature representation)
            if PHASE3_EMBEDDING_FUSION_PATH.exists():
                try:
                    self.embedding_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2).to(target_device)
                    emb_ckpt = torch.load(PHASE3_EMBEDDING_FUSION_PATH, map_location=target_device, weights_only=False)
                    self.embedding_model.load_state_dict(emb_ckpt["model_state_dict"] if "model_state_dict" in emb_ckpt else emb_ckpt)
                    self.embedding_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 3 Embedding Fusion: {e}")
                    self.embedding_model = None

            # - Phase 3 Confidence-Aware Late Fusion (Decision-level meta-classifier)
            if PHASE3_LATE_FUSION_PATH.exists():
                try:
                    self.late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2).to(target_device)
                    late_ckpt = torch.load(PHASE3_LATE_FUSION_PATH, map_location=target_device, weights_only=False)
                    self.late_model.load_state_dict(late_ckpt["model_state_dict"] if "model_state_dict" in late_ckpt else late_ckpt)
                    self.late_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 3 Late Fusion: {e}")
                    self.late_model = None

        elif self.suite == "control":
            # Control: Single Audio CNN, DistilBERT, Adaptive Fusion
            if not CONTROL_AUDIO_PATH.exists():
                raise FileNotFoundError(f"Control Audio CNN missing: {CONTROL_AUDIO_PATH}")
            self.audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(target_device)
            ckpt = torch.load(CONTROL_AUDIO_PATH, map_location=target_device, weights_only=False)
            self.audio_model.load_state_dict(ckpt["model_state_dict"])
            self.audio_model.eval()

            if not CONTROL_TEXT_WEIGHTS.exists():
                raise FileNotFoundError(f"Control DistilBERT missing: {CONTROL_TEXT_WEIGHTS}")
            self.text_model = DistilBertScamClassifier(model_name="distilbert-base-uncased", num_classes=2).to(target_device)
            ctrl_text_state = torch.load(CONTROL_TEXT_WEIGHTS, map_location=target_device, weights_only=False)
            if isinstance(ctrl_text_state, dict) and "model_state_dict" in ctrl_text_state:
                ctrl_text_state = ctrl_text_state["model_state_dict"]
            self.text_model.load_state_dict(ctrl_text_state)
            self.text_model.eval()

            if not CONTROL_FUSION_PATH.exists():
                raise FileNotFoundError(f"Control Adaptive Fusion missing: {CONTROL_FUSION_PATH}")
            self.adaptive_model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(target_device)
            self.adaptive_model.load_state_dict(torch.load(CONTROL_FUSION_PATH, map_location=target_device, weights_only=False)["model_state_dict"])
            self.adaptive_model.eval()

        else:
            # Historical Baseline (Phase 9/7/3)
            # 1. Phase 9 Audio CNN Improved
            if PHASE9_AUDIO_PATH.exists():
                try:
                    self.audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(target_device)
                    ckpt = torch.load(PHASE9_AUDIO_PATH, map_location=target_device, weights_only=False)
                    self.audio_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
                    self.audio_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 9 Audio CNN: {e}")
                    self.audio_model = None
            else:
                logger.warning(f"Phase 9 Audio CNN checkpoint not found: {PHASE9_AUDIO_PATH}")
                self.audio_model = None

            # 2. Phase 9 DistilBERT Robust
            if PHASE9_TEXT_WEIGHTS.exists():
                try:
                    self.text_model = DistilBertScamClassifier(model_name="distilbert-base-uncased", num_classes=2).to(target_device)
                    txt_state = torch.load(PHASE9_TEXT_WEIGHTS, map_location=target_device, weights_only=False)
                    if isinstance(txt_state, dict) and "model_state_dict" in txt_state:
                        txt_state = txt_state["model_state_dict"]
                    self.text_model.load_state_dict(txt_state)
                    self.text_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 9 DistilBERT: {e}")
                    self.text_model = None
            else:
                logger.warning(f"Phase 9 DistilBERT weights not found: {PHASE9_TEXT_WEIGHTS}")
                self.text_model = None

            self.p9_audio_model = self.audio_model
            self.p9_text_model = self.text_model

            # 3. Phase 3 Embedding Fusion MLP
            if PHASE3_EMBEDDING_FUSION_PATH.exists():
                try:
                    self.embedding_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2).to(target_device)
                    emb_ckpt = torch.load(PHASE3_EMBEDDING_FUSION_PATH, map_location=target_device, weights_only=False)
                    self.embedding_model.load_state_dict(emb_ckpt["model_state_dict"] if "model_state_dict" in emb_ckpt else emb_ckpt)
                    self.embedding_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 3 Embedding Fusion: {e}")
                    self.embedding_model = None
            else:
                logger.warning(f"Phase 3 Embedding Fusion checkpoint not found: {PHASE3_EMBEDDING_FUSION_PATH}")
                self.embedding_model = None

            # 4. Phase 3 Confidence-Aware Late Fusion
            if PHASE3_LATE_FUSION_PATH.exists():
                try:
                    self.late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2).to(target_device)
                    late_ckpt = torch.load(PHASE3_LATE_FUSION_PATH, map_location=target_device, weights_only=False)
                    self.late_model.load_state_dict(late_ckpt["model_state_dict"] if "model_state_dict" in late_ckpt else late_ckpt)
                    self.late_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 3 Late Fusion: {e}")
                    self.late_model = None
            else:
                logger.warning(f"Phase 3 Late Fusion checkpoint not found: {PHASE3_LATE_FUSION_PATH}")
                self.late_model = None

            # 5. Phase 7 Adaptive Reliability Fusion
            if PHASE7_ADAPTIVE_FUSION_PATH.exists():
                try:
                    self.adaptive_model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(target_device)
                    ad_ckpt = torch.load(PHASE7_ADAPTIVE_FUSION_PATH, map_location=target_device, weights_only=False)
                    self.adaptive_model.load_state_dict(ad_ckpt["model_state_dict"] if "model_state_dict" in ad_ckpt else ad_ckpt)
                    self.adaptive_model.eval()
                except Exception as e:
                    logger.warning(f"Error loading Phase 7 Adaptive Fusion: {e}")
                    self.adaptive_model = None
            else:
                logger.warning(f"Phase 7 Adaptive Fusion checkpoint not found: {PHASE7_ADAPTIVE_FUSION_PATH}")
                self.adaptive_model = None

    def is_ready(self) -> bool:
        if not self._is_initialized or self.tokenizer is None:
            return False
        if self.suite == "canonical":
            return (
                self.audio_model is not None
                and self.audio_resnet_model is not None
                and self.text_model is not None
                and self.late_model is not None
                and self.embedding_model is not None
                and self.adaptive_model is not None
            )
        elif self.suite == "tf_arf":
            return (
                self.tf_arf_model is not None
                and self.audio_model is not None
                and self.text_model is not None
            )
        elif self.suite == "strategy_c":
            return (
                len(self.strategy_c_audio_models) == 4
                and len(self.strategy_c_text_models) == 4
                and len(self.strategy_c_fusion_models) == 4
            )
        elif self.suite == "control":
            return (
                self.audio_model is not None
                and self.text_model is not None
                and self.adaptive_model is not None
            )
        else:
            return (
                self.audio_model is not None
                and self.text_model is not None
                and self.adaptive_model is not None
            )

    def get_status_dict(self) -> Dict[str, Any]:
        """Return diagnostic status information for all models."""
        models_list: List[Dict[str, Any]] = []

        if self.suite in ("canonical", "phase5_ood_guard"):
            models_list = [
                {
                    "name": "Original Adaptive Reliability Fusion (12-D) [PROPOSED FUSION MODEL]",
                    "loaded": self.adaptive_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_ADAPTIVE_FUSION_PATH),
                    "input_dimension": "[batch, 12] reliability features",
                },
                {
                    "name": "AudioResNet18 (Existing CNN Baseline)",
                    "loaded": self.audio_resnet_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_RESNET18_PATH),
                    "input_dimension": "[batch, 1, 128, 2320]",
                },
                {
                    "name": "AudioScamCNN (Custom 4-Block 2D CNN)",
                    "loaded": self.audio_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_AUDIO_CNN_PATH),
                    "input_dimension": "[batch, 1, 128, 2320]",
                },
                {
                    "name": "DistilBERT Sequence Classifier",
                    "loaded": self.text_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_DISTILBERT_PATH),
                    "input_dimension": "[batch, 128] token IDs",
                },
                {
                    "name": "Confidence-Aware Late Fusion",
                    "loaded": self.late_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_LATE_FUSION_PATH),
                    "input_dimension": "[batch, 5]",
                },
                {
                    "name": "Embedding Fusion Network",
                    "loaded": self.embedding_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_EMBEDDING_FUSION_PATH),
                    "input_dimension": "[batch, 1024]",
                },
            ]
        elif self.suite == "tf_arf":
            models_list = [
                {
                    "name": "Tri-Factor Reliability Fusion (TF-ARF) [PRIMARY]",
                    "loaded": self.tf_arf_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_TF_ARF_PATH),
                    "input_dimension": "[batch, 16] tri-factor reliability features",
                },
                {
                    "name": "Audio 2D CNN (AudioScamCNN)",
                    "loaded": self.audio_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_AUDIO_CNN_PATH),
                    "input_dimension": "[batch, 1, 128, 2320]",
                },
                {
                    "name": "AudioResNet18 (ResNet-18 Audio Baseline)",
                    "loaded": self.audio_resnet_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_RESNET18_PATH),
                    "input_dimension": "[batch, 1, 128, 2320]",
                },
                {
                    "name": "DistilBERT Sequence Classifier",
                    "loaded": self.text_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_DISTILBERT_PATH),
                    "input_dimension": "[batch, 128] token IDs",
                },
                {
                    "name": "Confidence-Aware Late Fusion",
                    "loaded": self.late_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_LATE_FUSION_PATH),
                    "input_dimension": "[batch, 5]",
                },
                {
                    "name": "Embedding Fusion MLP",
                    "loaded": self.embedding_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_EMBEDDING_FUSION_PATH),
                    "input_dimension": "[batch, 1024]",
                },
                {
                    "name": "Adaptive Reliability Fusion (Phase 7 12-D)",
                    "loaded": self.adaptive_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CANONICAL_ADAPTIVE_FUSION_PATH),
                    "input_dimension": "[batch, 12] reliability features",
                },
            ]
        elif self.suite == "strategy_c":
            for fold_k in ("fold_1", "fold_2", "fold_3", "fold_4"):
                models_list.append({
                    "name": f"Strategy C {fold_k.upper()} Audio CNN",
                    "loaded": fold_k in self.strategy_c_audio_models,
                    "device": str(self.device),
                    "checkpoint_path": str(STRATEGY_C_AUDIO_PATHS[fold_k]),
                    "input_dimension": "[batch, 1, 128, 2320]",
                })
                models_list.append({
                    "name": f"Strategy C {fold_k.upper()} DistilBERT",
                    "loaded": fold_k in self.strategy_c_text_models,
                    "device": str(self.device),
                    "checkpoint_path": str(STRATEGY_C_TEXT_WEIGHTS[fold_k]),
                    "input_dimension": "[batch, 128] token IDs",
                })
                models_list.append({
                    "name": f"Strategy C {fold_k.upper()} Adaptive Fusion",
                    "loaded": fold_k in self.strategy_c_fusion_models,
                    "device": str(self.device),
                    "checkpoint_path": str(STRATEGY_C_FUSION_PATHS[fold_k]),
                    "input_dimension": "[batch, 12] reliability features",
                })
            if self.embedding_model is not None:
                models_list.append({
                    "name": "Embedding Fusion MLP",
                    "loaded": True,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE3_EMBEDDING_FUSION_PATH),
                    "input_dimension": "[batch, 1024]",
                })
            if self.late_model is not None:
                models_list.append({
                    "name": "Confidence-Aware Late Fusion",
                    "loaded": True,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE3_LATE_FUSION_PATH),
                    "input_dimension": "[batch, 5]",
                })
        elif self.suite == "control":
            models_list = [
                {
                    "name": "Phase 12 Control Audio CNN",
                    "loaded": self.audio_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CONTROL_AUDIO_PATH),
                    "input_dimension": "[batch, 1, 128, 2320]",
                },
                {
                    "name": "Phase 12 Control DistilBERT",
                    "loaded": self.text_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CONTROL_TEXT_WEIGHTS),
                    "input_dimension": "[batch, 128] token IDs",
                },
                {
                    "name": "Phase 12 Control Adaptive Fusion",
                    "loaded": self.adaptive_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(CONTROL_FUSION_PATH),
                    "input_dimension": "[batch, 12] reliability features",
                },
            ]
        else:
            models_list = [
                {
                    "name": "Audio 2D CNN (Phase 9 Improved)",
                    "loaded": self.audio_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE9_AUDIO_PATH),
                    "input_dimension": "[batch, 1, 128, 2320]",
                },
                {
                    "name": "DistilBERT Sequence Classifier (Phase 9 Robust)",
                    "loaded": self.text_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE9_TEXT_WEIGHTS),
                    "input_dimension": "[batch, 128] token IDs",
                },
                {
                    "name": "Adaptive Reliability Fusion (Phase 7)",
                    "loaded": self.adaptive_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE7_ADAPTIVE_FUSION_PATH),
                    "input_dimension": "[batch, 12] reliability features",
                },
                {
                    "name": "Embedding Fusion MLP (Phase 3)",
                    "loaded": self.embedding_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE3_EMBEDDING_FUSION_PATH),
                    "input_dimension": "[batch, 1024]",
                },
                {
                    "name": "Confidence-Aware Late Fusion (Phase 3)",
                    "loaded": self.late_model is not None,
                    "device": str(self.device),
                    "checkpoint_path": str(PHASE3_LATE_FUSION_PATH),
                    "input_dimension": "[batch, 5]",
                },
            ]

        return {
            "device": str(self.device),
            "suite": self.suite,
            "total_models": len(models_list),
            "all_ready": self.is_ready(),
            "models": models_list,
        }


# Global singleton instance
_model_container = ModelContainer()


def get_model_container() -> ModelContainer:
    """Dependency provider returning initialized ModelContainer instance."""
    return _model_container
