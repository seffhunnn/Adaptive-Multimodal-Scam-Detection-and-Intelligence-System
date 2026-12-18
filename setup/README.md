# Adaptive Multimodal Scam Detection and Intelligence System — Component Registry

This directory serves as the **clean architectural interface and component registry** for the Adaptive Multimodal Scam Detection and Intelligence System.

## Architectural Design & Source Code Organization

To preserve 100% backwards compatibility with automated test suites (`tests/`), deployment scripts (`scripts/dev.py`), and historical experiment reproducibility without introducing circular dependencies or breaking import paths:
- The canonical model implementations and feature extractors are maintained in `src/`.
- The production REST API and inference services are maintained in `backend/`.
- The production and baseline model checkpoints are maintained in `experiments/`.
- The `setup/` directory provides clean, modular, top-level re-exports and programmatic entry points to all essential project subsystems.

---

## Component Mapping Directory

| Subsystem | Canonical Implementation Location | Setup Interface / Re-Export | Purpose |
| :--- | :--- | :--- | :--- |
| **Model Architectures** | `src/audio/cnn_model.py`<br>`src/text/distilbert_model.py`<br>`src/fusion/adaptive_fusion_model.py`<br>`src/fusion/fusion_model.py` | `setup.models` | Neural architectures for Audio CNN, DistilBERT, Adaptive Fusion, Late Fusion, and Embedding Fusion. |
| **Preprocessing Pipeline** | `experiments/phase_11/preprocessing/condition_b_audio.py`<br>`src/audio/preprocessing.py`<br>`src/text/text_preprocessing.py` | `setup.preprocessing` | 16 kHz resampling, 8th-order Butterworth low-pass filter (3.8 kHz cutoff), 128-bin log-Mel extraction, and DistilBERT tokenization. |
| **Inference & Serving** | `backend/services/model_loader.py`<br>`backend/services/inference_service.py`<br>`backend/services/asr_service.py` | `setup.inference` | ModelContainer singleton, 4-fold ensemble forward pass, Whisper ASR integration, and uncertainty band classification. |
| **Application Config** | `backend/config.py` | `setup.configuration` | Decision thresholds, sample rates, target frame dimensions, and checkpoint file paths. |
| **Training Pipelines** | `src/audio/train_cnn_robust.py`<br>`src/text/train_distilbert_robust.py`<br>`src/fusion/train_adaptive_fusion_phase7.py` | `setup.training` | Stratified cross-validation training pipelines and optimization routines. |

---

## Python Usage Example

```python
from setup.models import AudioScamCNN, DistilBertScamClassifier, AdaptiveReliabilityFusion
from setup.configuration import SAMPLE_RATE, BUTTERWORTH_CUTOFF_HZ, DECISION_THRESHOLD
from setup.inference import get_model_container

# Access models directly through the clean setup interface:
cnn = AudioScamCNN()
fusion = AdaptiveReliabilityFusion()
print(f"Sample Rate: {SAMPLE_RATE} Hz, Cutoff: {BUTTERWORTH_CUTOFF_HZ} Hz")
```
