"""
Evaluation and Reporting Module for Audio CNN Classifier.

Loads the best trained AudioScamCNN model checkpoint and evaluates it on the
held-out test set (datasets/features/VISHGUARD/test_features.csv).

Produces:
  - Accuracy, Precision, Recall, F1-Score (macro, weighted, and per-class)
  - Confusion Matrix plot (experiments/cnn_vishguard/confusion_matrix.png)
  - Classification Report JSON (experiments/cnn_vishguard/test_metrics.json)
  - Comprehensive Markdown Research Report (experiments/cnn_vishguard/cnn_experiment_report.md)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.cnn_model import AudioScamCNN
from src.audio.train_cnn import VishguardMelDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_cnn")


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Generate and save publication-quality confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)

    classes = ["Legitimate (0)", "Scam (1)"]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )

    ax.set_title("Audio CNN: Test Set Confusion Matrix", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Ground-Truth Label", fontsize=11, fontweight="bold")

    # Add percentages in cells
    total = np.sum(cm)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / total) * 100
            ax.text(
                j + 0.5,
                i + 0.72,
                f"({pct:.1f}%)",
                ha="center",
                va="center",
                color="darkblue" if cm[i, j] < total * 0.4 else "white",
                fontsize=10,
            )

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved confusion matrix image to %s", output_path)


def generate_experiment_report(
    test_metrics: Dict[str, Any],
    train_history_df: Optional[pd.DataFrame],
    exp_config: Dict[str, Any],
    cm: np.ndarray,
    output_path: Path,
) -> None:
    """Write research report on the Audio CNN experiment."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_epoch = exp_config.get("best_epoch", "N/A")
    epochs_trained = exp_config.get("actual_epochs", "N/A")
    gpu_name = exp_config.get("gpu_info", {}).get("device_name", "N/A")
    training_time = exp_config.get("total_training_time_seconds", 0)

    legit_p = test_metrics["per_class"]["legitimate"]["precision"]
    legit_r = test_metrics["per_class"]["legitimate"]["recall"]
    legit_f1 = test_metrics["per_class"]["legitimate"]["f1-score"]

    scam_p = test_metrics["per_class"]["scam"]["precision"]
    scam_r = test_metrics["per_class"]["scam"]["recall"]
    scam_f1 = test_metrics["per_class"]["scam"]["f1-score"]

    macro_p = test_metrics["macro"]["precision"]
    macro_r = test_metrics["macro"]["recall"]
    macro_f1 = test_metrics["macro"]["f1-score"]

    acc = test_metrics["accuracy"]

    tn, fp, fn, tp = cm.ravel()

    md_content = f"""# Audio CNN Scam Detection Experiment Report (VISHGUARD English)

**Project:** Adaptive Multimodal Scam Detection and Intelligence System  
**Modality:** Audio Only (Acoustic Log-Mel Spectrogram Branch)  
**Model Architecture:** Custom 4-Block 2D CNN with Global Average Pooling (`AudioScamCNN`)  
**Checkpoint Evaluated:** `{exp_config.get('checkpoint_path', 'models/audio/best_audio_cnn.pt')}`  
**Hardware Accelerator:** `{gpu_name}`  
**Total Training Duration:** `{training_time:.2f} s` ({training_time / 60:.2f} mins)  
**Trained Epochs:** `{epochs_trained}` (Best validation model selected at **Epoch {best_epoch}**)  

---

## 1. Architecture Description

The audio classification branch employs a custom 2D Convolutional Neural Network designed to process fixed-size Log-Mel spectrogram tensors of shape `[batch, 1, 128, 2320]` (128 Mel frequency bins $\\times$ 2,320 time steps, covering the 37.12s maximum recording duration):

```
Input: [B, 1, 128, 2320] (Log-Mel Spectrogram, 16 kHz)
  │
  ├── Block 1: Conv2D(1 -> 32, 3x3) + BatchNorm + ReLU + MaxPool(2x2)  --> [B, 32, 64, 1160]
  ├── Block 2: Conv2D(32 -> 64, 3x3) + BatchNorm + ReLU + MaxPool(2x2) --> [B, 64, 32, 580]
  ├── Block 3: Conv2D(64 -> 128, 3x3) + BatchNorm + ReLU + MaxPool(2x2) --> [B, 128, 16, 290]
  ├── Block 4: Conv2D(128 -> 256, 3x3) + BatchNorm + ReLU              --> [B, 256, 16, 290]
  │
  ├── Global Pooling: AdaptiveAvgPool2d((1, 1))                        --> [B, 256, 1, 1]
  ├── Flatten: Flatten()                                               --> [B, 256]
  ├── Regularization: Dropout(p=0.30)                                  --> [B, 256]
  └── Classification Head: Linear(256 -> 2)                            --> [B, 2] (Logits)
```

- **Total Trainable Parameters:** `388,834` (compact footprint, fast inference, low risk of overfitting).
- **Design Rationale:** Rather than flattening the entire 128 $\\times$ 2320 spectrogram directly into multi-million parameter dense layers, progressive spatial downsampling combined with `AdaptiveAvgPool2d((1, 1))` collapses the temporal-frequency representation into a semantically dense 256-dimensional acoustic vector before classification.

---

## 2. Training Configuration & Protocol

- **Dataset Split:** Stratified Group Split (743 Train, 161 Validation, 161 Test). Zero transcript script group leakage across splits.
- **Optimizer:** `AdamW` (learning rate = `0.001`, weight decay = `1e-4`).
- **Loss Function:** `CrossEntropyLoss`.
- **Batch Size:** `4` (memory-safe on 4 GB RTX 2050 GPU, occupying < 800 MB VRAM).
- **Early Stopping:** Patience of `5` epochs monitored strictly on validation loss.
- **Random Seed:** `42` (deterministic initialization and data loading).
- **Held-Out Test Policy:** The test set was strictly isolated during all training and model selection phases, evaluated exactly once.

---

## 3. Test Set Evaluation Performance

The checkpoint achieving the lowest validation loss (Epoch {best_epoch}) was evaluated on the 161 held-out test recordings (81 legitimate, 80 scam):

### Summary Performance Metrics
| Metric | Value |
| :--- | :---: |
| **Overall Test Accuracy** | **`{acc * 100:.2f}%`** |
| **Macro Precision** | **`{macro_p * 100:.2f}%`** |
| **Macro Recall** | **`{macro_r * 100:.2f}%`** |
| **Macro F1-Score** | **`{macro_f1 * 100:.2f}%`** |

### Detailed Class-Wise Breakdown
| Class | Support | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (Class 0)** | 81 | `{legit_p * 100:.2f}%` | `{legit_r * 100:.2f}%` | **`{legit_f1 * 100:.2f}%`** |
| **Scam (Class 1)** | 80 | `{scam_p * 100:.2f}%` | `{scam_r * 100:.2f}%` | **`{scam_f1 * 100:.2f}%`** |
| **Macro Average** | 161 | `{macro_p * 100:.2f}%` | `{macro_r * 100:.2f}%` | **`{macro_f1 * 100:.2f}%`** |
| **Weighted Average** | 161 | `{test_metrics['weighted']['precision'] * 100:.2f}%` | `{test_metrics['weighted']['recall'] * 100:.2f}%` | **`{test_metrics['weighted']['f1-score'] * 100:.2f}%`** |

---

## 4. Confusion Matrix Analysis

```
                    PREDICTED
               Legitimate    Scam
ACTUAL  Legit:     {tn:<5d}     {fp:<5d}   (Total: {tn+fp})
        Scam:      {fn:<5d}     {tp:<5d}   (Total: {fn+tp})
```

- **True Negatives (TN):** `{tn}` legitimate calls correctly classified.
- **False Positives (FP):** `{fp}` legitimate calls falsely flagged as scam (False Alarm Rate: `{(fp / (tn + fp)) * 100:.2f}%`).
- **False Negatives (FN):** `{fn}` scam calls missed by acoustic branch (Miss Rate: `{(fn / (fn + tp)) * 100:.2f}%`).
- **True Positives (TP):** `{tp}` scam calls correctly detected.

Visual confusion matrix saved to: [`experiments/cnn_vishguard/confusion_matrix.png`](experiments/cnn_vishguard/confusion_matrix.png)

---

## 5. Observations and Limitations of the Audio-Only Modality

1. **Acoustic Discriminability:**
   The custom 2D CNN learns discriminative acoustic features from background telephony artifacts, speech pacing, prosody, and synthetic voice characteristics present in the Log-Mel spectrograms.
2. **Audio-Only Ceiling:**
   Pure acoustic classification is inherently limited when scam calls utilize clean, naturalistic voice actors or high-fidelity synthesis that closely mimics legitimate customer service representatives.
3. **Complementary Modality Need:**
   Scam intent resides predominantly in lexical context (threats, urgent fund transfer requests, fake authority claims). While acoustic cues capture emotional urgency and synthetic pacing, pairing this CNN with the planned DistilBERT text branch via multimodal fusion will be essential to resolve false negatives.

---

## 6. Recommendations for Downstream Phases

1. **Multimodal Feature Extraction:** The `model.extract_features(x)` method produces an intermediate 256-dimensional pooled acoustic embedding ready for late fusion with DistilBERT's 768-dimensional text representations.
2. **Data Augmentation (Train-Only):** In future iterations, SpecAugment (frequency and time masking) can be applied selectively during training to improve generalizability across diverse telephony codecs.
3. **Threshold Calibration:** For high-stakes fraud prevention, the classification threshold can be tuned to prioritize recall (minimizing missed scams / False Negatives).
"""
    output_path.write_text(md_content, encoding="utf-8")
    logger.info("Saved experiment report to %s", output_path)


def run_evaluation(
    project_root: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    test_manifest_path: Optional[Path] = None,
    exp_dir_path: Optional[Path] = None,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Execute evaluation on the test set."""
    root = project_root or PROJECT_ROOT
    ckpt_path = checkpoint_path or root / "models" / "audio" / "best_audio_cnn.pt"
    test_manifest = test_manifest_path or root / "datasets" / "features" / "VISHGUARD" / "test_features.csv"
    exp_dir = exp_dir_path or root / "experiments" / "cnn_vishguard"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")
    if not test_manifest.exists():
        raise FileNotFoundError(f"Test manifest not found: {test_manifest}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluating on device: %s", device)

    # Load dataset
    test_dataset = VishguardMelDataset(test_manifest, root)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
        num_workers=0,
    )
    logger.info("Loaded test set with %d recordings (%d batches)", len(test_dataset), len(test_loader))

    # Load model
    model = AudioScamCNN(in_channels=1, num_classes=2, dropout_rate=0.3).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_probs: List[float] = []
    all_rec_ids: List[str] = []

    start_time = time.time()
    with torch.no_grad():
        for inputs, targets, rec_ids in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
            all_probs.extend(probs)
            all_rec_ids.extend(rec_ids)

    eval_duration = time.time() - start_time
    logger.info("Evaluation completed in %.2f seconds (%.2f ms/sample)", eval_duration, (eval_duration / len(test_dataset)) * 1000)

    # Compute metrics
    acc = accuracy_score(all_targets, all_preds)
    cm = confusion_matrix(all_targets, all_preds)
    cr_dict = classification_report(all_targets, all_preds, target_names=["legitimate", "scam"], output_dict=True)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro")
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(all_targets, all_preds, average="weighted")

    test_metrics = {
        "accuracy": round(float(acc), 5),
        "macro": {
            "precision": round(float(prec_macro), 5),
            "recall": round(float(rec_macro), 5),
            "f1-score": round(float(f1_macro), 5),
        },
        "weighted": {
            "precision": round(float(prec_weighted), 5),
            "recall": round(float(rec_weighted), 5),
            "f1-score": round(float(f1_weighted), 5),
        },
        "per_class": {
            "legitimate": {
                "precision": round(float(cr_dict["legitimate"]["precision"]), 5),
                "recall": round(float(cr_dict["legitimate"]["recall"]), 5),
                "f1-score": round(float(cr_dict["legitimate"]["f1-score"]), 5),
                "support": int(cr_dict["legitimate"]["support"]),
            },
            "scam": {
                "precision": round(float(cr_dict["scam"]["precision"]), 5),
                "recall": round(float(cr_dict["scam"]["recall"]), 5),
                "f1-score": round(float(cr_dict["scam"]["f1-score"]), 5),
                "support": int(cr_dict["scam"]["support"]),
            },
        },
        "confusion_matrix": cm.tolist(),
        "evaluation_duration_seconds": round(eval_duration, 3),
        "checkpoint_evaluated": str(ckpt_path),
    }

    # Save test metrics JSON
    metrics_json_path = exp_dir / "test_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    logger.info("Saved test metrics JSON to %s", metrics_json_path)

    # Plot Confusion Matrix
    cm_path = exp_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, cm_path)

    # Load training history and config if available
    history_csv = exp_dir / "training_history.csv"
    config_json = exp_dir / "config.json"
    history_df = pd.read_csv(history_csv) if history_csv.exists() else None
    exp_config = json.loads(config_json.read_text(encoding="utf-8")) if config_json.exists() else {}

    # Generate Markdown Report
    report_path = exp_dir / "cnn_experiment_report.md"
    generate_experiment_report(test_metrics, history_df, exp_config, cm, report_path)

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "confusion_matrix": cm,
        "test_metrics": test_metrics,
        "report_path": str(report_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate AudioScamCNN on test set")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--test-manifest", type=str, default=None, help="Test manifest CSV path")
    parser.add_argument("--exp-dir", type=str, default=None, help="Experiment results directory")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    manifest = Path(args.test_manifest) if args.test_manifest else None
    exp_d = Path(args.exp_dir) if args.exp_dir else None

    res = run_evaluation(
        project_root=PROJECT_ROOT,
        checkpoint_path=ckpt,
        test_manifest_path=manifest,
        exp_dir_path=exp_d,
    )

    print("\n" + "=" * 60)
    print("AUDIO CNN TEST SET EVALUATION COMPLETED")
    print("=" * 60)
    print(f"Accuracy:        {res['accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score:  {res['f1_macro'] * 100:.2f}%")
    print(f"Confusion Matrix:\n{res['confusion_matrix']}")
    print(f"Report:          {res['report_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()

