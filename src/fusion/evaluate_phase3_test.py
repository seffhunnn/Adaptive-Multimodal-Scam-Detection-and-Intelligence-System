"""
Phase 3 Comprehensive Multimodal Evaluation and Ablation Pipeline.

Evaluates on untouched VISHGUARD Test Set (N=161: 81 Legit, 80 Scam):
  1. Improved Audio CNN
  2. Robust DistilBERT
  3. Newly trained Embedding Fusion MLP (Phase 3)
  4. Newly trained Confidence-Aware Late Fusion (Phase 3)

Also executes Modality Ablation experiments on both fusion models:
  - Audio Neutralization (zeroing/mean audio representation)
  - Text Neutralization (zeroing/mean text representation)
  - Full Multimodal reference

Saves results and confusion matrices to experiments/phase_3/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.fusion_model import ConfidenceAwareLateFusion, EmbeddingFusionMLP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_phase3_test")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = 0.0
    brier = brier_score_loss(y_true, y_prob)

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "scam_recall": float(rec),
        "legit_specificity": float(spec),
        "precision": float(prec),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "total": len(y_true),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluating Phase 3 models on device: %s", device)

    bundle_dir = PROJECT_ROOT / "experiments" / "phase_3" / "embeddings"
    ckpt_dir = PROJECT_ROOT / "experiments" / "phase_3" / "checkpoints"
    out_dir = PROJECT_ROOT / "experiments" / "phase_3"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_bundle = torch.load(bundle_dir / "test_bundle.pt", map_location="cpu", weights_only=False)
    y_true = test_bundle["labels"].numpy()
    rec_ids = test_bundle["recording_ids"]

    # 1. Evaluate Audio CNN (from late_features[:, 0])
    audio_probs = test_bundle["late_features"][:, 0].numpy()
    audio_preds = (audio_probs >= 0.50).astype(int)
    audio_metrics = compute_metrics(y_true, audio_preds, audio_probs)

    # 2. Evaluate DistilBERT (from late_features[:, 1])
    text_probs = test_bundle["late_features"][:, 1].numpy()
    text_preds = (text_probs >= 0.50).astype(int)
    text_metrics = compute_metrics(y_true, text_preds, text_probs)

    # 3. Load & Evaluate Phase 3 Embedding Fusion MLP
    emb_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2).to(device)
    emb_ckpt = torch.load(ckpt_dir / "best_embedding_fusion_phase3.pt", map_location=device, weights_only=False)
    emb_model.load_state_dict(emb_ckpt["model_state_dict"])
    emb_model.eval()

    joint_embeddings = test_bundle["joint_embeddings"].to(device)
    with torch.no_grad():
        emb_logits = emb_model(joint_embeddings)
        emb_probs = F.softmax(emb_logits, dim=-1)[:, 1].cpu().numpy()
        emb_preds = (emb_probs >= 0.50).astype(int)
    emb_metrics = compute_metrics(y_true, emb_preds, emb_probs)

    # 4. Load & Evaluate Phase 3 Late Fusion
    late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2).to(device)
    late_ckpt = torch.load(ckpt_dir / "best_late_fusion_phase3.pt", map_location=device, weights_only=False)
    late_model.load_state_dict(late_ckpt["model_state_dict"])
    late_model.eval()

    late_features = test_bundle["late_features"].to(device)
    with torch.no_grad():
        late_logits = late_model(late_features)
        late_probs = F.softmax(late_logits, dim=-1)[:, 1].cpu().numpy()
        late_preds = (late_probs >= 0.50).astype(int)
    late_metrics = compute_metrics(y_true, late_preds, late_probs)

    # Save test predictions table
    df_preds = pd.DataFrame({
        "recording_id": rec_ids,
        "true_label": y_true,
        "audio_prob": audio_probs,
        "audio_pred": audio_preds,
        "text_prob": text_probs,
        "text_pred": text_preds,
        "emb_fusion_prob": emb_probs,
        "emb_fusion_pred": emb_preds,
        "late_fusion_prob": late_probs,
        "late_fusion_pred": late_preds,
    })
    df_preds.to_csv(out_dir / "phase3_test_predictions.csv", index=False)

    # =========================================================================
    # Modality Ablation Experiments
    # =========================================================================
    # Training bundle used to compute realistic neutral values (mean features)
    train_bundle = torch.load(bundle_dir / "train_bundle.pt", map_location="cpu", weights_only=False)
    mean_audio_emb = train_bundle["audio_embeddings"].mean(dim=0, keepdim=True).to(device)
    mean_text_emb = train_bundle["text_embeddings"].mean(dim=0, keepdim=True).to(device)
    audio_test_emb = test_bundle["audio_embeddings"].to(device)
    text_test_emb = test_bundle["text_embeddings"].to(device)

    # Ablation 1: Embedding Fusion - Neutralize Audio (replace audio with train mean)
    joint_no_audio = torch.cat([mean_audio_emb.expand(len(text_test_emb), -1), text_test_emb], dim=-1)
    with torch.no_grad():
        no_aud_emb_probs = F.softmax(emb_model(joint_no_audio), dim=-1)[:, 1].cpu().numpy()
        no_aud_emb_preds = (no_aud_emb_probs >= 0.50).astype(int)
    emb_no_audio_metrics = compute_metrics(y_true, no_aud_emb_preds, no_aud_emb_probs)

    # Ablation 2: Embedding Fusion - Neutralize Text (replace text with train mean)
    joint_no_text = torch.cat([audio_test_emb, mean_text_emb.expand(len(audio_test_emb), -1)], dim=-1)
    with torch.no_grad():
        no_txt_emb_probs = F.softmax(emb_model(joint_no_text), dim=-1)[:, 1].cpu().numpy()
        no_txt_emb_preds = (no_txt_emb_probs >= 0.50).astype(int)
    emb_no_text_metrics = compute_metrics(y_true, no_txt_emb_preds, no_txt_emb_probs)

    # Ablation 3: Late Fusion - Neutralize Audio (p_audio = 0.50, conf_audio = 0.50, recompute disagreement)
    late_no_audio = late_features.clone()
    neutral_p_audio = 0.50
    neutral_c_audio = 0.50
    late_no_audio[:, 0] = neutral_p_audio
    late_no_audio[:, 2] = neutral_c_audio
    late_no_audio[:, 4] = torch.abs(neutral_p_audio - late_no_audio[:, 1])
    with torch.no_grad():
        no_aud_late_probs = F.softmax(late_model(late_no_audio), dim=-1)[:, 1].cpu().numpy()
        no_aud_late_preds = (no_aud_late_probs >= 0.50).astype(int)
    late_no_audio_metrics = compute_metrics(y_true, no_aud_late_preds, no_aud_late_probs)

    # Ablation 4: Late Fusion - Neutralize Text (p_text = 0.50, conf_text = 0.50, recompute disagreement)
    late_no_text = late_features.clone()
    neutral_p_text = 0.50
    neutral_c_text = 0.50
    late_no_text[:, 1] = neutral_p_text
    late_no_text[:, 3] = neutral_c_text
    late_no_text[:, 4] = torch.abs(late_no_text[:, 0] - neutral_p_text)
    with torch.no_grad():
        no_txt_late_probs = F.softmax(late_model(late_no_text), dim=-1)[:, 1].cpu().numpy()
        no_txt_late_preds = (no_txt_late_probs >= 0.50).astype(int)
    late_no_text_metrics = compute_metrics(y_true, no_txt_late_preds, no_txt_late_probs)

    # Compile Summary Tables
    summary = {
        "Improved Audio CNN": audio_metrics,
        "Robust DistilBERT": text_metrics,
        "Phase 3 Embedding Fusion MLP": emb_metrics,
        "Phase 3 Confidence-Aware Late Fusion": late_metrics,
    }

    ablation_summary = {
        "Embedding Fusion (Full)": emb_metrics,
        "Embedding Fusion (Audio Neutralized)": emb_no_audio_metrics,
        "Embedding Fusion (Text Neutralized)": emb_no_text_metrics,
        "Late Fusion (Full)": late_metrics,
        "Late Fusion (Audio Neutralized)": late_no_audio_metrics,
        "Late Fusion (Text Neutralized)": late_no_text_metrics,
    }

    with open(out_dir / "phase3_test_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "phase3_ablation_metrics.json", "w") as f:
        json.dump(ablation_summary, f, indent=2)

    print("\n" + "=" * 90)
    print("PHASE 3 TEST SET MODEL COMPARISON (THRESHOLD = 0.50, N = 161)")
    print("=" * 90)
    comp_rows = []
    for name, m in summary.items():
        comp_rows.append({
            "Model": name,
            "Accuracy": f"{m['accuracy']*100:.2f}%",
            "Macro F1": f"{m['macro_f1']*100:.2f}%",
            "Scam Recall": f"{m['scam_recall']*100:.2f}% ({m['tp']}/{m['tp']+m['fn']})",
            "Legit Spec": f"{m['legit_specificity']*100:.2f}% ({m['tn']}/{m['tn']+m['fp']})",
            "Precision": f"{m['precision']*100:.2f}%",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "Brier": f"{m['brier_score']:.4f}",
            "TP": m["tp"],
            "FP": m["fp"],
            "TN": m["tn"],
            "FN": m["fn"],
        })
    print(pd.DataFrame(comp_rows).to_string(index=False))

    print("\n" + "=" * 90)
    print("PHASE 3 MODALITY ABLATION EXPERIMENTS")
    print("=" * 90)
    abl_rows = []
    for name, m in ablation_summary.items():
        abl_rows.append({
            "Configuration": name,
            "Accuracy": f"{m['accuracy']*100:.2f}%",
            "Macro F1": f"{m['macro_f1']*100:.2f}%",
            "Scam Recall": f"{m['scam_recall']*100:.2f}%",
            "Legit Spec": f"{m['legit_specificity']*100:.2f}%",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "Brier": f"{m['brier_score']:.4f}",
            "FP": m["fp"],
            "FN": m["fn"],
        })
    print(pd.DataFrame(abl_rows).to_string(index=False))


if __name__ == "__main__":
    main()

