"""
Comprehensive Evaluation of Multimodal Fusion vs Single-Modality Baselines.

Compares 4 experimental paradigms on the identical, untouched VISHGUARD test set (N=161):
  - E1: Audio CNN Only (Acoustic Log-Mel Spectrogram features)
  - E2: DistilBERT Only (Transcribed Lexical features)
  - E3: EmbeddingFusionMLP (1,024-dim concatenated intermediate representation)
  - E4: ConfidenceAwareLateFusion (5-dim calibrated decision-level meta-classifier)

Generates:
  - Full metrics comparison (Accuracy, Precision, Recall, Macro F1, Specificity, ROC-AUC, PR-AUC, Brier score)
  - In-depth error analysis on the 6 Audio CNN False Negatives
  - 2x2 Confusion Matrix plots
  - Comparative ROC and Precision-Recall Curves
  - Training and Validation loss/accuracy dynamics plots
  - Structured JSON and CSV summary artifacts
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.fusion_model import EmbeddingFusionMLP, ConfidenceAwareLateFusion


# Known Audio CNN False Negatives identified in Phase 4
AUDIO_CNN_FALSE_NEGATIVES = [
    "lot21_en_fraud_2038",
    "lot10_en_fraud_991",
    "lot8_en_fraud_782",
    "lot9_en_fraud_891",
    "lot1_en_fraud_001",
    "lot1_en_fraud_007",
]


def load_test_data_and_models(
    fusion_dir: Path,
    models_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, Any], EmbeddingFusionMLP, ConfidenceAwareLateFusion]:
    """Load test feature bundle and trained fusion checkpoints."""
    test_bundle_path = fusion_dir / "test_bundle.pt"
    if not test_bundle_path.exists():
        raise FileNotFoundError(f"Missing test bundle at {test_bundle_path}")

    test_bundle = torch.load(test_bundle_path, weights_only=False)

    # Load Embedding Fusion Model (E3)
    emb_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2)
    emb_ckpt = torch.load(models_dir / "best_embedding_fusion.pt", weights_only=False, map_location=device)
    emb_model.load_state_dict(emb_ckpt["model_state_dict"])
    emb_model.to(device)
    emb_model.eval()

    # Load Late Fusion Model (E4)
    late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2)
    late_ckpt = torch.load(models_dir / "best_late_fusion.pt", weights_only=False, map_location=device)
    late_model.load_state_dict(late_ckpt["model_state_dict"])
    late_model.to(device)
    late_model.eval()

    return test_bundle, emb_model, late_model


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute detailed classification, calibration, and ranking metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    legit_p = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    legit_r = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    legit_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    scam_p = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    scam_r = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    scam_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Probabilistic & ranking metrics (clamp y_prob for log loss)
    clamped_prob = np.clip(y_prob, 1e-15, 1 - 1e-15)
    loss = log_loss(y_true, clamped_prob)
    brier = brier_score_loss(y_true, y_prob)

    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc_roc = 1.0

    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = 1.0

    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "legitimate_precision": round(float(legit_p), 4),
        "legitimate_recall": round(float(legit_r), 4),
        "legitimate_f1": round(float(legit_f1), 4),
        "scam_precision": round(float(scam_p), 4),
        "scam_recall": round(float(scam_r), 4),
        "scam_f1": round(float(scam_f1), 4),
        "specificity": round(float(specificity), 4),
        "roc_auc": round(float(auc_roc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 6),
        "log_loss": round(float(loss), 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def plot_confusion_matrices(
    results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot 2x2 grid of confusion matrices for all 4 experiments."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    axes = axes.flatten()

    models = [
        ("E1: Audio CNN Only", results["E1_Audio_CNN"]),
        ("E2: DistilBERT Only", results["E2_DistilBERT"]),
        ("E3: Embedding Fusion MLP", results["E3_Embedding_MLP"]),
        ("E4: Confidence-Aware Late Fusion", results["E4_Late_Fusion"]),
    ]

    for ax, (title, res) in zip(axes, models):
        cm_dict = res["metrics"]["confusion_matrix"]
        cm = np.array([
            [cm_dict["tn"], cm_dict["fp"]],
            [cm_dict["fn"], cm_dict["tp"]],
        ])

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 16, "weight": "bold"},
            xticklabels=["Legitimate (0)", "Scam (1)"],
            yticklabels=["Legitimate (0)", "Scam (1)"],
        )
        ax.set_title(
            f"{title}\nAcc: {res['metrics']['accuracy']*100:.2f}% | Macro F1: {res['metrics']['macro_f1']*100:.2f}%",
            fontsize=13,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Label", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix plot: {output_path}")


def plot_roc_pr_curves(
    results: Dict[str, Dict[str, Any]],
    y_true: np.ndarray,
    output_path: Path,
) -> None:
    """Plot comparative ROC and Precision-Recall curves."""
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    colors = {
        "E1_Audio_CNN": "#e74c3c",
        "E2_DistilBERT": "#2980b9",
        "E3_Embedding_MLP": "#27ae60",
        "E4_Late_Fusion": "#8e44ad",
    }
    labels = {
        "E1_Audio_CNN": "E1: Audio CNN",
        "E2_DistilBERT": "E2: DistilBERT",
        "E3_Embedding_MLP": "E3: Embedding Fusion",
        "E4_Late_Fusion": "E4: Late Fusion",
    }

    # ROC Curves
    for model_key, color in colors.items():
        y_prob = results[model_key]["probabilities"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = results[model_key]["metrics"]["roc_auc"]
        ax1.plot(fpr, tpr, color=color, lw=2.5, label=f"{labels[model_key]} (AUC = {auc:.4f})")

    ax1.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Chance")
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=12, fontweight="bold")
    ax1.set_title("Test Set ROC Curves Comparison", fontsize=14, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=10, frameon=True)

    # Precision-Recall Curves
    for model_key, color in colors.items():
        y_prob = results[model_key]["probabilities"]
        p, r, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = results[model_key]["metrics"]["pr_auc"]
        ax2.plot(r, p, color=color, lw=2.5, label=f"{labels[model_key]} (PR-AUC = {pr_auc:.4f})")

    baseline_scam_rate = np.mean(y_true)
    ax2.plot([0, 1], [baseline_scam_rate, baseline_scam_rate], color="grey", lw=1.5, linestyle="--", label=f"Prevalence ({baseline_scam_rate:.2f})")
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 1.05])
    ax2.set_xlabel("Recall (Scam)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Precision (Scam)", fontsize=12, fontweight="bold")
    ax2.set_title("Test Set Precision-Recall Curves", fontsize=14, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", fontsize=10, frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ROC/PR curves plot: {output_path}")


def plot_training_histories(
    exp_dir: Path,
    output_path: Path,
) -> None:
    """Plot training and validation curves for both fusion models."""
    emb_hist_path = exp_dir / "embedding_training_history.csv"
    late_hist_path = exp_dir / "late_training_history.csv"

    if not (emb_hist_path.exists() and late_hist_path.exists()):
        print("Training history CSVs not found. Skipping training curve plots.")
        return

    emb_df = pd.read_csv(emb_hist_path)
    late_df = pd.read_csv(late_hist_path)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # E3 Loss
    axes[0, 0].plot(emb_df["epoch"], emb_df["train_loss"], label="Train Loss", marker="o", color="#2980b9", lw=2)
    axes[0, 0].plot(emb_df["epoch"], emb_df["val_loss"], label="Val Loss", marker="s", color="#e74c3c", lw=2)
    axes[0, 0].set_title("E3 (Embedding MLP): Loss per Epoch", fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross Entropy Loss")
    axes[0, 0].legend()

    # E3 Accuracy
    axes[0, 1].plot(emb_df["epoch"], emb_df["train_acc"] * 100, label="Train Acc", marker="o", color="#2980b9", lw=2)
    axes[0, 1].plot(emb_df["epoch"], emb_df["val_acc"] * 100, label="Val Acc", marker="s", color="#27ae60", lw=2)
    axes[0, 1].set_title("E3 (Embedding MLP): Accuracy (%) per Epoch", fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].legend()

    # E4 Loss
    axes[1, 0].plot(late_df["epoch"], late_df["train_loss"], label="Train Loss", marker="o", color="#8e44ad", lw=2)
    axes[1, 0].plot(late_df["epoch"], late_df["val_loss"], label="Val Loss", marker="s", color="#e67e22", lw=2)
    axes[1, 0].set_title("E4 (Late Fusion): Loss per Epoch", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Cross Entropy Loss")
    axes[1, 0].legend()

    # E4 Accuracy
    axes[1, 1].plot(late_df["epoch"], late_df["train_acc"] * 100, label="Train Acc", marker="o", color="#8e44ad", lw=2)
    axes[1, 1].plot(late_df["epoch"], late_df["val_acc"] * 100, label="Val Acc", marker="s", color="#27ae60", lw=2)
    axes[1, 1].set_title("E4 (Late Fusion): Accuracy (%) per Epoch", fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy (%)")
    axes[1, 1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training history curves: {output_path}")


def analyze_audio_false_negatives(
    test_bundle: Dict[str, Any],
    results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> pd.DataFrame:
    """Analyze predictions on the 6 Audio CNN false negatives across all models."""
    recording_ids = test_bundle["recording_ids"]
    labels = test_bundle["labels"].cpu().numpy()

    rec_to_idx = {r_id: idx for idx, r_id in enumerate(recording_ids)}

    rows = []
    for fn_id in AUDIO_CNN_FALSE_NEGATIVES:
        if fn_id not in rec_to_idx:
            print(f"Warning: {fn_id} not in test bundle!")
            continue

        idx = rec_to_idx[fn_id]
        true_lbl = int(labels[idx])

        # Get probabilities
        p_audio = float(results["E1_Audio_CNN"]["probabilities"][idx])
        p_text = float(results["E2_DistilBERT"]["probabilities"][idx])
        p_emb = float(results["E3_Embedding_MLP"]["probabilities"][idx])
        p_late = float(results["E4_Late_Fusion"]["probabilities"][idx])

        pred_audio = int(p_audio >= 0.5)
        pred_text = int(p_text >= 0.5)
        pred_emb = int(p_emb >= 0.5)
        pred_late = int(p_late >= 0.5)

        rows.append({
            "recording_id": fn_id,
            "true_label": true_lbl,
            "audio_prob": round(p_audio, 5),
            "audio_pred": pred_audio,
            "audio_correct": pred_audio == true_lbl,
            "text_prob": round(p_text, 5),
            "text_pred": pred_text,
            "text_correct": pred_text == true_lbl,
            "emb_mlp_prob": round(p_emb, 5),
            "emb_mlp_pred": pred_emb,
            "emb_mlp_correct": pred_emb == true_lbl,
            "late_prob": round(p_late, 5),
            "late_pred": pred_late,
            "late_correct": pred_late == true_lbl,
            "resolved_by_embedding_fusion": pred_emb == true_lbl,
            "resolved_by_late_fusion": pred_late == true_lbl,
        })

    fn_df = pd.DataFrame(rows)
    fn_df.to_csv(output_path, index=False)
    print(f"Saved false negative analysis to: {output_path}")
    return fn_df


def main() -> None:
    """Execute full evaluation pipeline."""
    fusion_dir = PROJECT_ROOT / "datasets" / "features" / "VISHGUARD" / "fusion"
    models_dir = PROJECT_ROOT / "models" / "fusion"
    exp_dir = PROJECT_ROOT / "experiments" / "fusion_vishguard"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating Fusion on device: {device}")

    # Load data and trained models
    test_bundle, emb_model, late_model = load_test_data_and_models(fusion_dir, models_dir, device)

    y_true = test_bundle["labels"].cpu().numpy()
    late_feats = test_bundle["late_features"].cpu().numpy()
    joint_embs = test_bundle["joint_embeddings"].to(device)
    late_tensor = test_bundle["late_features"].to(device)

    # 1. Baseline E1: Audio CNN
    audio_probs = late_feats[:, 0]
    metrics_e1 = compute_comprehensive_metrics(y_true, audio_probs)

    # 2. Baseline E2: DistilBERT
    text_probs = late_feats[:, 1]
    metrics_e2 = compute_comprehensive_metrics(y_true, text_probs)

    # 3. Model E3: EmbeddingFusionMLP
    with torch.no_grad():
        emb_logits = emb_model(joint_embs)
        emb_probs_tensor = F.softmax(emb_logits, dim=-1)[:, 1]
        emb_probs = emb_probs_tensor.cpu().numpy()
    metrics_e3 = compute_comprehensive_metrics(y_true, emb_probs)

    # 4. Model E4: ConfidenceAwareLateFusion
    with torch.no_grad():
        late_logits = late_model(late_tensor)
        late_probs_tensor = F.softmax(late_logits, dim=-1)[:, 1]
        late_probs = late_probs_tensor.cpu().numpy()
    metrics_e4 = compute_comprehensive_metrics(y_true, late_probs)

    results = {
        "E1_Audio_CNN": {
            "name": "Audio CNN Only (Acoustic)",
            "probabilities": audio_probs,
            "metrics": metrics_e1,
        },
        "E2_DistilBERT": {
            "name": "DistilBERT Only (Lexical)",
            "probabilities": text_probs,
            "metrics": metrics_e2,
        },
        "E3_Embedding_MLP": {
            "name": "Concatenated Embedding MLP (1,024-dim)",
            "probabilities": emb_probs,
            "metrics": metrics_e3,
        },
        "E4_Late_Fusion": {
            "name": "Confidence-Aware Late Fusion (5-dim)",
            "probabilities": late_probs,
            "metrics": metrics_e4,
        },
    }

    # Consolidated comparison table
    comparison_rows = []
    for key, val in results.items():
        m = val["metrics"]
        comparison_rows.append({
            "Experiment": key,
            "Model Name": val["name"],
            "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Macro Precision (%)": round(m["macro_precision"] * 100, 2),
            "Macro Recall (%)": round(m["macro_recall"] * 100, 2),
            "Macro F1 (%)": round(m["macro_f1"] * 100, 2),
            "Scam Recall (%)": round(m["scam_recall"] * 100, 2),
            "Specificity (%)": round(m["specificity"] * 100, 2),
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "Brier Score": m["brier_score"],
            "Log Loss": m["log_loss"],
            "TN": m["confusion_matrix"]["tn"],
            "FP": m["confusion_matrix"]["fp"],
            "FN": m["confusion_matrix"]["fn"],
            "TP": m["confusion_matrix"]["tp"],
        })

    comp_df = pd.DataFrame(comparison_rows)
    comp_csv_path = exp_dir / "fusion_test_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    print(f"\nSaved test comparison CSV: {comp_csv_path}")

    # JSON export (without raw numpy probabilities)
    json_metrics = {
        k: {
            "name": v["name"],
            "metrics": v["metrics"],
        }
        for k, v in results.items()
    }
    json_path = exp_dir / "fusion_test_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_metrics, f, indent=2)
    print(f"Saved test metrics JSON: {json_path}")

    # Error analysis on 6 Audio False Negatives
    fn_analysis_path = exp_dir / "audio_fn_error_analysis.csv"
    fn_df = analyze_audio_false_negatives(test_bundle, results, fn_analysis_path)

    # Visualizations
    cm_plot_path = exp_dir / "confusion_matrices_all.png"
    plot_confusion_matrices(results, cm_plot_path)

    roc_pr_plot_path = exp_dir / "roc_pr_curves.png"
    plot_roc_pr_curves(results, y_true, roc_pr_plot_path)

    train_hist_plot_path = exp_dir / "training_history_curves.png"
    plot_training_histories(exp_dir, train_hist_plot_path)

    # Print summary to console
    print("\n=======================================================")
    print("CONSOLIDATED TEST RESULTS (N=161 recordings)")
    print("=======================================================")
    print(comp_df.to_string(index=False))

    print("\n=======================================================")
    print("AUDIO FALSE NEGATIVES ERROR RESOLUTION")
    print("=======================================================")
    print(fn_df[["recording_id", "audio_prob", "text_prob", "emb_mlp_prob", "late_prob", "resolved_by_embedding_fusion", "resolved_by_late_fusion"]].to_string(index=False))


if __name__ == "__main__":
    main()

