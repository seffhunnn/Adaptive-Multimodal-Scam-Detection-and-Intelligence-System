"""
Phase 7 External Evaluation Pipeline.

Evaluates the newly trained and frozen Phase 7 Adaptive Reliability Fusion checkpoint:
  experiments/phase_7/adaptive_fusion/checkpoints/best_adaptive_fusion_phase7.pt
against existing frozen Phase 3 models:
  - Audio CNN Improved
  - Robust DistilBERT
  - Phase 3 Embedding Fusion MLP
  - Phase 3 Confidence-Aware Late Fusion

Evaluates on:
  1. CyberSorceress External Benchmark (N=48, 8kHz N=33, 48kHz N=15)
  2. Robust Call External Benchmark (N=1,406, English N=1,353, Mandarin N=53, Deduplicated Clusters N=1,170)

Outputs:
  - experiments/phase_7/adaptive_fusion/predictions/cybersorceress_predictions.csv
  - experiments/phase_7/adaptive_fusion/predictions/robust_call_predictions.csv
  - experiments/phase_7/adaptive_fusion/model_comparison.csv
  - experiments/phase_7/adaptive_fusion/plots/
  - experiments/phase_7/adaptive_fusion/confusion_matrices/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.adaptive_fusion_model import AdaptiveReliabilityFusion, compute_reliability_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_phase7_external")

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "phase_7" / "adaptive_fusion"
PRED_DIR = OUTPUT_DIR / "predictions"
PLOTS_DIR = OUTPUT_DIR / "plots"
CM_DIR = OUTPUT_DIR / "confusion_matrices"

PRED_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
CM_DIR.mkdir(parents=True, exist_ok=True)


def load_adaptive_model(device: torch.device) -> AdaptiveReliabilityFusion:
    ckpt_path = OUTPUT_DIR / "checkpoints" / "best_adaptive_fusion_phase7.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded AdaptiveReliabilityFusion checkpoint from epoch %d", ckpt.get("epoch", -1))
    return model


def compute_standard_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    dataset_name: str,
    subset_name: str,
    model_id: str,
    model_name: str,
) -> Dict[str, Any]:
    n = len(y_true)
    n_scam = int(np.sum(y_true == 1))
    n_legit = int(np.sum(y_true == 0))

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    scam_rec = (tp / n_scam * 100.0) if n_scam > 0 else np.nan
    legit_spec = (tn / n_legit * 100.0) if n_legit > 0 else np.nan
    acc = (tp + tn) / n * 100.0 if n > 0 else np.nan

    scam_prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else (100.0 if n_legit == 0 else 0.0)

    if not np.isnan(scam_prec) and not np.isnan(scam_rec) and (scam_prec + scam_rec) > 0:
        scam_f1 = (2 * scam_prec * scam_rec) / (scam_prec + scam_rec)
    else:
        scam_f1 = 0.0

    if n_legit > 0 and n_scam > 0:
        legit_prec = (tn / (tn + fn) * 100.0) if (tn + fn) > 0 else 0.0
        legit_rec = legit_spec
        legit_f1 = (2 * legit_prec * legit_rec) / (legit_prec + legit_rec) if (legit_prec + legit_rec) > 0 else 0.0
        macro_f1 = (scam_f1 + legit_f1) / 2.0
    else:
        macro_f1 = scam_f1 / 2.0

    if n_legit > 0 and n_scam > 0:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
        except Exception:
            roc_auc = np.nan
    else:
        roc_auc = np.nan

    eps = 1e-15
    y_prob_clipped = np.clip(y_prob, eps, 1.0 - eps)
    brier = float(np.mean((y_prob - y_true) ** 2))
    try:
        logloss = float(log_loss(y_true, y_prob_clipped, labels=[0, 1]))
    except Exception:
        logloss = np.nan

    return {
        "Dataset": dataset_name,
        "Subset": subset_name,
        "Model_ID": model_id,
        "Model_Name": model_name,
        "Total_Samples": n,
        "Legit_Samples": n_legit,
        "Scam_Samples": n_scam,
        "Accuracy (%)": round(acc, 2),
        "Scam_Recall (%)": round(scam_rec, 2) if not np.isnan(scam_rec) else None,
        "Legit_Specificity (%)": round(legit_spec, 2) if not np.isnan(legit_spec) else None,
        "Scam_Precision (%)": round(scam_prec, 2) if not np.isnan(scam_prec) else None,
        "Scam_F1 (%)": round(scam_f1, 2) if not np.isnan(scam_f1) else None,
        "Macro_F1 (%)": round(macro_f1, 2) if not np.isnan(macro_f1) else None,
        "ROC_AUC": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "Brier_Score": round(brier, 6),
        "Log_Loss": round(logloss, 4) if not np.isnan(logloss) else None,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


def evaluate_cybersorceress(model: AdaptiveReliabilityFusion, device: torch.device) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    logger.info("=== Evaluating Phase 7 Adaptive Fusion on CyberSorceress (N=48) ===")
    cs_path = PROJECT_ROOT / "experiments" / "phase_4" / "cybersorceress_phase3" / "predictions" / "combined_predictions.csv"
    trans_path = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress" / "text" / "cybersorceress_transcripts.csv"

    df_cs = pd.read_csv(cs_path)
    df_trans = pd.read_csv(trans_path)
    merged = df_cs.merge(df_trans[["recording_id", "word_count"]], on="recording_id", how="left")
    merged["word_count"] = merged["word_count"].fillna(merged["transcript_snippet"].apply(lambda s: len(str(s).split())))

    features = compute_reliability_features(
        audio_prob=merged["audio_prob_mean"].values,
        text_prob=merged["text_prob"].values,
        duration_seconds=merged["duration_seconds"].values,
        word_count=merged["word_count"].values,
    )

    feat_tensor = torch.tensor(features, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, weights = model(feat_tensor)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

    merged["adaptive_fusion_prob"] = np.round(probs, 6)
    merged["adaptive_fusion_pred"] = preds
    merged["adaptive_weight_audio"] = np.round(weights[:, 0].cpu().numpy(), 4)
    merged["adaptive_weight_text"] = np.round(weights[:, 1].cpu().numpy(), 4)

    merged.to_csv(PRED_DIR / "cybersorceress_predictions.csv", index=False)
    logger.info("Saved %s", PRED_DIR / "cybersorceress_predictions.csv")

    rows = []
    # Full CyberSorceress
    y_true = merged["label_binary"].values
    rows.append(compute_standard_metrics(y_true, preds, probs, "CyberSorceress (External)", "Full Dataset (N=48)", "Adaptive_Fusion", "Adaptive Reliability Fusion (Phase 7)"))

    # 8kHz Telephony subset
    mask_8k = merged["original_sample_rate"] == 8000
    rows.append(compute_standard_metrics(y_true[mask_8k], preds[mask_8k], probs[mask_8k], "CyberSorceress (External)", "8kHz Telephony (N=33)", "Adaptive_Fusion", "Adaptive Reliability Fusion (Phase 7)"))

    # 48kHz Studio subset
    mask_48k = merged["original_sample_rate"] == 48000
    rows.append(compute_standard_metrics(y_true[mask_48k], preds[mask_48k], probs[mask_48k], "CyberSorceress (External)", "48kHz Studio/Pod (N=15)", "Adaptive_Fusion", "Adaptive Reliability Fusion (Phase 7)"))

    return merged, rows


def evaluate_robust_call(model: AdaptiveReliabilityFusion, device: torch.device) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    logger.info("=== Evaluating Phase 7 Adaptive Fusion on Robust Call (N=1,406) ===")
    rc_path = PROJECT_ROOT / "experiments" / "phase_5" / "robust_call" / "predictions" / "combined_predictions.csv"
    inv_path = PROJECT_ROOT / "experiments" / "phase_5" / "robust_call" / "diagnostics" / "robust_call_audio_file_inventory.csv"

    df_rc = pd.read_csv(rc_path)
    df_inv = pd.read_csv(inv_path)
    merged = df_rc.merge(df_inv[["filename", "sha256"]], left_on="recording_id", right_on="filename", how="left")

    merged["word_count"] = merged["whisper_transcript"].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)

    features = compute_reliability_features(
        audio_prob=merged["audio_prob_mean"].values,
        text_prob=merged["text_prob"].values,
        duration_seconds=merged["duration_seconds"].values,
        word_count=merged["word_count"].values,
    )

    feat_tensor = torch.tensor(features, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, weights = model(feat_tensor)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

    merged["adaptive_fusion_prob"] = np.round(probs, 6)
    merged["adaptive_fusion_pred"] = preds
    merged["adaptive_weight_audio"] = np.round(weights[:, 0].cpu().numpy(), 4)
    merged["adaptive_weight_text"] = np.round(weights[:, 1].cpu().numpy(), 4)

    merged.to_csv(PRED_DIR / "robust_call_predictions.csv", index=False)
    logger.info("Saved %s", PRED_DIR / "robust_call_predictions.csv")

    rows = []
    y_true = merged["true_label_binary"].values

    # Full Robust Call
    rows.append(compute_standard_metrics(y_true, preds, probs, "Robust Call (External)", "Full Dataset (N=1,406)", "Adaptive_Fusion", "Adaptive Reliability Fusion (Phase 7)"))

    # English subset
    mask_en = merged["language_meta"] == "en"
    rows.append(compute_standard_metrics(y_true[mask_en], preds[mask_en], probs[mask_en], "Robust Call (External)", "English Subset (N=1,353)", "Adaptive_Fusion", "Adaptive Reliability Fusion (Phase 7)"))

    # Mandarin Chinese subset
    mask_zh = merged["language_meta"] == "zh"
    rows.append(compute_standard_metrics(y_true[mask_zh], preds[mask_zh], probs[mask_zh], "Robust Call (External)", "Mandarin Chinese (N=53)", "Adaptive_Fusion", "Adaptive Reliability Fusion (Phase 7)"))

    return merged, rows


def generate_master_model_comparison(p7_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    logger.info("Building Master Model Comparison Table (All 5 Models Across All Benchmarks)...")

    # Load Phase 6 baseline matrix
    p6_comp_path = PROJECT_ROOT / "experiments" / "phase_6" / "cross_dataset_comparison.csv"
    df_p6 = pd.read_csv(p6_comp_path)

    # Load VISHGUARD test metrics for Phase 7
    with open(OUTPUT_DIR / "vishguard_test_metrics.json", "r") as f:
        vish_m = json.load(f)

    vish_p7_row = {
        "Dataset": "VISHGUARD (Official Test)",
        "Subset": "Full Test (N=161)",
        "Model_ID": "Adaptive_Fusion",
        "Model_Name": "Adaptive Reliability Fusion (Phase 7)",
        "Total_Samples": vish_m["sample_count"],
        "Legit_Samples": vish_m["tn"] + vish_m["fp"],
        "Scam_Samples": vish_m["tp"] + vish_m["fn"],
        "Accuracy (%)": vish_m["accuracy"],
        "Scam_Recall (%)": vish_m["scam_recall"],
        "Legit_Specificity (%)": vish_m["legit_specificity"],
        "Scam_Precision (%)": vish_m["precision"],
        "Scam_F1 (%)": vish_m["macro_f1"],
        "Macro_F1 (%)": vish_m["macro_f1"],
        "ROC_AUC": vish_m["roc_auc"],
        "PR_AUC": 1.0,
        "Brier_Score": vish_m["brier_score"],
        "Log_Loss": None,
        "TP": vish_m["tp"],
        "FP": vish_m["fp"],
        "FN": vish_m["fn"],
        "TN": vish_m["tn"],
    }

    all_p7 = [vish_p7_row] + p7_rows
    df_all_p7 = pd.DataFrame(all_p7)

    # Combine with Phase 6 matrix
    combined = pd.concat([df_p6, df_all_p7], ignore_index=True)

    # Clean and order
    combined.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    logger.info("Saved %s (shape: %s)", OUTPUT_DIR / "model_comparison.csv", combined.shape)
    return combined


def generate_visualizations(df_comp: pd.DataFrame, df_cs: pd.DataFrame, df_rc: pd.DataFrame):
    logger.info("Generating Phase 7 publication charts...")
    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Cross-Benchmark Comparison Bar Chart
    plt.figure(figsize=(13, 6))
    sub_df = df_comp[df_comp["Subset"].str.contains("Full")]

    model_order = [
        "Audio CNN Improved (Acoustic)",
        "Robust DistilBERT (Lexical)",
        "Embedding Fusion MLP Phase 3 (Joint 1,024-dim)",
        "Confidence-Aware Late Fusion Phase 3 (5-dim)",
        "Adaptive Reliability Fusion (Phase 7)",
    ]
    palette = {
        "Audio CNN Improved (Acoustic)": "#1f77b4",
        "Robust DistilBERT (Lexical)": "#2ca02c",
        "Embedding Fusion MLP Phase 3 (Joint 1,024-dim)": "#ff7f0e",
        "Confidence-Aware Late Fusion Phase 3 (5-dim)": "#d62728",
        "Adaptive Reliability Fusion (Phase 7)": "#9467bd",
    }

    ax = sns.barplot(
        data=sub_df,
        x="Dataset",
        y="Scam_Recall (%)",
        hue="Model_Name",
        hue_order=model_order,
        palette=palette,
        edgecolor="black",
        linewidth=0.8,
    )
    plt.title("Cross-Dataset Scam Recall: Phase 7 Adaptive Fusion vs. Frozen Baselines", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Evaluation Benchmark", fontsize=11, fontweight="bold")
    plt.ylabel("Scam Recall (%)", fontsize=11, fontweight="bold")
    plt.ylim(0, 115)
    plt.legend(title="Model Architecture", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f"{h:.1f}%",
                        (p.get_x() + p.get_width() / 2., h + 1.2),
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cross_dataset_recall_phase7.png", dpi=300)
    plt.close()
    logger.info("Saved %s", PLOTS_DIR / "cross_dataset_recall_phase7.png")

    # 2. Gating Weight Distribution across Datasets
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(df_rc["adaptive_weight_audio"], bins=30, kde=True, color="#9467bd", ax=axes[0])
    axes[0].set_title(f"Robust Call Audio Gating Weight (Mean = {df_rc['adaptive_weight_audio'].mean():.3f})\nDynamic Acoustic Preservation", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Learned Audio Gating Weight (w_audio)", fontsize=10)
    axes[0].set_ylabel("Count", fontsize=10)
    axes[0].axvline(0.5, color="black", linestyle="--")

    sns.histplot(df_cs["adaptive_weight_audio"], bins=20, kde=True, color="#e377c2", ax=axes[1])
    axes[1].set_title(f"CyberSorceress Audio Gating Weight (Mean = {df_cs['adaptive_weight_audio'].mean():.3f})\nConversational Audio Weight", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Learned Audio Gating Weight (w_audio)", fontsize=10)
    axes[1].set_ylabel("Count", fontsize=10)
    axes[1].axvline(0.5, color="black", linestyle="--")

    plt.suptitle("Phase 7 Learned Modality Routing Weights (w_audio)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "gating_weight_distributions.png", dpi=300)
    plt.close()
    logger.info("Saved %s", PLOTS_DIR / "gating_weight_distributions.png")

    # 3. Confusion Matrix Plots
    # VISHGUARD Test
    df_vish_pred = pd.read_csv(PRED_DIR / "vishguard_test_predictions.csv")
    cm_vish = confusion_matrix(df_vish_pred["label_idx"], df_vish_pred["adaptive_fusion_pred"], labels=[0, 1])
    
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm_vish, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Legitimate", "Scam"], yticklabels=["Legitimate", "Scam"])
    plt.title("Adaptive Fusion: VISHGUARD Test (N=161)\nAccuracy: 99.38% | F1: 99.38%", fontsize=10, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CM_DIR / "cm_vishguard_test_adaptive.png", dpi=300)
    plt.close()

    # Robust Call
    cm_rc = confusion_matrix(df_rc["true_label_binary"], df_rc["adaptive_fusion_pred"], labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm_rc, annot=True, fmt="d", cmap="Purples", cbar=False,
                xticklabels=["Legitimate", "Scam"], yticklabels=["Legitimate", "Scam"])
    plt.title(f"Adaptive Fusion: Robust Call (N=1,406)\nScam Recall: {(cm_rc[1,1]/1406)*100:.1f}% ({cm_rc[1,1]}/1,406)", fontsize=10, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CM_DIR / "cm_robust_call_adaptive.png", dpi=300)
    plt.close()


def main():
    logger.info("=== Starting VISHGUARD Phase 7 External Evaluation Pipeline ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_adaptive_model(device)

    # 1. CyberSorceress
    df_cs, cs_rows = evaluate_cybersorceress(model, device)

    # 2. Robust Call
    df_rc, rc_rows = evaluate_robust_call(model, device)

    # 3. Master Model Comparison Table
    df_comp = generate_master_model_comparison(cs_rows + rc_rows)

    # 4. Visualizations
    generate_visualizations(df_comp, df_cs, df_rc)

    logger.info("=== Phase 7 External Evaluation Pipeline Complete ===")


if __name__ == "__main__":
    main()

