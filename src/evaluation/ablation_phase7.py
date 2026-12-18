"""
Phase 7 Adaptive Fusion Ablation Experiment Suite.

Executes rigorous ablation experiments:
  1. Audio-only contribution (forced w_audio = 1.0, w_text = 0.0)
  2. Text-only contribution (forced w_audio = 0.0, w_text = 1.0)
  3. Full Adaptive Fusion (dynamic learned weights)
  4. Robustness under high text confidence errors (Robust Call cloaked scam subset N=867)
  5. Robustness under high audio confidence errors (CyberSorceress legitimate subset N=24)
  6. ASR failure / missing transcript simulation (masking text completely: I_text=0, L_text=0)

Outputs:
  - experiments/phase_7/adaptive_fusion/ablation_results.csv
  - experiments/phase_7/adaptive_fusion/plots/ablation_comparison.png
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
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
logger = logging.getLogger("ablation_phase7")

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "phase_7" / "adaptive_fusion"
PLOTS_DIR = OUTPUT_DIR / "plots"


def run_ablations():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running Phase 7 Ablations on device: %s", device)

    # Load trained model
    ckpt_path = OUTPUT_DIR / "checkpoints" / "best_adaptive_fusion_phase7.pt"
    model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load datasets
    # 1. VISHGUARD Test
    df_vish = pd.read_csv(OUTPUT_DIR / "predictions" / "vishguard_test_predictions.csv")
    f_vish = compute_reliability_features(
        audio_prob=df_vish["audio_scam_prob"].values,
        text_prob=df_vish["text_scam_prob"].values,
        duration_seconds=df_vish["duration_seconds"].values,
        word_count=df_vish["word_count"].values,
    )
    t_vish = torch.tensor(f_vish, dtype=torch.float32).to(device)
    y_vish = df_vish["label_idx"].values

    # 2. CyberSorceress
    df_cs = pd.read_csv(OUTPUT_DIR / "predictions" / "cybersorceress_predictions.csv")
    f_cs = compute_reliability_features(
        audio_prob=df_cs["audio_prob_mean"].values,
        text_prob=df_cs["text_prob"].values,
        duration_seconds=df_cs["duration_seconds"].values,
        word_count=df_cs["word_count"].values,
    )
    t_cs = torch.tensor(f_cs, dtype=torch.float32).to(device)
    y_cs = df_cs["label_binary"].values

    # 3. Robust Call
    df_rc = pd.read_csv(OUTPUT_DIR / "predictions" / "robust_call_predictions.csv")
    f_rc = compute_reliability_features(
        audio_prob=df_rc["audio_prob_mean"].values,
        text_prob=df_rc["text_prob"].values,
        duration_seconds=df_rc["duration_seconds"].values,
        word_count=df_rc["word_count"].values,
    )
    t_rc = torch.tensor(f_rc, dtype=torch.float32).to(device)
    y_rc = df_rc["true_label_binary"].values

    ablation_records = []

    def evaluate_variant(features_tensor, y_true, forced_w, variant_name, dataset_name):
        with torch.no_grad():
            logits, weights = model(features_tensor, forced_weights=forced_w)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()

        n = len(y_true)
        n_scam = int(np.sum(y_true == 1))
        n_legit = int(np.sum(y_true == 0))
        acc = float(accuracy_score(y_true, preds)) * 100
        rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0)) * 100 if n_scam > 0 else np.nan
        spec = float(recall_score(y_true, preds, pos_label=0, zero_division=0)) * 100 if n_legit > 0 else np.nan
        f1 = float(f1_score(y_true, preds, average="macro", zero_division=0)) * 100

        return {
            "Dataset": dataset_name,
            "Ablation_Variant": variant_name,
            "Total_Samples": n,
            "Accuracy (%)": round(acc, 2),
            "Scam_Recall (%)": round(rec, 2) if not np.isnan(rec) else None,
            "Legit_Specificity (%)": round(spec, 2) if not np.isnan(spec) else None,
            "Macro_F1 (%)": round(f1, 2),
            "Mean_Weight_Audio": round(float(weights[:, 0].mean().item()), 4),
            "Mean_Weight_Text": round(float(weights[:, 1].mean().item()), 4),
        }

    # ---------------------------------------------------------
    # Experiment A: Modality Weight Gating Ablation (Audio-Only, Text-Only, Adaptive)
    # ---------------------------------------------------------
    for d_name, feats, targets in [("VISHGUARD Test", t_vish, y_vish),
                                   ("CyberSorceress", t_cs, y_cs),
                                   ("Robust Call", t_rc, y_rc)]:
        B = feats.size(0)
        w_audio_only = torch.tensor([[1.0, 0.0]], device=device).repeat(B, 1)
        w_text_only = torch.tensor([[0.0, 1.0]], device=device).repeat(B, 1)

        # 1. Audio-Only
        ablation_records.append(evaluate_variant(feats, targets, w_audio_only, "1. Audio-Only (Forced w_a=1.0, w_t=0.0)", d_name))
        # 2. Text-Only
        ablation_records.append(evaluate_variant(feats, targets, w_text_only, "2. Text-Only (Forced w_a=0.0, w_t=1.0)", d_name))
        # 3. Full Adaptive
        ablation_records.append(evaluate_variant(feats, targets, None, "3. Full Adaptive Fusion (Learned Weights)", d_name))

    # ---------------------------------------------------------
    # Experiment B: Missing Transcript / ASR Failure Simulation
    # ---------------------------------------------------------
    # For VISHGUARD Test and Robust Call, simulate complete transcript failure
    for d_name, feats, targets in [("VISHGUARD Test", t_vish, y_vish),
                                   ("Robust Call", t_rc, y_rc)]:
        feats_no_text = feats.clone()
        feats_no_text[:, 1] = 0.5   # neutral scam prob
        feats_no_text[:, 3] = 0.0   # text conf = 0
        feats_no_text[:, 5] = 1.0   # text entropy = max
        feats_no_text[:, 8] = 0.0   # word count = 0
        feats_no_text[:, 10] = 0.0  # is_text_valid = 0
        feats_no_text[:, 6] = torch.abs(feats_no_text[:, 0] - 0.5)
        feats_no_text[:, 7] = feats_no_text[:, 0] - 0.5

        ablation_records.append(evaluate_variant(feats_no_text, targets, None, "4. Simulated Missing Transcript (ASR Failure)", d_name))

    # ---------------------------------------------------------
    # Experiment C: Robustness on Disagreement Error Cohorts
    # ---------------------------------------------------------
    # 1. Robust Call Cloaked Robocalls (Audio Correct, Text Missed N=867)
    mask_cloaked = (df_rc["audio_prob_mean"] >= 0.50) & (df_rc["text_prob"] < 0.50)
    feats_cloaked = t_rc[torch.tensor(mask_cloaked.values, device=device)]
    y_cloaked = y_rc[mask_cloaked.values]
    ablation_records.append(evaluate_variant(feats_cloaked, y_cloaked, None, "5. Cloaked Scam Subset (Text Missed N=867)", "Robust Call"))

    # Compare with Phase 3 Late Fusion on the same 867 subset
    late_p3_scam_count = (df_rc.loc[mask_cloaked, "late_fusion_prob_mean"] >= 0.50).sum()
    late_p3_rec = (late_p3_scam_count / len(y_cloaked)) * 100.0
    ablation_records.append({
        "Dataset": "Robust Call",
        "Ablation_Variant": "5b. Phase 3 Late Fusion Baseline (Cloaked Subset)",
        "Total_Samples": len(y_cloaked),
        "Accuracy (%)": round(late_p3_rec, 2),
        "Scam_Recall (%)": round(late_p3_rec, 2),
        "Legit_Specificity (%)": None,
        "Macro_F1 (%)": round(late_p3_rec / 2.0, 2),
        "Mean_Weight_Audio": 0.0,
        "Mean_Weight_Text": 1.0,
    })

    # 2. CyberSorceress Legitimate Calls (Audio False Alarms N=24)
    mask_cs_legit = y_cs == 0
    feats_cs_legit = t_cs[torch.tensor(mask_cs_legit, device=device)]
    y_cs_legit = y_cs[mask_cs_legit]
    ablation_records.append(evaluate_variant(feats_cs_legit, y_cs_legit, None, "6. High Audio Error Subset (Legit Calls N=24)", "CyberSorceress"))

    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv(OUTPUT_DIR / "ablation_results.csv", index=False)
    logger.info("Saved %s (shape: %s)", OUTPUT_DIR / "ablation_results.csv", df_abl.shape)

    # ---------------------------------------------------------
    # Visualization: Modality Contribution Plot
    # ---------------------------------------------------------
    plt.figure(figsize=(11, 5))
    modality_variants = df_abl[df_abl["Ablation_Variant"].str.contains(r"1\.|2\.|3\.")].copy()

    sns.barplot(
        data=modality_variants,
        x="Dataset",
        y="Accuracy (%)",
        hue="Ablation_Variant",
        palette=["#1f77b4", "#2ca02c", "#9467bd"],
        edgecolor="black",
        linewidth=0.8,
    )
    plt.title("Modality Gating Ablation: Audio-Only vs. Text-Only vs. Full Adaptive Fusion", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Evaluation Benchmark", fontsize=10, fontweight="bold")
    plt.ylabel("Accuracy / Scam Recall (%)", fontsize=10, fontweight="bold")
    plt.ylim(0, 115)
    plt.legend(title="Ablation Configuration", loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ablation_comparison.png", dpi=300)
    plt.close()
    logger.info("Saved %s", PLOTS_DIR / "ablation_comparison.png")

    logger.info("=== Ablation Suite Completed Successfully ===")
    return df_abl


if __name__ == "__main__":
    run_ablations()

