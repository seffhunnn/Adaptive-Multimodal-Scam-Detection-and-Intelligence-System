"""
VISHGUARD Phase 4B: CyberSorceress Zero-Shot External Evaluation with Phase 3 Checkpoints.

Evaluates 4 latest Phase 3 models:
  1. Audio CNN: experiments/phase_9_3/checkpoints/best_audio_cnn_improved.pt (Active-Frame Masked Pooling)
  2. Robust DistilBERT: experiments/phase_9_3/checkpoints/distilbert_robust/
  3. Embedding Fusion MLP: experiments/phase_3/checkpoints/best_embedding_fusion_phase3.pt
  4. Confidence-Aware Late Fusion: experiments/phase_3/checkpoints/best_late_fusion_phase3.pt

Pipeline details:
  - Audio: Multi-format decode (SoundFile / PyAV), stereo-to-mono downmix, 16 kHz sinc resample (soxr_vhq).
  - Feature: Standard 128-band Log-Mel spectrograms [1, 128, 2320] with active bounds [0, unpadded_frames].
  - ASR: Local faster-whisper on CUDA.
  - Text: AutoTokenizer max_length=128, truncation=True.
  - Fusion: Intermediate joint 1,024-dim and decision-level 5-dim meta-classifier.
  - Aggregation: Arithmetic mean across windows.
  - Threshold: Strictly fixed at 0.50 (zero recalibration).

Outputs to: experiments/phase_4/cybersorceress_phase3/
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.cnn_model import AudioScamCNN
from src.text.distilbert_model import DistilBertScamClassifier
from src.fusion.fusion_model import EmbeddingFusionMLP, ConfidenceAwareLateFusion
from backend.services.audio_service import get_audio_service
from backend.services.asr_service import get_asr_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("phase4b_cybersorceress")


def get_file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = len(y_true)

    acc = float(accuracy_score(y_true, y_pred)) * 100
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0)) * 100
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0)) * 100
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100

    scam_p = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100 if 1 in y_true else 0.0
    scam_r = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100 if 1 in y_true else 0.0
    scam_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100 if 1 in y_true else 0.0
    specificity = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)) * 100 if 0 in y_true else 0.0

    has_both_classes = len(np.unique(y_true)) > 1
    if has_both_classes:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            roc_auc = np.nan
        try:
            pr_auc = float(average_precision_score(y_true, y_prob))
        except Exception:
            pr_auc = np.nan
        clipped_prob = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
        ll = float(log_loss(y_true, clipped_prob, labels=[0, 1]))
    else:
        roc_auc = np.nan
        pr_auc = np.nan
        ll = np.nan

    brier = float(brier_score_loss(y_true, y_prob))

    return {
        "Total_Samples": int(total),
        "Accuracy (%)": round(acc, 2),
        "Macro_Precision (%)": round(macro_p, 2),
        "Macro_Recall (%)": round(macro_r, 2),
        "Macro_F1 (%)": round(macro_f1, 2),
        "Scam_Precision (%)": round(scam_p, 2),
        "Scam_Recall (%)": round(scam_r, 2),
        "Scam_F1 (%)": round(scam_f1, 2),
        "Specificity (%)": round(specificity, 2),
        "ROC_AUC": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "PR_AUC": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "Brier_Score": round(brier, 6),
        "Log_Loss": round(ll, 6) if not np.isnan(ll) else None,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def plot_confusion_matrices(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    subset_name: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(preds_dict), figsize=(5 * len(preds_dict), 4.2))
    if len(preds_dict) == 1:
        axes = [axes]

    labels = ["Legit (0)", "Scam (1)"]
    for ax, (model_name, y_pred) in zip(axes, preds_dict.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_title(f"{model_name}\n({subset_name})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved confusion matrix plot to: %s", output_path)


def plot_roc_pr_curves(
    y_true: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = {"Audio CNN": "#1f77b4", "DistilBERT": "#ff7f0e", "Embedding Fusion": "#2ca02c", "Late Fusion": "#d62728"}

    # ROC
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Guess (AUC = 0.50)")
    for name, probs in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax_roc.plot(fpr, tpr, color=colors.get(name, "blue"), lw=2, label=f"{name} (AUC = {auc:.4f})")
    ax_roc.set_title("Receiver Operating Characteristic (ROC) — Full Dataset", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate (Scam Recall)", fontsize=11)
    ax_roc.grid(True, linestyle="--", alpha=0.5)
    ax_roc.legend(loc="lower right", fontsize=10)

    # PR
    base_rate = np.mean(y_true)
    ax_pr.plot([0, 1], [base_rate, base_rate], "k--", alpha=0.6, label=f"Base Rate ({base_rate:.2f})")
    for name, probs in probs_dict.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax_pr.plot(rec, prec, color=colors.get(name, "blue"), lw=2, label=f"{name} (AP = {ap:.4f})")
    ax_pr.set_title("Precision-Recall (PR) Curve — Full Dataset", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall (Scam Recall)", fontsize=11)
    ax_pr.set_ylabel("Precision (Scam Precision)", fontsize=11)
    ax_pr.grid(True, linestyle="--", alpha=0.5)
    ax_pr.legend(loc="lower left", fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved ROC/PR curves to: %s", output_path)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Initializing CyberSorceress Phase 4B evaluation on device: %s", device)

    # Output paths
    out_dir = PROJECT_ROOT / "experiments" / "phase_4" / "cybersorceress_phase3"
    preds_dir = out_dir / "predictions"
    cm_dir = out_dir / "confusion_matrices"
    diag_dir = out_dir / "diagnostics"
    for d in [preds_dir, cm_dir, diag_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Checkpoint paths
    audio_ckpt_path = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints" / "best_audio_cnn_improved.pt"
    text_ckpt_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints" / "distilbert_robust"
    text_weights_path = text_ckpt_dir / "pytorch_model.bin"
    emb_ckpt_path = PROJECT_ROOT / "experiments" / "phase_3" / "checkpoints" / "best_embedding_fusion_phase3.pt"
    late_ckpt_path = PROJECT_ROOT / "experiments" / "phase_3" / "checkpoints" / "best_late_fusion_phase3.pt"

    for p in [audio_ckpt_path, text_weights_path, emb_ckpt_path, late_ckpt_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required Phase 3 checkpoint missing: {p}")

    ckpt_validation = {
        "audio_cnn": {
            "path": str(audio_ckpt_path.relative_to(PROJECT_ROOT)),
            "sha256": get_file_hash(audio_ckpt_path),
            "size_bytes": audio_ckpt_path.stat().st_size,
            "architecture": "AudioScamCNN (Active-Frame Masked Pooling)",
        },
        "distilbert": {
            "path": str(text_weights_path.relative_to(PROJECT_ROOT)),
            "sha256": get_file_hash(text_weights_path),
            "size_bytes": text_weights_path.stat().st_size,
            "architecture": "DistilBertScamClassifier (Robust Phase 9.3)",
        },
        "embedding_fusion": {
            "path": str(emb_ckpt_path.relative_to(PROJECT_ROOT)),
            "sha256": get_file_hash(emb_ckpt_path),
            "size_bytes": emb_ckpt_path.stat().st_size,
            "architecture": "EmbeddingFusionMLP (1,024 -> 256 -> 64 -> 2, Phase 3)",
        },
        "late_fusion": {
            "path": str(late_ckpt_path.relative_to(PROJECT_ROOT)),
            "sha256": get_file_hash(late_ckpt_path),
            "size_bytes": late_ckpt_path.stat().st_size,
            "architecture": "ConfidenceAwareLateFusion (5 -> 16 -> 2, Phase 3)",
        },
    }
    with open(diag_dir / "checkpoint_validation.json", "w") as f:
        json.dump(ckpt_validation, f, indent=2)
    logger.info("Saved checkpoint validation report.")

    # Load Models
    logger.info("Loading 4 Phase 3 model checkpoints...")
    # 1. Audio CNN
    audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(device)
    audio_ckpt = torch.load(audio_ckpt_path, map_location=device, weights_only=False)
    audio_model.load_state_dict(audio_ckpt["model_state_dict"])
    audio_model.eval()

    # 2. DistilBERT
    tokenizer = AutoTokenizer.from_pretrained(str(text_ckpt_dir))
    text_model = DistilBertScamClassifier(num_classes=2).to(device)
    text_state = torch.load(text_weights_path, map_location=device, weights_only=False)
    text_model.load_state_dict(text_state)
    text_model.eval()

    # 3. Embedding Fusion
    emb_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2).to(device)
    emb_ckpt = torch.load(emb_ckpt_path, map_location=device, weights_only=False)
    emb_model.load_state_dict(emb_ckpt["model_state_dict"])
    emb_model.eval()

    # 4. Late Fusion
    late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2).to(device)
    late_ckpt = torch.load(late_ckpt_path, map_location=device, weights_only=False)
    late_model.load_state_dict(late_ckpt["model_state_dict"])
    late_model.eval()

    # Initialize Services
    audio_svc = get_audio_service()
    asr_svc = get_asr_service()

    # Resolve recordings from manifest
    master_manifest_path = PROJECT_ROOT / "datasets" / "processed" / "CyberSorceress" / "cybersorceress_manifest.csv"
    manifest_df = pd.read_csv(master_manifest_path)
    logger.info("Processing %d CyberSorceress recordings...", len(manifest_df))

    # ASR Cache file to avoid redundant recomputations if interrupted
    asr_cache_path = diag_dir / "cybersorceress_whisper_transcripts.json"
    asr_cache: Dict[str, Dict[str, Any]] = {}
    if asr_cache_path.exists():
        try:
            with open(asr_cache_path, "r", encoding="utf-8") as f:
                asr_cache = json.load(f)
            logger.info("Loaded %d cached Whisper transcripts.", len(asr_cache))
        except Exception:
            asr_cache = {}

    recording_records: List[Dict[str, Any]] = []
    window_records: List[Dict[str, Any]] = []

    for idx, row in manifest_df.iterrows():
        rid = row["recording_id"]
        label_str = row["label"]
        label_bin = int(row["label_binary"])
        orig_sr = int(row["original_sample_rate"])

        # Locate audio file
        raw_audio_candidates = [
            PROJECT_ROOT / "datasets" / "raw" / "cybersorceress_scam_call" / "audio" / label_str / Path(row["original_audio_path"]).name,
            PROJECT_ROOT / "datasets" / "raw" / "CyberSorceress" / "audio" / label_str / Path(row["original_audio_path"]).name,
            PROJECT_ROOT / row["processed_audio_path"],
        ]
        audio_file: Optional[Path] = None
        for cand in raw_audio_candidates:
            if cand.exists():
                audio_file = cand
                break
        if audio_file is None:
            raise FileNotFoundError(f"Could not locate audio for recording {rid}")

        with open(audio_file, "rb") as f:
            audio_bytes = f.read()

        # Step 1: Preprocess Audio using AudioService (mono downmix, 16 kHz sinc resample, windowing)
        window_tensors, window_meta, duration = audio_svc.process_audio(audio_bytes, audio_file.suffix)
        num_windows = len(window_tensors)

        stacked_windows = torch.stack(window_tensors, dim=0).to(device)
        bounds_list = [[0, int(m.get("unpadded_frames", 2320))] for m in window_meta]
        stacked_bounds = torch.tensor(bounds_list, dtype=torch.long, device=device)

        # Step 2: Audio CNN Inference with Active-Frame Masked Pooling
        with torch.no_grad():
            a_logits = audio_model(stacked_windows, lengths=stacked_bounds)
            a_probs = F.softmax(a_logits, dim=-1)[:, 1].cpu().tolist()
            a_embs = audio_model.extract_features(stacked_windows, lengths=stacked_bounds)  # [W, 256]

        a_mean_prob = float(np.mean(a_probs))
        a_max_prob = float(np.max(a_probs))

        # Step 3: Local Whisper ASR Transcription
        if rid in asr_cache:
            transcript = asr_cache[rid]["transcript"]
            detected_lang = asr_cache[rid]["detected_language"]
            lang_prob = asr_cache[rid]["language_prob"]
        else:
            asr_res = asr_svc.transcribe(audio_bytes, audio_file.suffix)
            transcript = asr_res.transcript
            detected_lang = asr_res.detected_language
            lang_prob = asr_res.language_probability
            asr_cache[rid] = {
                "transcript": transcript,
                "detected_language": detected_lang,
                "language_prob": lang_prob,
            }
            with open(asr_cache_path, "w", encoding="utf-8") as f:
                json.dump(asr_cache, f, indent=2)

        # Step 4: Tokenize & Text Model Inference
        encoded = tokenizer(
            transcript,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        t_ids = encoded["input_ids"].to(device)
        t_mask = encoded["attention_mask"].to(device)

        with torch.no_grad():
            t_out = text_model(t_ids, t_mask)
            t_logits = t_out["logits"]
            t_prob = float(F.softmax(t_logits, dim=-1)[0, 1].item())
            t_emb = text_model.extract_features(t_ids, t_mask)  # [1, 768]

        # Step 5: Intermediate Embedding Fusion MLP
        expanded_t_emb = t_emb.repeat(num_windows, 1)  # [W, 768]
        joint_emb = torch.cat([a_embs, expanded_t_emb], dim=-1)  # [W, 1024]
        with torch.no_grad():
            e_logits = emb_model(joint_emb)
            e_probs = F.softmax(e_logits, dim=-1)[:, 1].cpu().tolist()
        e_mean_prob = float(np.mean(e_probs))
        e_max_prob = float(np.max(e_probs))

        # Step 6: Confidence-Aware Late Fusion
        late_features_list = []
        for w_p in a_probs:
            a_conf = max(w_p, 1.0 - w_p)
            t_conf = max(t_prob, 1.0 - t_prob)
            disagree = abs(w_p - t_prob)
            late_features_list.append([w_p, t_prob, a_conf, t_conf, disagree])
        late_tensor = torch.tensor(late_features_list, dtype=torch.float32, device=device)
        with torch.no_grad():
            l_logits = late_model(late_tensor)
            l_probs = F.softmax(l_logits, dim=-1)[:, 1].cpu().tolist()
        l_mean_prob = float(np.mean(l_probs))
        l_max_prob = float(np.max(l_probs))

        # Record window predictions
        for w_i, (ap, ep, lp, m) in enumerate(zip(a_probs, e_probs, l_probs, window_meta)):
            window_records.append({
                "recording_id": rid,
                "window_index": w_i,
                "total_windows": num_windows,
                "start_sec": m["start_sec"],
                "end_sec": m["end_sec"],
                "is_padded": m["is_padded"],
                "unpadded_frames": m["unpadded_frames"],
                "label": label_str,
                "label_binary": label_bin,
                "audio_prob": round(ap, 6),
                "text_prob": round(t_prob, 6),
                "embedding_fusion_prob": round(ep, 6),
                "late_fusion_prob": round(lp, 6),
                "audio_pred": int(ap >= 0.50),
                "text_pred": int(t_prob >= 0.50),
                "embedding_fusion_pred": int(ep >= 0.50),
                "late_fusion_pred": int(lp >= 0.50),
            })

        # Record recording-level summary
        recording_records.append({
            "recording_id": rid,
            "label": label_str,
            "label_binary": label_bin,
            "original_sample_rate": orig_sr,
            "duration_seconds": round(duration, 2),
            "window_count": num_windows,
            "detected_language": detected_lang,
            "transcript_snippet": (transcript[:120] + "...") if len(transcript) > 120 else transcript,
            # Audio
            "audio_prob_mean": round(a_mean_prob, 6),
            "audio_prob_max": round(a_max_prob, 6),
            "audio_pred": int(a_mean_prob >= 0.50),
            # Text
            "text_prob": round(t_prob, 6),
            "text_pred": int(t_prob >= 0.50),
            # Embedding Fusion
            "embedding_fusion_prob_mean": round(e_mean_prob, 6),
            "embedding_fusion_prob_max": round(e_max_prob, 6),
            "embedding_fusion_pred": int(e_mean_prob >= 0.50),
            # Late Fusion
            "late_fusion_prob_mean": round(l_mean_prob, 6),
            "late_fusion_prob_max": round(l_max_prob, 6),
            "late_fusion_pred": int(l_mean_prob >= 0.50),
            # Modality Disagreement
            "disagreement": round(abs(a_mean_prob - t_prob), 6),
            "both_modalities_agree": int((a_mean_prob >= 0.50) == (t_prob >= 0.50)),
        })
        logger.info(
            "[%02d/48] %s (%s, %dHz, %.1fs) -> Audio: %.4f, Text: %.4f, EmbFus: %.4f, LateFus: %.4f",
            idx + 1, rid, label_str, orig_sr, duration, a_mean_prob, t_prob, e_mean_prob, l_mean_prob,
        )

    df_recordings = pd.DataFrame(recording_records)
    df_windows = pd.DataFrame(window_records)

    # Save per-model prediction CSVs
    df_windows.to_csv(preds_dir / "window_level_predictions.csv", index=False)
    df_recordings.to_csv(preds_dir / "combined_predictions.csv", index=False)

    df_audio = df_recordings[["recording_id", "label", "label_binary", "original_sample_rate", "window_count", "audio_prob_mean", "audio_prob_max", "audio_pred"]].copy()
    df_audio.to_csv(preds_dir / "audio_cnn_predictions.csv", index=False)

    df_text = df_recordings[["recording_id", "label", "label_binary", "original_sample_rate", "detected_language", "transcript_snippet", "text_prob", "text_pred"]].copy()
    df_text.to_csv(preds_dir / "distilbert_predictions.csv", index=False)

    df_emb = df_recordings[["recording_id", "label", "label_binary", "original_sample_rate", "window_count", "embedding_fusion_prob_mean", "embedding_fusion_prob_max", "embedding_fusion_pred"]].copy()
    df_emb.to_csv(preds_dir / "embedding_fusion_predictions.csv", index=False)

    df_late = df_recordings[["recording_id", "label", "label_binary", "original_sample_rate", "window_count", "late_fusion_prob_mean", "late_fusion_prob_max", "late_fusion_pred"]].copy()
    df_late.to_csv(preds_dir / "late_fusion_predictions.csv", index=False)

    logger.info("Saved all individual and combined prediction files to: %s", preds_dir)

    # Compute Metrics across Subsets
    subsets = {
        "Full_Dataset": df_recordings,
        "8kHz_Subset": df_recordings[df_recordings["original_sample_rate"] == 8000],
        "48kHz_Subset": df_recordings[df_recordings["original_sample_rate"] == 48000],
    }

    models_config = [
        ("Audio_CNN", "Audio CNN Improved (Acoustic)", "audio_prob_mean"),
        ("DistilBERT", "Robust DistilBERT (Lexical)", "text_prob"),
        ("Embedding_Fusion", "Embedding Fusion MLP Phase 3 (Joint 1,024-dim)", "embedding_fusion_prob_mean"),
        ("Late_Fusion", "Confidence-Aware Late Fusion Phase 3 (5-dim)", "late_fusion_prob_mean"),
    ]

    summary_rows: List[Dict[str, Any]] = []
    metrics_summary_json: Dict[str, Any] = {}

    for subset_name, sub_df in subsets.items():
        metrics_summary_json[subset_name] = {}
        y_true = sub_df["label_binary"].values

        for model_id, model_name, prob_col in models_config:
            y_prob = sub_df[prob_col].values
            m = compute_metrics(y_true, y_prob, threshold=0.50)
            metrics_summary_json[subset_name][model_id] = m

            row = {
                "Subset": subset_name,
                "Model_ID": model_id,
                "Model_Name": model_name,
                **m,
            }
            summary_rows.append(row)

    df_comparison = pd.DataFrame(summary_rows)
    comp_csv_path = out_dir / "model_comparison.csv"
    df_comparison.to_csv(comp_csv_path, index=False)
    logger.info("Saved model comparison CSV to: %s", comp_csv_path)

    with open(diag_dir / "metrics_summary.json", "w") as f:
        json.dump(metrics_summary_json, f, indent=2)

    # Confusion Matrix Plots
    for subset_name, sub_df in subsets.items():
        y_true = sub_df["label_binary"].values
        preds = {
            "Audio CNN": sub_df["audio_pred"].values,
            "DistilBERT": sub_df["text_pred"].values,
            "Embedding Fusion": sub_df["embedding_fusion_pred"].values,
            "Late Fusion": sub_df["late_fusion_pred"].values,
        }
        fname = f"confusion_matrices_{subset_name.lower()}.png"
        plot_confusion_matrices(y_true, preds, subset_name.replace("_", " "), cm_dir / fname)

    # ROC & PR Curves (Full Dataset)
    full_probs = {
        "Audio CNN": df_recordings["audio_prob_mean"].values,
        "DistilBERT": df_recordings["text_prob"].values,
        "Embedding Fusion": df_recordings["embedding_fusion_prob_mean"].values,
        "Late Fusion": df_recordings["late_fusion_prob_mean"].values,
    }
    plot_roc_pr_curves(df_recordings["label_binary"].values, full_probs, cm_dir / "roc_pr_curves.png")

    # Modality Disagreement Diagnostics
    disagreements = df_recordings[df_recordings["both_modalities_agree"] == 0].copy()
    disagreements.to_csv(diag_dir / "disagreement_analysis.csv", index=False)
    logger.info("Found %d modality disagreements out of 48 recordings.", len(disagreements))

    logger.info("Evaluation complete! Generating comprehensive error analysis and report...")


if __name__ == "__main__":
    main()

