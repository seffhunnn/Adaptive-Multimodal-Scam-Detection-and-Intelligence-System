"""
VISHGUARD Phase 5: Robust Call (NC State FTC Robocall) Zero-Shot External Evaluation.

Evaluates 4 frozen Phase 3 models on the independent Robust Call dataset:
  1. Audio CNN: experiments/phase_9_3/checkpoints/best_audio_cnn_improved.pt (Active-Frame Masked Pooling)
  2. Robust DistilBERT: experiments/phase_9_3/checkpoints/distilbert_robust/
  3. Embedding Fusion MLP: experiments/phase_3/checkpoints/best_embedding_fusion_phase3.pt
  4. Confidence-Aware Late Fusion: experiments/phase_3/checkpoints/best_late_fusion_phase3.pt

Pipeline details:
  - Audio: Multi-format decode (SoundFile / PyAV), stereo-to-mono downmix, 16 kHz sinc resample (soxr_vhq).
  - Feature: Standard 128-band Log-Mel spectrograms [1, 128, 2320] with active bounds [0, unpadded_frames].
  - ASR: Local faster-whisper on CUDA (float16).
  - Text: AutoTokenizer max_length=128, truncation=True.
  - Fusion: Intermediate joint 1,024-dim and decision-level 5-dim meta-classifier.
  - Aggregation: Arithmetic mean across windows.
  - Threshold: Strictly fixed at 0.50 (zero recalibration).

Outputs to: experiments/phase_5/robust_call/
"""

from __future__ import annotations

import argparse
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
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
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
logger = logging.getLogger("phase5_robust_call")


def compute_single_class_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> Dict[str, Any]:
    """Compute metrics for dataset with exclusively scam (class 1) calls."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = len(y_true)

    # In single-class positive dataset, accuracy equals scam recall: tp / total
    acc = float(accuracy_score(y_true, y_pred)) * 100
    scam_rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100
    scam_prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100
    scam_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100

    # Specificity is undefined when tn + fp == 0
    specificity = None

    # Brier score relative to y_true = 1.0: mean((1 - p)^2)
    brier = float(brier_score_loss(y_true, y_prob))

    # Log loss (binary cross-entropy relative to class 1)
    eps = 1e-15
    clipped = np.clip(y_prob, eps, 1.0 - eps)
    bce = float(-np.mean(np.log(clipped)))

    return {
        "Total_Samples": int(total),
        "Accuracy (%)": round(acc, 2),
        "Macro_Precision (%)": round(scam_prec, 2),
        "Macro_Recall (%)": round(scam_rec, 2),
        "Macro_F1 (%)": round(macro_f1, 2),
        "Scam_Precision (%)": round(scam_prec, 2),
        "Scam_Recall (%)": round(scam_rec, 2),
        "Scam_F1 (%)": round(scam_f1, 2),
        "Specificity (%)": None,
        "ROC_AUC": None,
        "PR_AUC": None,
        "Brier_Score": round(brier, 6),
        "Log_Loss": round(bce, 6),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def plot_single_class_confusion_matrices(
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


def plot_probability_distributions(
    df_recordings: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    models = [
        ("audio_prob_mean", "Audio CNN Scam Probability", axes[0, 0], "#1f77b4"),
        ("text_prob", "Robust DistilBERT Scam Probability", axes[0, 1], "#ff7f0e"),
        ("embedding_fusion_prob_mean", "Embedding Fusion MLP Scam Probability", axes[1, 0], "#2ca02c"),
        ("late_fusion_prob_mean", "Late Fusion Scam Probability", axes[1, 1], "#d62728"),
    ]

    for col, title, ax, color in models:
        vals = df_recordings[col].values
        sns.histplot(vals, bins=30, kde=True, ax=ax, color=color, edgecolor="black", alpha=0.6)
        ax.axvline(0.50, color="red", linestyle="--", lw=2, label="Threshold (0.50)")
        mean_val = float(np.mean(vals))
        median_val = float(np.median(vals))
        ax.set_title(f"{title}\nMean: {mean_val:.4f} | Median: {median_val:.4f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Scam Probability", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved probability distributions plot to: %s", output_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments or environment variable defaults for Robust Call dataset paths."""
    default_dataset_dir = PROJECT_ROOT / "datasets" / "raw" / "robocall-audio-dataset-main"
    default_audio_dir = os.getenv("ROBUST_CALL_AUDIO_DIR") or str(default_dataset_dir / "audio-wav-16khz")
    default_meta_path = os.getenv("ROBUST_CALL_METADATA_CSV") or str(default_dataset_dir / "metadata.csv")

    parser = argparse.ArgumentParser(
        description="Evaluate frozen Phase 3 models on the Robust Call dataset."
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path(default_audio_dir),
        help="Path to 16 kHz WAV audio directory (or set ROBUST_CALL_AUDIO_DIR).",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path(default_meta_path),
        help="Path to Robust Call metadata.csv (or set ROBUST_CALL_METADATA_CSV).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Initializing Robust Call Phase 5 evaluation on device: %s", device)

    # Output paths
    out_dir = PROJECT_ROOT / "experiments" / "phase_5" / "robust_call"
    preds_dir = out_dir / "predictions"
    cm_dir = out_dir / "confusion_matrices"
    diag_dir = out_dir / "diagnostics"
    for d in [preds_dir, cm_dir, diag_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Checkpoints
    audio_ckpt_path = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints" / "best_audio_cnn_improved.pt"
    text_ckpt_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints" / "distilbert_robust"
    text_weights_path = text_ckpt_dir / "pytorch_model.bin"
    emb_ckpt_path = PROJECT_ROOT / "experiments" / "phase_3" / "checkpoints" / "best_embedding_fusion_phase3.pt"
    late_ckpt_path = PROJECT_ROOT / "experiments" / "phase_3" / "checkpoints" / "best_late_fusion_phase3.pt"

    for p in [audio_ckpt_path, text_weights_path, emb_ckpt_path, late_ckpt_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required checkpoint missing: {p}")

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

    # Services
    audio_svc = get_audio_service()
    asr_svc = get_asr_service()

    # Dataset Paths (configurable via --audio-dir / --metadata-csv or ROBUST_CALL_* env vars)
    raw_audio_dir = args.audio_dir.expanduser().resolve()
    raw_meta_path = args.metadata_csv.expanduser().resolve()
    if not raw_audio_dir.exists():
        raise FileNotFoundError(
            f"Robust Call audio directory not found: {raw_audio_dir}. "
            "Pass --audio-dir or set ROBUST_CALL_AUDIO_DIR."
        )
    if not raw_meta_path.exists():
        raise FileNotFoundError(
            f"Robust Call metadata CSV not found: {raw_meta_path}. "
            "Pass --metadata-csv or set ROBUST_CALL_METADATA_CSV."
        )

    meta_df = pd.read_csv(raw_meta_path)
    # Deduplicate metadata to unique call recordings
    meta_df["basename"] = meta_df["file_name"].apply(lambda x: Path(x).name)
    unique_meta = meta_df.drop_duplicates(subset=["basename"]).reset_index(drop=True)
    logger.info("Total unique recordings to evaluate: %d (from %d metadata rows)", len(unique_meta), len(meta_df))

    # ASR Cache
    asr_cache_path = diag_dir / "robust_call_whisper_transcripts.json"
    asr_cache: Dict[str, Dict[str, Any]] = {}
    if asr_cache_path.exists():
        try:
            with open(asr_cache_path, "r", encoding="utf-8") as f:
                asr_cache = json.load(f)
            logger.info("Loaded %d cached Whisper transcripts.", len(asr_cache))
        except Exception:
            asr_cache = {}

    recording_records: List[Dict[str, Any]] = []
    total_recs = len(unique_meta)
    start_eval_time = time.time()

    for idx, row in unique_meta.iterrows():
        bname = row["basename"]
        lang_meta = row["language"]
        orig_transcript = row["transcript"] if pd.notna(row["transcript"]) else ""
        case_details = row["case_details"]
        audio_path = raw_audio_dir / bname

        if not audio_path.exists():
            logger.warning("Audio file missing: %s", audio_path)
            continue

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        # Step 1: Preprocess Audio using AudioService
        window_tensors, window_meta, duration = audio_svc.process_audio(audio_bytes, ".wav")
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

        # Step 3: Local Whisper ASR
        if bname in asr_cache:
            transcript = asr_cache[bname]["transcript"]
            detected_lang = asr_cache[bname]["detected_language"]
            lang_prob = asr_cache[bname]["language_prob"]
        else:
            asr_res = asr_svc.transcribe(audio_bytes, ".wav")
            transcript = asr_res.transcript
            detected_lang = asr_res.detected_language
            lang_prob = asr_res.language_probability
            asr_cache[bname] = {
                "transcript": transcript,
                "detected_language": detected_lang,
                "language_prob": lang_prob,
            }
            # Incremental cache write every 25 files
            if (idx + 1) % 25 == 0 or (idx + 1) == total_recs:
                with open(asr_cache_path, "w", encoding="utf-8") as f:
                    json.dump(asr_cache, f, indent=2)

        # Step 4: Tokenize & Text Model Inference
        # Use local Whisper ASR transcript as primary evaluation text
        eval_text = transcript if len(transcript.strip()) > 0 else orig_transcript
        encoded = tokenizer(
            eval_text,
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

        recording_records.append({
            "recording_id": bname,
            "true_label": "scam",
            "true_label_binary": 1,
            "language_meta": lang_meta,
            "detected_language": detected_lang,
            "case_details": case_details,
            "duration_seconds": round(duration, 2),
            "window_count": num_windows,
            "whisper_transcript": transcript,
            "metadata_transcript": orig_transcript,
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

        if (idx + 1) % 50 == 0 or (idx + 1) == total_recs:
            elapsed = time.time() - start_eval_time
            rate = (idx + 1) / elapsed
            logger.info(
                "Progress: [%04d/%04d] (%.1f%%) | %.2f files/sec | Remaining: %.1f min",
                idx + 1, total_recs, (idx + 1) / total_recs * 100, rate, (total_recs - (idx + 1)) / rate / 60,
            )

    df_recordings = pd.DataFrame(recording_records)

    # Save master predictions CSV
    df_recordings.to_csv(preds_dir / "combined_predictions.csv", index=False)

    df_audio = df_recordings[["recording_id", "true_label", "true_label_binary", "duration_seconds", "window_count", "audio_prob_mean", "audio_prob_max", "audio_pred"]].copy()
    df_audio.to_csv(preds_dir / "audio_cnn_predictions.csv", index=False)

    df_text = df_recordings[["recording_id", "true_label", "true_label_binary", "language_meta", "detected_language", "whisper_transcript", "text_prob", "text_pred"]].copy()
    df_text.to_csv(preds_dir / "distilbert_predictions.csv", index=False)

    df_emb = df_recordings[["recording_id", "true_label", "true_label_binary", "duration_seconds", "window_count", "embedding_fusion_prob_mean", "embedding_fusion_prob_max", "embedding_fusion_pred"]].copy()
    df_emb.to_csv(preds_dir / "embedding_fusion_predictions.csv", index=False)

    df_late = df_recordings[["recording_id", "true_label", "true_label_binary", "duration_seconds", "window_count", "late_fusion_prob_mean", "late_fusion_prob_max", "late_fusion_pred"]].copy()
    df_late.to_csv(preds_dir / "late_fusion_predictions.csv", index=False)

    logger.info("Saved all prediction CSVs to: %s", preds_dir)

    # Subgroups Configuration
    subsets = {
        "Full_Dataset": df_recordings,
        "English_Subset": df_recordings[df_recordings["language_meta"] == "en"],
        "Mandarin_Chinese_Subset": df_recordings[df_recordings["language_meta"] == "zh"],
        "Short_Calls_Leq20s": df_recordings[df_recordings["duration_seconds"] <= 20.0],
        "Long_Calls_Gt20s": df_recordings[df_recordings["duration_seconds"] > 20.0],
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
        y_true = sub_df["true_label_binary"].values

        for model_id, model_name, prob_col in models_config:
            y_prob = sub_df[prob_col].values
            m = compute_single_class_metrics(y_true, y_prob, threshold=0.50)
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
        if subset_name in ["Full_Dataset", "English_Subset", "Mandarin_Chinese_Subset"]:
            y_true = sub_df["true_label_binary"].values
            preds = {
                "Audio CNN": sub_df["audio_pred"].values,
                "DistilBERT": sub_df["text_pred"].values,
                "Embedding Fusion": sub_df["embedding_fusion_pred"].values,
                "Late Fusion": sub_df["late_fusion_pred"].values,
            }
            fname = f"confusion_matrices_{subset_name.lower()}.png"
            plot_single_class_confusion_matrices(y_true, preds, subset_name.replace("_", " "), cm_dir / fname)

    # Probability Histograms
    plot_probability_distributions(df_recordings, cm_dir / "probability_distributions.png")

    # Disagreement & Error Diagnostics
    disagreements = df_recordings[df_recordings["both_modalities_agree"] == 0].copy()
    disagreements.to_csv(diag_dir / "disagreement_analysis.csv", index=False)
    logger.info("Found %d modality disagreements out of %d recordings.", len(disagreements), len(df_recordings))

    # Save transcription comparison
    trans_comp = df_recordings[["recording_id", "language_meta", "detected_language", "whisper_transcript", "metadata_transcript", "text_prob", "text_pred"]].copy()
    trans_comp.to_csv(diag_dir / "transcription_comparison.csv", index=False)

    logger.info("Robust Call Phase 5 evaluation completed successfully!")


if __name__ == "__main__":
    main()

