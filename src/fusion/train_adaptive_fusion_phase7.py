"""
Phase 7 Adaptive Reliability Fusion Training Pipeline.

Trains the AdaptiveReliabilityFusion model strictly on VISHGUARD training split (N=743),
uses validation split (N=161) for checkpoint selection and early stopping,
and performs final evaluation on untouched test split (N=161).

Outputs:
  - experiments/phase_7/adaptive_fusion/checkpoints/best_adaptive_fusion_phase7.pt
  - experiments/phase_7/adaptive_fusion/checkpoints/training_history.csv
  - experiments/phase_7/adaptive_fusion/predictions/vishguard_test_predictions.csv
"""

from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.adaptive_fusion_model import AdaptiveReliabilityFusion, compute_reliability_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_adaptive_fusion_phase7")

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "phase_7" / "adaptive_fusion"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
PRED_DIR = OUTPUT_DIR / "predictions"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_vishguard_split(split_name: str) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """Load features and labels for a specific VISHGUARD split."""
    manifest_path = PROJECT_ROOT / "experiments" / "phase_3" / "embeddings" / "manifests" / f"{split_name}_embeddings_manifest.csv"
    transcripts_path = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "splits" / f"transcripts_{split_name}.csv"
    features_path = PROJECT_ROOT / "datasets" / "features" / "VISHGUARD" / f"{split_name}_features.csv"

    df_m = pd.read_csv(manifest_path)
    df_t = pd.read_csv(transcripts_path)
    df_f = pd.read_csv(features_path)

    merged = df_m.merge(df_t[["recording_id", "word_count"]], on="recording_id")
    merged = merged.merge(df_f[["recording_id", "duration_seconds"]], on="recording_id")

    feat_matrix = compute_reliability_features(
        audio_prob=merged["audio_scam_prob"].values,
        text_prob=merged["text_scam_prob"].values,
        duration_seconds=merged["duration_seconds"].values,
        word_count=merged["word_count"].values,
    )

    labels = merged["label_idx"].values.astype(np.int64)
    return torch.tensor(feat_matrix, dtype=torch.float32), torch.tensor(labels, dtype=torch.long), merged


def augment_training_batch(features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Multimodal Data Augmentation (MM-Augment) during training.
    
    Teaches the gating network:
      1. Not to panic when text is missing (modality dropout).
      2. Not to panic when audio is noisy.
      3. Not to be duped when text confidence is high but incorrect (cloaked scam scripts).
      4. Not to be duped when audio has high ambient noise on benign calls.
    """
    x_aug = features.clone()
    batch_size = x_aug.size(0)

    # 1. Modality dropout on text (rate 0.20)
    mask_td = torch.rand(batch_size) < 0.20
    if mask_td.any():
        x_aug[mask_td, 1] = 0.5  # neutral prob
        x_aug[mask_td, 3] = 0.0  # conf = 0
        x_aug[mask_td, 5] = 1.0  # max entropy
        x_aug[mask_td, 8] = 0.0  # length = 0
        x_aug[mask_td, 10] = 0.0 # text invalid
        x_aug[mask_td, 6] = torch.abs(x_aug[mask_td, 0] - 0.5)
        x_aug[mask_td, 7] = x_aug[mask_td, 0] - 0.5

    # 2. Modality dropout on audio (rate 0.15)
    mask_ad = torch.rand(batch_size) < 0.15
    if mask_ad.any():
        x_aug[mask_ad, 0] = 0.5
        x_aug[mask_ad, 2] = 0.0
        x_aug[mask_ad, 4] = 1.0
        x_aug[mask_ad, 9] = 0.0
        x_aug[mask_ad, 11] = 0.0
        x_aug[mask_ad, 6] = torch.abs(0.5 - x_aug[mask_ad, 1])
        x_aug[mask_ad, 7] = 0.5 - x_aug[mask_ad, 1]

    # 3. Simulate cloaked scam text (rate 0.25 on scams)
    mask_scam = (targets == 1) & (torch.rand(batch_size) < 0.25)
    if mask_scam.any():
        n_scam = mask_scam.sum().item()
        p_c = torch.rand(n_scam) * 0.12 + 0.001
        x_aug[mask_scam, 1] = p_c
        x_aug[mask_scam, 3] = (0.5 - p_c) * 2.0
        x_aug[mask_scam, 5] = -(p_c * torch.log2(p_c) + (1.0 - p_c) * torch.log2(1.0 - p_c))
        x_aug[mask_scam, 6] = torch.abs(x_aug[mask_scam, 0] - p_c)
        x_aug[mask_scam, 7] = x_aug[mask_scam, 0] - p_c

    # 4. Audio false alarm simulation on legit (rate 0.25 on legit)
    mask_legit = (targets == 0) & (torch.rand(batch_size) < 0.25)
    if mask_legit.any():
        n_legit = mask_legit.sum().item()
        p_fa = torch.rand(n_legit) * 0.30 + 0.65
        x_aug[mask_legit, 0] = p_fa
        x_aug[mask_legit, 2] = (p_fa - 0.5) * 2.0
        x_aug[mask_legit, 4] = -(p_fa * torch.log2(p_fa) + (1.0 - p_fa) * torch.log2(1.0 - p_fa))
        x_aug[mask_legit, 6] = torch.abs(p_fa - x_aug[mask_legit, 1])
        x_aug[mask_legit, 7] = p_fa - x_aug[mask_legit, 1]

    return x_aug


def train_model():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training AdaptiveReliabilityFusion on device: %s", device)

    # Load splits
    x_train, y_train, df_tr = load_vishguard_split("train")
    x_val, y_val, df_val = load_vishguard_split("validation")
    x_test, y_test, df_test = load_vishguard_split("test")

    logger.info("Splits loaded: Train=%d, Val=%d, Test=%d", len(x_train), len(x_val), len(x_test))

    train_ds = TensorDataset(x_train, y_train)
    val_ds = TensorDataset(x_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = AdaptiveReliabilityFusion(input_dim=12, hidden_dim=32, init_temp_a=1.2, init_temp_t=2.2, dropout_rate=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 8
    patience_counter = 0
    history = []
    checkpoint_path = CKPT_DIR / "best_adaptive_fusion_phase7.pt"

    for epoch in range(1, 41):
        model.train()
        train_loss_total = 0.0
        train_preds, train_targets = [], []

        for bx, by in train_loader:
            bx_aug = augment_training_batch(bx, by).to(device)
            by = by.to(device)

            optimizer.zero_grad()
            logits, weights = model(bx_aug)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * bx.size(0)
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            train_preds.extend(preds)
            train_targets.extend(by.cpu().numpy())

        train_loss = train_loss_total / len(train_loader.dataset)
        train_acc = accuracy_score(train_targets, train_preds)
        train_f1 = f1_score(train_targets, train_preds, average="macro")

        # Validation
        model.eval()
        val_loss_total = 0.0
        val_preds, val_targets, val_probs = [], [], []

        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = by.to(device)
                logits, _ = model(bx)
                loss = criterion(logits, by)
                val_loss_total += loss.item() * bx.size(0)
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                preds = torch.argmax(logits, dim=-1).cpu().numpy()

                val_probs.extend(probs)
                val_preds.extend(preds)
                val_targets.extend(by.cpu().numpy())

        val_loss = val_loss_total / len(val_loader.dataset)
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro")
        val_rec = recall_score(val_targets, val_preds, pos_label=1)
        val_spec = recall_score(val_targets, val_preds, pos_label=0)

        scheduler.step(val_loss)

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc * 100, 2),
            "train_f1": round(train_f1 * 100, 2),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc * 100, 2),
            "val_f1": round(val_f1 * 100, 2),
            "val_recall": round(val_rec * 100, 2),
            "val_specificity": round(val_spec * 100, 2),
        }
        history.append(epoch_stats)

        is_better_f1 = val_f1 > best_val_f1 + 1e-4
        is_tied_f1_better_loss = (abs(val_f1 - best_val_f1) <= 1e-4) and (val_loss < best_val_loss)

        if is_better_f1 or is_tied_f1_better_loss:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_recall": val_rec,
                "val_specificity": val_spec,
                "model_name": "AdaptiveReliabilityFusion_Phase7",
            }
            torch.save(checkpoint, checkpoint_path)
            status_tag = f" * (Best Checkpoint: Val F1={val_f1*100:.2f}%)"
        else:
            patience_counter += 1
            status_tag = f" (Patience: {patience_counter}/{patience})"

        logger.info(
            "Epoch %02d/40 | Train Loss: %.4f Acc: %.2f%% F1: %.2f%% | Val Loss: %.4f Acc: %.2f%% F1: %.2f%%%s",
            epoch, train_loss, train_acc * 100, train_f1 * 100, val_loss, val_acc * 100, val_f1 * 100, status_tag
        )

        if patience_counter >= patience:
            logger.info("Early stopping triggered at epoch %d. Best epoch: %d", epoch, best_epoch)
            break

    # Save training history
    df_hist = pd.DataFrame(history)
    df_hist.to_csv(CKPT_DIR / "training_history.csv", index=False)
    logger.info("Saved %s", CKPT_DIR / "training_history.csv")

    # Load best model for VISHGUARD test evaluation
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    logger.info("=== Evaluating on Untouched VISHGUARD Test Split (N=161) ===")
    with torch.no_grad():
        x_test_dev = x_test.to(device)
        test_logits, test_weights = model(x_test_dev)
        test_probs = torch.softmax(test_logits, dim=-1)[:, 1].cpu().numpy()
        test_preds = torch.argmax(test_logits, dim=-1).cpu().numpy()

    y_test_np = y_test.numpy()
    t_acc = accuracy_score(y_test_np, test_preds) * 100
    t_f1 = f1_score(y_test_np, test_preds, average="macro") * 100
    t_rec = recall_score(y_test_np, test_preds, pos_label=1) * 100
    t_spec = recall_score(y_test_np, test_preds, pos_label=0) * 100
    t_prec = precision_score(y_test_np, test_preds, pos_label=1) * 100
    t_auc = roc_auc_score(y_test_np, test_probs)
    t_brier = brier_score_loss(y_test_np, test_probs)
    cm = confusion_matrix(y_test_np, test_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    logger.info("VISHGUARD Test Set Results:")
    logger.info("  Accuracy:    %.2f%%", t_acc)
    logger.info("  Macro F1:    %.2f%%", t_f1)
    logger.info("  Scam Recall: %.2f%% (%d/%d)", t_rec, tp, tp + fn)
    logger.info("  Specificity: %.2f%% (%d/%d)", t_spec, tn, tn + fp)
    logger.info("  Precision:   %.2f%%", t_prec)
    logger.info("  ROC-AUC:     %.4f", t_auc)
    logger.info("  Brier Score: %.6f", t_brier)
    logger.info("  Confusion:   TN=%d, FP=%d, FN=%d, TP=%d", tn, fp, fn, tp)

    # Save VISHGUARD test predictions
    df_test_out = df_test.copy()
    df_test_out["adaptive_fusion_prob"] = np.round(test_probs, 6)
    df_test_out["adaptive_fusion_pred"] = test_preds
    df_test_out["adaptive_weight_audio"] = np.round(test_weights[:, 0].cpu().numpy(), 4)
    df_test_out["adaptive_weight_text"] = np.round(test_weights[:, 1].cpu().numpy(), 4)
    df_test_out.to_csv(PRED_DIR / "vishguard_test_predictions.csv", index=False)
    logger.info("Saved %s", PRED_DIR / "vishguard_test_predictions.csv")

    metrics_summary = {
        "dataset": "VISHGUARD Test Split",
        "sample_count": len(y_test_np),
        "best_epoch": best_epoch,
        "accuracy": round(t_acc, 2),
        "macro_f1": round(t_f1, 2),
        "scam_recall": round(t_rec, 2),
        "legit_specificity": round(t_spec, 2),
        "precision": round(t_prec, 2),
        "roc_auc": round(t_auc, 4),
        "brier_score": round(t_brier, 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mean_weight_audio": round(float(test_weights[:, 0].mean().item()), 4),
        "mean_weight_text": round(float(test_weights[:, 1].mean().item()), 4),
    }

    with open(OUTPUT_DIR / "vishguard_test_metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    logger.info("Phase 7 training completed successfully!")


if __name__ == "__main__":
    train_model()

