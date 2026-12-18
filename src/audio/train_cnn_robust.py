"""
Robust Audio CNN Training Pipeline for VISHGUARD Scam Detection (Phase 2 Improved).

Implements Phase 2 Improvements:
  - Active-frame masked average pooling (spatial/temporal accounting through Conv+MaxPool).
  - Removal of artificial tiling/repetition and mid-word cuts (preserves natural speech).
  - Randomized leading silence only.
  - SpecAugment fill value set to sample active mean energy.
  - Batch size: 16 | Learning rate: 0.0003 | CosineAnnealingLR.
  - Model selection on Validation Macro F1 with balanced loss tie-breaker.
  - Saves checkpoint to experiments/phase_9_3/checkpoints/best_audio_cnn_improved.pt.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.cnn_model import AudioScamCNN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_cnn_robust")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across libraries for strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class RobustVishguardMelDataset(Dataset):
    """
    Dataset loader for Mel-spectrograms with active-frame bounds and corrected augmentation.
    """

    def __init__(
        self,
        manifest_path: Path,
        project_root: Path,
        is_training: bool = False,
        enable_random_padding: bool = True,
        enable_specaugment: bool = True,
        target_frames: int = 2320,
        pad_value: float = -80.0,
    ):
        self.project_root = project_root
        self.df = pd.read_csv(manifest_path)
        self.is_training = is_training
        self.enable_random_padding = enable_random_padding
        self.enable_specaugment = enable_specaugment
        self.target_frames = target_frames
        self.pad_value = pad_value

        self.records = []
        for _, row in self.df.iterrows():
            rel_p = row["feature_file_path"]
            abs_p = project_root / rel_p
            lbl_idx = int(row["label_idx"])
            rec_id = str(row["recording_id"])
            u_frames = int(row["unpadded_time_frames"])
            self.records.append((abs_p, lbl_idx, rec_id, u_frames))

    def __len__(self) -> int:
        return len(self.records)

    def _apply_specaugment(
        self,
        mel: torch.Tensor,
        fill_value: float,
        active_start: int,
        active_end: int,
    ) -> torch.Tensor:
        """
        Apply random frequency and time masking filled with sample active mean energy.
        Masking is confined to the active speech window.
        """
        # Frequency masking
        if random.random() < 0.5:
            f_dim = mel.shape[1]
            num_f_masks = random.randint(1, 2)
            for _ in range(num_f_masks):
                f_width = random.randint(4, 16)
                f0 = random.randint(0, max(0, f_dim - f_width))
                mel[:, f0 : f0 + f_width, active_start : active_end] = fill_value

        # Time masking (within active speech interval)
        active_len = active_end - active_start
        if random.random() < 0.5 and active_len > 40:
            num_t_masks = random.randint(1, 2)
            for _ in range(num_t_masks):
                t_width = random.randint(10, min(35, max(11, active_len // 4)))
                max_t0 = max(active_start, active_end - t_width)
                t0 = random.randint(active_start, max_t0)
                mel[:, :, t0 : t0 + t_width] = fill_value

        return mel

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]:
        file_path, label_idx, rec_id, unpadded_frames = self.records[idx]
        data = torch.load(file_path, weights_only=False)
        raw_mel = data["mel_spectrogram"]  # [1, 128, 2320]
        u_frames = min(unpadded_frames, raw_mel.shape[-1])
        active_mel = raw_mel[:, :, :u_frames]

        # Validation / Test mode: strictly deterministic right-padding starting at frame 0
        if not self.is_training:
            out = torch.full((1, 128, self.target_frames), self.pad_value)
            length = min(u_frames, self.target_frames)
            out[:, :, :length] = active_mel[:, :, :length]
            active_bounds = torch.tensor([0, length], dtype=torch.long)
            return out, torch.tensor(label_idx, dtype=torch.long), rec_id, active_bounds

        # ------------------------------------------------------------------
        # Training Mode: Natural speech preservation + Randomized leading silence
        # ------------------------------------------------------------------
        out = torch.full((1, 128, self.target_frames), self.pad_value)

        if u_frames >= self.target_frames:
            max_start = u_frames - self.target_frames
            start = random.randint(0, max_start) if max_start > 0 else 0
            out = active_mel[:, :, start : start + self.target_frames]
            active_bounds = torch.tensor([0, self.target_frames], dtype=torch.long)
        else:
            pad_total = self.target_frames - u_frames
            pad_left = random.randint(0, pad_total) if self.enable_random_padding else 0
            out[:, :, pad_left : pad_left + u_frames] = active_mel
            active_bounds = torch.tensor([pad_left, pad_left + u_frames], dtype=torch.long)

        # SpecAugment filled with sample active mean energy
        if self.enable_specaugment:
            mean_active = float(active_mel.mean().item())
            out = self._apply_specaugment(
                out,
                fill_value=mean_active,
                active_start=int(active_bounds[0].item()),
                active_end=int(active_bounds[1].item()),
            )

        return out, torch.tensor(label_idx, dtype=torch.long), rec_id, active_bounds


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> Dict[str, float]:
    """Evaluate model with active bounds masked pooling."""
    model.eval()
    total_loss = 0.0
    all_preds, all_probs, all_targets = [], [], []

    cls0_loss_total, cls0_count = 0.0, 0
    cls1_loss_total, cls1_count = 0.0, 0

    with torch.no_grad():
        for spectrograms, targets, _, active_bounds in loader:
            spectrograms = spectrograms.to(device)
            targets = targets.to(device)
            active_bounds = active_bounds.to(device)

            logits = model(spectrograms, lengths=active_bounds)
            loss = criterion(logits, targets)
            total_loss += loss.item() * spectrograms.size(0)

            # Per-class loss tracking for balanced loss computation
            for i in range(targets.size(0)):
                lbl = targets[i].item()
                sample_loss = F.cross_entropy(logits[i : i + 1], targets[i : i + 1]).item()
                if lbl == 0:
                    cls0_loss_total += sample_loss
                    cls0_count += 1
                else:
                    cls1_loss_total += sample_loss
                    cls1_count += 1

            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

    n_samples = len(all_targets)
    avg_loss = total_loss / n_samples
    loss0 = (cls0_loss_total / cls0_count) if cls0_count > 0 else avg_loss
    loss1 = (cls1_loss_total / cls1_count) if cls1_count > 0 else avg_loss
    balanced_loss = (loss0 + loss1) / 2.0

    acc = float(accuracy_score(all_targets, all_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro", zero_division=0)

    # Class-specific specificity (Class 0 recall) and scam recall (Class 1 recall)
    _, rec_cls, _, _ = precision_recall_fscore_support(all_targets, all_preds, average=None, zero_division=0)
    specificity = float(rec_cls[0]) if len(rec_cls) > 0 else 0.0
    scam_recall = float(rec_cls[1]) if len(rec_cls) > 1 else 0.0

    try:
        auc = float(roc_auc_score(all_targets, all_probs))
    except Exception:
        auc = 0.5

    brier = float(np.mean((np.array(all_probs) - np.array(all_targets)) ** 2))

    return {
        "loss": avg_loss,
        "balanced_loss": balanced_loss,
        "accuracy": acc,
        "macro_f1": float(f1),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "specificity": specificity,
        "scam_recall": scam_recall,
        "roc_auc": auc,
        "brier": brier,
    }


def train_improved_audio_cnn(
    manifest_dir: Path,
    output_dir: Path,
    batch_size: int = 16,
    lr: float = 0.0003,
    weight_decay: float = 1e-4,
    max_epochs: int = 25,
    patience: int = 10,
    seed: int = 42,
    enable_random_padding: bool = True,
    enable_specaugment: bool = True,
) -> Tuple[nn.Module, Path, pd.DataFrame]:
    """Train improved Audio CNN with active-speech masked pooling and stabilized training."""
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training Improved Audio CNN on {device}...")
    logger.info(f"Hyperparameters: BatchSize={batch_size}, LR={lr}, MaxEpochs={max_epochs}, Patience={patience}")

    train_manifest = manifest_dir / "train_features.csv"
    val_manifest = manifest_dir / "validation_features.csv"
    test_manifest = manifest_dir / "test_features.csv"

    train_ds = RobustVishguardMelDataset(
        manifest_path=train_manifest,
        project_root=PROJECT_ROOT,
        is_training=True,
        enable_random_padding=enable_random_padding,
        enable_specaugment=enable_specaugment,
    )
    val_ds = RobustVishguardMelDataset(
        manifest_path=val_manifest,
        project_root=PROJECT_ROOT,
        is_training=False,
    )
    test_ds = RobustVishguardMelDataset(
        manifest_path=test_manifest,
        project_root=PROJECT_ROOT,
        is_training=False,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = AudioScamCNN(in_channels=1, num_classes=2, dropout_rate=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    best_val_f1 = 0.0
    best_val_loss = float("inf")
    best_val_balanced_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    checkpoint_path = output_dir / "best_audio_cnn_improved.pt"

    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for spectrograms, targets, _, active_bounds in train_loader:
            spectrograms = spectrograms.to(device)
            targets = targets.to(device)
            active_bounds = active_bounds.to(device)

            optimizer.zero_grad()
            logits = model(spectrograms, lengths=active_bounds)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * spectrograms.size(0)
            train_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            train_targets.extend(targets.cpu().numpy())

        scheduler.step()
        train_loss_avg = train_loss / len(train_targets)
        train_acc = accuracy_score(train_targets, train_preds)

        val_metrics = evaluate_model(model, val_loader, device, criterion)
        current_lr = optimizer.param_groups[0]["lr"]

        # Selection criterion: Validation Macro F1 is primary, balanced loss is tie-breaker
        val_f1 = val_metrics["macro_f1"]
        val_bal_loss = val_metrics["balanced_loss"]
        is_better = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_bal_loss < best_val_balanced_loss
        )

        star = ""
        if is_better:
            best_val_f1 = val_f1
            best_val_balanced_loss = val_bal_loss
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_metrics["loss"],
                    "val_balanced_loss": val_bal_loss,
                    "val_f1": best_val_f1,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_specificity": val_metrics["specificity"],
                    "val_recall": val_metrics["scam_recall"],
                    "config": {
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "enable_random_padding": enable_random_padding,
                        "enable_specaugment": enable_specaugment,
                        "pooling": "masked_active_average_pooling",
                    },
                },
                checkpoint_path,
            )
            star = " * (Best Checkpoint Saved)"
        else:
            patience_counter += 1
            star = f" (Patience {patience_counter}/{patience})"

        logger.info(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_loss_avg:.4f}, Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_metrics['loss']:.4f}, BalLoss: {val_bal_loss:.4f}, Acc: {val_metrics['accuracy']*100:.1f}%, "
            f"F1: {val_f1*100:.1f}%, Spec: {val_metrics['specificity']*100:.1f}%, "
            f"Rec: {val_metrics['scam_recall']*100:.1f}% | LR: {current_lr:.6f}{star}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss_avg,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_balanced_loss": val_bal_loss,
            "val_acc": val_metrics["accuracy"],
            "val_f1": val_metrics["macro_f1"],
            "val_specificity": val_metrics["specificity"],
            "val_recall": val_metrics["scam_recall"],
            "lr": current_lr,
        })

        if patience_counter >= patience:
            logger.info(f"Early stopping triggered after {epoch} epochs (Best Epoch: {best_epoch}).")
            break

    # Save training history
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "training_history_improved.csv", index=False)
    history_report_dir = PROJECT_ROOT / "experiments" / "audio_improvement"
    history_report_dir.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(history_report_dir / "training_history_improved.csv", index=False)

    logger.info(f"Best model selected from Epoch {best_epoch} with Val F1: {best_val_f1*100:.2f}%")
    return model, checkpoint_path, history_df


if __name__ == "__main__":
    feat_dir = PROJECT_ROOT / "datasets" / "features" / "VISHGUARD"
    out_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints"
    train_improved_audio_cnn(
        manifest_dir=feat_dir,
        output_dir=out_dir,
        batch_size=16,
        lr=0.0003,
        max_epochs=25,
        patience=10,
    )
