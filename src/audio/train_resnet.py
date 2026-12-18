"""
ResNet18 Audio Classifier Training Pipeline for VISHGUARD Scam Detection.

Trains the established ResNet18 baseline entirely from scratch on precomputed
Log-Mel spectrograms using the official VISHGUARD stratified group train/validation splits.

Specifications:
  - Architecture: AudioResNet18 (torchvision.models.resnet18, weights=None)
  - Pretrained Weights: None (strictly initialized from scratch)
  - Optimizer: AdamW (lr=0.0005, weight_decay=1e-4)
    *Note: Adjusted learning rate from 0.001 to 0.0005 to ensure stable convergence
     on deep 18-layer residual architecture when trained from scratch with AdamW.
  - Loss Function: CrossEntropyLoss
  - Batch Size: 4 (matches AudioScamCNN configuration for VRAM parity)
  - Maximum Epochs: 25
  - Early Stopping Patience: 5 (monitored strictly on validation loss)
  - Random Seed: 42 (strict deterministic execution)
  - Hardware: NVIDIA GPU with automatic CPU fallback
  - Output Checkpoints: experiments/model_comparison/resnet18/

Strict research protocol: Zero test set data is accessed or evaluated during this process.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.resnet_model import AudioResNet18

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_resnet")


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


class VishguardMelDataset(Dataset):
    """
    PyTorch Dataset loading precomputed Log-Mel spectrogram tensors
    and labels from feature manifests.
    """

    def __init__(self, manifest_path: Path, project_root: Path):
        self.project_root = project_root
        self.df = pd.read_csv(manifest_path)
        self.records: List[Tuple[Path, int, str]] = []
        for _, row in self.df.iterrows():
            rel_p = row["feature_file_path"]
            abs_p = project_root / rel_p
            lbl_idx = int(row["label_idx"])
            rec_id = str(row["recording_id"])
            self.records.append((abs_p, lbl_idx, rec_id))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        file_path, label_idx, rec_id = self.records[idx]
        data = torch.load(file_path, weights_only=False)
        spectrogram = data["mel_spectrogram"]  # shape [1, 128, 2320]
        return spectrogram, torch.tensor(label_idx, dtype=torch.long), rec_id


def plot_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Plot training and validation loss and accuracy curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Loss Curve
    ax1.plot(epochs, history_df["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, history_df["val_loss"], label="Val Loss", color="#ff7f0e", linewidth=2, linestyle="--")
    best_loss_idx = history_df["val_loss"].idxmin()
    best_loss_epoch = history_df.loc[best_loss_idx, "epoch"]
    best_loss_val = history_df.loc[best_loss_idx, "val_loss"]
    ax1.scatter([best_loss_epoch], [best_loss_val], color="red", zorder=5, s=60, label=f"Best Loss: {best_loss_val:.4f}")
    ax1.set_title("ResNet-18 Cross-Entropy Loss Progression", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=10, fontweight="bold")
    ax1.legend(frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Accuracy Curve
    ax2.plot(epochs, history_df["train_acc"] * 100, label="Train Acc", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, history_df["val_acc"] * 100, label="Val Acc", color="#d62728", linewidth=2, linestyle="--")
    best_acc_idx = history_df["val_acc"].idxmax()
    best_acc_epoch = history_df.loc[best_acc_idx, "epoch"]
    best_acc_val = history_df.loc[best_acc_idx, "val_acc"] * 100
    ax2.scatter([best_acc_epoch], [best_acc_val], color="purple", zorder=5, s=60, label=f"Best Acc: {best_acc_val:.2f}%")
    ax2.set_title("ResNet-18 Accuracy Progression (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.legend(frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("ResNet18 Audio Classifier: Training & Validation Dynamics", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves plot to %s", output_path)


def run_training(
    project_root: Optional[Path] = None,
    batch_size: int = 4,
    learning_rate: float = 0.0005,
    weight_decay: float = 1e-4,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute end-to-end training of ResNet18 with validation-based early stopping."""
    root = project_root or PROJECT_ROOT
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = {
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if device.type == "cuda" else None,
    }
    logger.info("Training on device: %s (%s)", device, gpu_info["device_name"])

    # Output directory strictly under experiments/model_comparison/resnet18/
    exp_dir = root / "experiments" / "model_comparison" / "resnet18"
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = root / "datasets" / "features" / "VISHGUARD" / "train_features.csv"
    val_manifest = root / "datasets" / "features" / "VISHGUARD" / "validation_features.csv"

    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError(
            f"Feature manifests missing at {train_manifest} or {val_manifest}!"
        )

    # Load official datasets
    train_dataset = VishguardMelDataset(train_manifest, root)
    val_dataset = VishguardMelDataset(val_manifest, root)

    train_df = pd.read_csv(train_manifest)
    val_df = pd.read_csv(val_manifest)
    train_counts = {str(k): int(v) for k, v in train_df["label"].value_counts().items()}
    val_counts = {str(k): int(v) for k, v in val_df["label"].value_counts().items()}

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
        num_workers=0,
    )

    logger.info(
        "Train samples: N=%d (Distribution: %s) | Val samples: N=%d (Distribution: %s)",
        len(train_dataset),
        train_counts,
        len(val_dataset),
        val_counts,
    )

    # Initialize ResNet18 model strictly from scratch (weights=None)
    model = AudioResNet18(in_channels=1, num_classes=2, dropout_rate=0.3).to(device)
    total_params, trainable_params = model.get_num_parameters()
    logger.info(
        "AudioResNet18 initialized from scratch: Total Params=%s, Trainable=%s",
        f"{total_params:,}",
        f"{trainable_params:,}",
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    history: List[Dict[str, Any]] = []

    best_checkpoint_path = exp_dir / "best_resnet18.pt"

    start_train_time = time.time()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()

        # ------------------ TRAINING PHASE ------------------
        model.train()
        train_loss_total = 0.0
        train_preds: List[int] = []
        train_targets: List[int] = []

        for inputs, targets, _ in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            train_preds.extend(preds)
            train_targets.extend(targets.detach().cpu().numpy())

        train_loss = train_loss_total / len(train_dataset)
        train_acc = accuracy_score(train_targets, train_preds)

        # ------------------ VALIDATION PHASE ------------------
        model.eval()
        val_loss_total = 0.0
        val_preds: List[int] = []
        val_targets: List[int] = []

        with torch.no_grad():
            for inputs, targets, _ in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss_total += loss.item() * inputs.size(0)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(targets.cpu().numpy())

        val_loss = val_loss_total / len(val_dataset)
        val_acc = accuracy_score(val_targets, val_preds)

        # Metrics calculation
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            val_targets, val_preds, average="macro", zero_division=0
        )
        prec_scam, rec_scam, f1_scam, _ = precision_recall_fscore_support(
            val_targets, val_preds, average="binary", pos_label=1, zero_division=0
        )

        epoch_time = time.time() - epoch_start

        logger.info(
            "Epoch [%02d/%02d] (%.1fs) - Train Loss: %.4f, Train Acc: %.2f%% | Val Loss: %.4f, Val Acc: %.2f%%, Val F1: %.4f (Scam F1: %.4f)",
            epoch,
            max_epochs,
            epoch_time,
            train_loss,
            train_acc * 100,
            val_loss,
            val_acc * 100,
            f1_macro,
            f1_scam,
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 5),
            "train_acc": round(float(train_acc), 5),
            "val_loss": round(float(val_loss), 5),
            "val_acc": round(float(val_acc), 5),
            "val_precision_macro": round(float(prec_macro), 5),
            "val_recall_macro": round(float(rec_macro), 5),
            "val_f1_macro": round(float(f1_macro), 5),
            "val_f1_scam": round(float(f1_scam), 5),
            "epoch_duration_sec": round(float(epoch_time), 2),
        })

        # Checkpoint selection strictly on best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_f1 = f1_macro
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_architecture": "AudioResNet18",
                "weights_pretrained": None,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "val_f1_macro": float(f1_macro),
                "val_f1_scam": float(f1_scam),
                "config": {
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "seed": seed,
                    "max_epochs": max_epochs,
                    "early_stopping_patience": patience,
                },
            }
            torch.save(checkpoint, best_checkpoint_path)
            logger.info("  --> Saved new best ResNet18 checkpoint (Val Loss: %.4f, Val Acc: %.2f%%)", val_loss, val_acc * 100)
        else:
            patience_counter += 1
            logger.info("  --> EarlyStopping counter: %d out of %d", patience_counter, patience)
            if patience_counter >= patience:
                logger.info("Early stopping triggered at epoch %d. Best epoch was %d.", epoch, best_epoch)
                break

    total_training_time = time.time() - start_train_time
    logger.info("Training complete in %.2f seconds (%.2f minutes).", total_training_time, total_training_time / 60)

    # Save training_history.json
    history_json_path = exp_dir / "training_history.json"
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info("Saved training history to %s", history_json_path)

    # Save training_history.csv
    history_df = pd.DataFrame(history)
    history_csv_path = exp_dir / "training_history.csv"
    history_df.to_csv(history_csv_path, index=False)

    # Save training curves plot
    plot_training_curves(history_df, exp_dir / "training_curves.png")

    # Save training_config.json
    training_config = {
        "model_architecture": "AudioResNet18",
        "backbone": "torchvision.models.resnet18",
        "pretrained_weights": None,
        "trained_from_scratch": True,
        "in_channels": 1,
        "input_shape": [1, 128, 2320],
        "num_classes": 2,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "dataset_manifests": {
            "train": str(train_manifest.relative_to(root)),
            "validation": str(val_manifest.relative_to(root)),
        },
        "dataset_sample_counts": {
            "train": len(train_dataset),
            "validation": len(val_dataset),
        },
        "class_distributions": {
            "train": train_counts,
            "validation": val_counts,
        },
        "hyperparameters": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "random_seed": seed,
            "loss_function": "CrossEntropyLoss",
            "optimizer": "AdamW",
        },
        "results": {
            "actual_epochs_trained": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": round(float(best_val_loss), 5),
            "best_val_acc": round(float(best_val_acc), 5),
            "best_val_f1_macro": round(float(best_val_f1), 5),
            "total_training_time_seconds": round(float(total_training_time), 2),
            "total_training_time_minutes": round(float(total_training_time / 60), 2),
        },
        "hardware_info": gpu_info,
        "checkpoint_path": str(best_checkpoint_path.relative_to(root)),
    }
    config_json_path = exp_dir / "training_config.json"
    with open(config_json_path, "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)
    logger.info("Saved training configuration to %s", config_json_path)

    return training_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet18 Audio Scam Classifier from scratch on VISHGUARD")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.0005, help="Learning rate (AdamW)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--max-epochs", type=int, default=25, help="Maximum epochs")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    run_training(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
    )
