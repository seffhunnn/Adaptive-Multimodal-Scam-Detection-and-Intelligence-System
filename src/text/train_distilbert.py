"""
DistilBERT Training Pipeline for VISHGUARD Text Scam Classification.

Fine-tunes distilbert-base-uncased on call transcripts using the verified
Phase 3 stratified group train/validation splits.

Specifications:
  - Optimizer: AdamW (lr=2e-5, weight_decay=0.01)
  - Scheduler: Linear warmup (10% of total steps) with decay
  - Batch Size: 8
  - Max Sequence Length: 128 (covers 100% of transcripts without truncation)
  - Loss Function: CrossEntropyLoss
  - Maximum Epochs: 10
  - Early Stopping: Monitored on validation loss (patience=3)
  - Random Seed: 42
  - Hardware: NVIDIA GeForce RTX 2050 CUDA GPU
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.distilbert_model import DistilBertScamClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_distilbert")


def set_seed(seed: int = 42) -> None:
    """Ensure strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class VishguardTranscriptDataset(Dataset):
    """
    PyTorch Dataset tokenizing call transcripts for DistilBERT.
    """

    def __init__(
        self,
        manifest_path: Path,
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 128,
    ) -> None:
        self.df = pd.read_csv(manifest_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        self.records = []
        for _, row in self.df.iterrows():
            text = str(row["text"])
            lbl = int(row["label_idx"])
            rec_id = str(row["recording_id"])
            self.records.append((text, lbl, rec_id))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        text, label, rec_id = self.records[idx]
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "recording_id": rec_id,
        }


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
    ax1.set_title("DistilBERT Cross-Entropy Loss", fontsize=12, fontweight="bold")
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
    ax2.set_title("DistilBERT Accuracy (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.legend(frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("DistilBERT Text Branch Training & Validation Dynamics", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved training curves plot to %s", output_path)


def run_training(
    project_root: Optional[Path] = None,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    max_epochs: int = 10,
    patience: int = 3,
    max_length: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute end-to-end DistilBERT training with validation-based early stopping."""
    root = project_root or PROJECT_ROOT
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = {
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if device.type == "cuda" else None,
    }
    logger.info("Training DistilBERT on device: %s (%s)", device, gpu_info["device_name"])

    # Output paths
    model_save_dir = root / "models" / "text" / "best_distilbert"
    exp_dir = root / "experiments" / "distilbert_vishguard"
    model_save_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = root / "datasets" / "processed" / "VISHGUARD" / "splits" / "transcripts_train.csv"
    val_manifest = root / "datasets" / "processed" / "VISHGUARD" / "splits" / "transcripts_validation.csv"

    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError("Transcript manifests missing! Run text_preprocessing.py first.")

    train_dataset = VishguardTranscriptDataset(train_manifest, max_length=max_length)
    val_dataset = VishguardTranscriptDataset(val_manifest, max_length=max_length)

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

    logger.info("Train batches: %d (N=%d), Val batches: %d (N=%d)", len(train_loader), len(train_dataset), len(val_loader), len(val_dataset))

    model = DistilBertScamClassifier(num_classes=2, dropout_rate=0.2).to(device)

    # Optimizer with weight decay exclusion for bias and LayerNorm
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)

    total_training_steps = len(train_loader) * max_epochs
    warmup_steps = int(total_training_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: List[Dict[str, Any]] = []

    best_checkpoint_path = model_save_dir / "pytorch_model.bin"
    exp_checkpoint_dir = exp_dir / "best_model"
    exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_train_time = time.time()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()

        # ------------------ TRAINING ------------------
        model.train()
        train_loss_total = 0.0
        train_preds: List[int] = []
        train_targets: List[int] = []

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad()
            out = model(input_ids, attention_mask, labels=labels)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss_total += loss.item() * input_ids.size(0)
            preds = torch.argmax(out["logits"], dim=1).detach().cpu().numpy()
            train_preds.extend(preds)
            train_targets.extend(labels.detach().cpu().numpy())

        train_loss = train_loss_total / len(train_dataset)
        train_acc = accuracy_score(train_targets, train_preds)

        # ------------------ VALIDATION ------------------
        model.eval()
        val_loss_total = 0.0
        val_preds: List[int] = []
        val_targets: List[int] = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                out = model(input_ids, attention_mask, labels=labels)
                loss = out["loss"]

                val_loss_total += loss.item() * input_ids.size(0)
                preds = torch.argmax(out["logits"], dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.cpu().numpy())

        val_loss = val_loss_total / len(val_dataset)
        val_acc = accuracy_score(val_targets, val_preds)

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
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_precision_macro": round(prec_macro, 5),
            "val_recall_macro": round(rec_macro, 5),
            "val_f1_macro": round(f1_macro, 5),
            "val_f1_scam": round(f1_scam, 5),
            "epoch_duration_sec": round(epoch_time, 2),
        })

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            # Save checkpoint state dict and model config
            torch.save(model.state_dict(), best_checkpoint_path)
            torch.save(model.state_dict(), exp_checkpoint_dir / "pytorch_model.bin")
            model.distilbert_model.config.save_pretrained(model_save_dir)
            model.distilbert_model.config.save_pretrained(exp_checkpoint_dir)
            train_dataset.tokenizer.save_pretrained(model_save_dir)
            train_dataset.tokenizer.save_pretrained(exp_checkpoint_dir)
            logger.info("  --> Saved new best DistilBERT checkpoint (Val Loss: %.4f)", val_loss)
        else:
            patience_counter += 1
            logger.info("  --> EarlyStopping counter: %d out of %d", patience_counter, patience)
            if patience_counter >= patience:
                logger.info("Early stopping triggered at epoch %d. Best epoch was %d.", epoch, best_epoch)
                break

    total_training_time = time.time() - start_train_time
    logger.info("Training complete in %.2f seconds (%.2f minutes).", total_training_time, total_training_time / 60)

    # Save training history
    history_df = pd.DataFrame(history)
    history_csv_path = exp_dir / "training_history.csv"
    history_df.to_csv(history_csv_path, index=False)
    logger.info("Saved training history to %s", history_csv_path)

    # Save training curves plot
    plot_training_curves(history_df, exp_dir / "training_curves.png")

    # Save configuration
    exp_config = {
        "model_name": "distilbert-base-uncased",
        "num_classes": 2,
        "max_length": max_length,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "actual_epochs": len(history),
        "best_epoch": best_epoch,
        "early_stopping_patience": patience,
        "random_seed": seed,
        "total_training_time_seconds": round(total_training_time, 2),
        "gpu_info": gpu_info,
        "checkpoint_dir": str(model_save_dir),
    }
    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(exp_config, f, indent=2)

    return {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "total_epochs": len(history),
        "training_time_sec": round(total_training_time, 2),
        "checkpoint_dir": str(model_save_dir),
        "history_df": history_df,
        "gpu_info": gpu_info,
    }


def main():
    parser = argparse.ArgumentParser(description="Train DistilBERT on VISHGUARD transcripts")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="Max epochs")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--max-length", type=int, default=128, help="Max token sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    res = run_training(
        project_root=PROJECT_ROOT,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_epochs=args.epochs,
        patience=args.patience,
        max_length=args.max_length,
        seed=args.seed,
    )

    print("\n" + "=" * 60)
    print("DISTILBERT TRAINING COMPLETE")
    print("=" * 60)
    print(f"Device:          {res['gpu_info']['device_name']}")
    print(f"Best Epoch:      {res['best_epoch']} / {res['total_epochs']}")
    print(f"Best Val Loss:   {res['best_val_loss']}")
    print(f"Training Time:   {res['training_time_sec']}s ({res['training_time_sec']/60:.2f} mins)")
    print(f"Best Checkpoint: {res['checkpoint_dir']}")
    print("=" * 60)


if __name__ == "__main__":
    main()

