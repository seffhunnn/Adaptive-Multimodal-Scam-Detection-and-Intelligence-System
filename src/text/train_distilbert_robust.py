"""
Robust DistilBERT Fine-Tuning Pipeline for Multimodal Scam Detection.
Trains DistilBERT on augmented conversational transcripts (incorporating legitimate commercial
customer-service dialogues) to eliminate lexical bias on commercial words (review, shopping,
orders, products, delivery, company).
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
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
logger = logging.getLogger("train_distilbert_robust")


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


class RobustTranscriptDataset(Dataset):
    """Dataset for fine-tuning DistilBERT on call transcripts."""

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


def evaluate_text_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> Dict[str, float]:
    """Evaluate text classifier."""
    model.eval()
    total_loss = 0.0
    all_preds, all_probs, all_targets = [], [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            out = model(input_ids, attention_mask)
            logits = out["logits"]
            loss = criterion(logits, labels)
            total_loss += loss.item() * input_ids.size(0)

            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())

    n_samples = len(all_targets)
    avg_loss = total_loss / n_samples
    acc = float(accuracy_score(all_targets, all_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro", zero_division=0)
    
    prec_cls, rec_cls, _, _ = precision_recall_fscore_support(all_targets, all_preds, average=None, zero_division=0)
    specificity = float(rec_cls[0]) if len(rec_cls) > 0 else 0.0
    scam_recall = float(rec_cls[1]) if len(rec_cls) > 1 else 0.0

    try:
        auc = float(roc_auc_score(all_targets, all_probs))
    except Exception:
        auc = 0.5

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": float(f1),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "specificity": specificity,
        "scam_recall": scam_recall,
        "roc_auc": auc,
    }


def train_robust_distilbert(
    train_manifest: Path,
    val_manifest: Path,
    test_manifest: Path,
    output_dir: Path,
    batch_size: int = 8,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    epochs: int = 6,
    patience: int = 3,
    seed: int = 42,
) -> Tuple[nn.Module, Path]:
    """Train robust DistilBERT model."""
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Fine-tuning Robust DistilBERT on {device}...")

    train_ds = RobustTranscriptDataset(train_manifest)
    val_ds = RobustTranscriptDataset(val_manifest)
    test_ds = RobustTranscriptDataset(test_manifest)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = DistilBertScamClassifier(num_classes=2, dropout_rate=0.2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_loss = float("inf")
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    best_weights_path = output_dir / "pytorch_model.bin"

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            out = model(input_ids, attention_mask)
            logits = out["logits"]
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item() * input_ids.size(0)
            train_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            train_targets.extend(labels.cpu().numpy())

        train_loss_avg = train_loss / len(train_targets)
        train_acc = accuracy_score(train_targets, train_preds)

        val_metrics = evaluate_text_model(model, val_loader, device, criterion)
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss_avg:.4f}, Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']*100:.1f}%, "
            f"F1: {val_metrics['macro_f1']*100:.1f}%, Spec: {val_metrics['specificity']*100:.1f}%, "
            f"Rec: {val_metrics['scam_recall']*100:.1f}% | LR: {current_lr:.7f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss_avg,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_f1": val_metrics["macro_f1"],
            "val_specificity": val_metrics["specificity"],
            "val_recall": val_metrics["scam_recall"],
        })

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(model.state_dict(), best_weights_path)
            # Also save config
            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            tokenizer.save_pretrained(output_dir)
            with open(output_dir / "training_config.json", "w") as f:
                json.dump({
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "val_f1": best_val_f1,
                    "batch_size": batch_size,
                    "lr": lr,
                }, f, indent=2)
            logger.info(f"==> Saved new best DistilBERT weights to {best_weights_path} (Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

    # Evaluate best model on official test set
    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=False))
    test_metrics = evaluate_text_model(model, test_loader, device, criterion)

    logger.info(
        f"\n=======================================================\n"
        f"Robust DistilBERT Test Set Evaluation (Best Epoch {best_epoch}):\n"
        f"  Test Loss:        {test_metrics['loss']:.4f}\n"
        f"  Test Accuracy:    {test_metrics['accuracy']*100:.2f}%\n"
        f"  Test Macro F1:    {test_metrics['macro_f1']*100:.2f}%\n"
        f"  Test Specificity: {test_metrics['specificity']*100:.2f}%\n"
        f"  Test Scam Recall: {test_metrics['scam_recall']*100:.2f}%\n"
        f"  Test ROC-AUC:     {test_metrics['roc_auc']:.4f}\n"
        f"=======================================================\n"
    )

    pd.DataFrame(history).to_csv(output_dir / "distilbert_history.csv", index=False)
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    return model, best_weights_path


if __name__ == "__main__":
    configs_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "configs"
    splits_dir = PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "splits"
    out_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints" / "distilbert_robust"
    
    train_robust_distilbert(
        train_manifest=configs_dir / "transcripts_train_augmented.csv",
        val_manifest=configs_dir / "transcripts_val_augmented.csv",
        test_manifest=splits_dir / "transcripts_test.csv",
        output_dir=out_dir,
        batch_size=8,
        lr=2e-5,
        epochs=6,
        patience=3,
    )

