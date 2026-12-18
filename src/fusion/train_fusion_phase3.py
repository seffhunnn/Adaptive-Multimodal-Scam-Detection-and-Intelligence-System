"""
Phase 3 Multimodal Fusion Model Training Pipeline.

Trains:
  1. EmbeddingFusionMLP (1,024 -> 256 -> 64 -> 2)
  2. ConfidenceAwareLateFusion (5 -> 16 -> 2)
using Phase 3 feature bundles generated from:
  - Newly Improved Audio CNN (with active-frame masked pooling)
  - Robust DistilBERT

Saves checkpoints to:
  - experiments/phase_3/checkpoints/best_embedding_fusion_phase3.pt
  - experiments/phase_3/checkpoints/best_late_fusion_phase3.pt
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

from src.fusion.fusion_model import ConfidenceAwareLateFusion, EmbeddingFusionMLP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_fusion_phase3")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    device: torch.device,
    max_epochs: int,
    patience: int,
    checkpoint_path: Path,
    model_name: str,
) -> Tuple[nn.Module, pd.DataFrame]:
    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    logger.info("Starting Training: %s", model_name)
    logger.info("Device: %s | Max Epochs: %d | Patience: %d", device, max_epochs, patience)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_preds, train_targets = [], []

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * features.size(0)
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            train_preds.extend(preds)
            train_targets.extend(targets.cpu().numpy())

        train_loss = train_loss_total / len(train_loader.dataset)
        train_acc = accuracy_score(train_targets, train_preds)
        train_f1 = f1_score(train_targets, train_preds, average="macro", zero_division=0)

        # Validation
        model.eval()
        val_loss_total = 0.0
        val_preds, val_targets = [], []
        val_probs = []

        with torch.no_grad():
            for features, targets in val_loader:
                features = features.to(device)
                targets = targets.to(device)

                logits = model(features)
                loss = criterion(logits, targets)
                val_loss_total += loss.item() * features.size(0)
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                preds = torch.argmax(logits, dim=-1).cpu().numpy()

                val_probs.extend(probs)
                val_preds.extend(preds)
                val_targets.extend(targets.cpu().numpy())

        val_loss = val_loss_total / len(val_loader.dataset)
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
        try:
            val_auc = roc_auc_score(val_targets, val_probs)
        except Exception:
            val_auc = 0.0

        if scheduler is not None:
            scheduler.step(val_loss)

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "train_f1": round(train_f1, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_f1": round(val_f1, 6),
            "val_auc": round(val_auc, 6),
        }
        history.append(epoch_stats)

        # Model selection: Primary = Validation Macro F1, Secondary = Validation Loss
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
                "val_auc": val_auc,
                "model_name": model_name,
            }
            torch.save(checkpoint, checkpoint_path)
            status_tag = f" * (Best Checkpoint: F1={val_f1*100:.2f}%, Loss={val_loss:.4f})"
        else:
            patience_counter += 1
            status_tag = f" (Patience: {patience_counter}/{patience})"

        logger.info(
            "Epoch %02d/%02d | Train Loss: %.4f Acc: %.2f%% F1: %.2f%% | Val Loss: %.4f Acc: %.2f%% F1: %.2f%%%s",
            epoch, max_epochs, train_loss, train_acc * 100, train_f1 * 100, val_loss, val_acc * 100, val_f1 * 100, status_tag
        )

        if patience_counter >= patience:
            logger.info("Early stopping triggered at epoch %d. Best epoch: %d", epoch, best_epoch)
            break

    # Load best checkpoint
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    logger.info("Loaded best checkpoint from epoch %d with Val F1 = %.4f", best_epoch, best_val_f1)

    return model, pd.DataFrame(history)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training Phase 3 fusion models on device: %s", device)

    bundle_dir = PROJECT_ROOT / "experiments" / "phase_3" / "embeddings"
    ckpt_dir = PROJECT_ROOT / "experiments" / "phase_3" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load bundles
    train_bundle = torch.load(bundle_dir / "train_bundle.pt", weights_only=False)
    val_bundle = torch.load(bundle_dir / "validation_bundle.pt", weights_only=False)
    test_bundle = torch.load(bundle_dir / "test_bundle.pt", weights_only=False)

    train_labels = train_bundle["labels"]
    val_labels = val_bundle["labels"]
    test_labels = test_bundle["labels"]

    # Compute class weights for cross-entropy
    num_legit = (train_labels == 0).sum().item()
    num_scam = (train_labels == 1).sum().item()
    total = len(train_labels)
    class_weights = torch.tensor([total / (2.0 * num_legit), total / (2.0 * num_scam)], dtype=torch.float32).to(device)
    logger.info("Train class distribution: Legit=%d, Scam=%d | Weights: %s", num_legit, num_scam, class_weights.tolist())

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # =========================================================================
    # Model A: EmbeddingFusionMLP (1,024 -> 256 -> 64 -> 2)
    # =========================================================================
    logger.info("=== Training Model A: EmbeddingFusionMLP ===")
    train_joint_ds = TensorDataset(train_bundle["joint_embeddings"], train_labels)
    val_joint_ds = TensorDataset(val_bundle["joint_embeddings"], val_labels)

    train_joint_loader = DataLoader(train_joint_ds, batch_size=32, shuffle=True)
    val_joint_loader = DataLoader(val_joint_ds, batch_size=32, shuffle=False)

    emb_model = EmbeddingFusionMLP(input_dim=1024, hidden_dim1=256, hidden_dim2=64, num_classes=2, dropout_rate=0.3).to(device)
    emb_optimizer = torch.optim.AdamW(emb_model.parameters(), lr=1e-3, weight_decay=1e-2)
    emb_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(emb_optimizer, mode="min", factor=0.5, patience=3)

    emb_ckpt_path = ckpt_dir / "best_embedding_fusion_phase3.pt"
    best_emb_model, emb_history = train_single_model(
        model=emb_model,
        train_loader=train_joint_loader,
        val_loader=val_joint_loader,
        criterion=criterion,
        optimizer=emb_optimizer,
        scheduler=emb_scheduler,
        device=device,
        max_epochs=40,
        patience=8,
        checkpoint_path=emb_ckpt_path,
        model_name="EmbeddingFusionMLP_Phase3",
    )
    emb_history.to_csv(ckpt_dir / "embedding_fusion_history.csv", index=False)

    # =========================================================================
    # Model B: ConfidenceAwareLateFusion (5 -> 16 -> 2)
    # =========================================================================
    logger.info("=== Training Model B: ConfidenceAwareLateFusion ===")
    train_late_ds = TensorDataset(train_bundle["late_features"], train_labels)
    val_late_ds = TensorDataset(val_bundle["late_features"], val_labels)

    train_late_loader = DataLoader(train_late_ds, batch_size=32, shuffle=True)
    val_late_loader = DataLoader(val_late_ds, batch_size=32, shuffle=False)

    late_model = ConfidenceAwareLateFusion(input_dim=5, hidden_dim=16, num_classes=2, dropout_rate=0.1).to(device)
    late_optimizer = torch.optim.AdamW(late_model.parameters(), lr=1e-3, weight_decay=1e-3)
    late_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(late_optimizer, mode="min", factor=0.5, patience=3)

    late_ckpt_path = ckpt_dir / "best_late_fusion_phase3.pt"
    best_late_model, late_history = train_single_model(
        model=late_model,
        train_loader=train_late_loader,
        val_loader=val_late_loader,
        criterion=criterion,
        optimizer=late_optimizer,
        scheduler=late_scheduler,
        device=device,
        max_epochs=40,
        patience=8,
        checkpoint_path=late_ckpt_path,
        model_name="ConfidenceAwareLateFusion_Phase3",
    )
    late_history.to_csv(ckpt_dir / "late_fusion_history.csv", index=False)

    logger.info("Phase 3 fusion model retraining completed successfully!")


if __name__ == "__main__":
    main()

