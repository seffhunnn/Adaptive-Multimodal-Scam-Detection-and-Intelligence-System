"""
Robust Multimodal Fusion Model Training and Evaluation Pipeline.

Trains both:
  1. EmbeddingFusionMLP (Intermediate Concatenated Representation Fusion: 1,024 -> 256 -> 64 -> 2)
  2. ConfidenceAwareLateFusion (Decision-Level Meta-Classifier: 5 -> 16 -> 2)
using features extracted from the robust Audio CNN and robust DistilBERT models.

Saves checkpoints to:
  - experiments/phase_9_3/checkpoints/best_embedding_fusion_robust.pt
  - experiments/phase_9_3/checkpoints/best_late_fusion_robust.pt
"""

from __future__ import annotations

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
)

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.fusion_model import EmbeddingFusionMLP, ConfidenceAwareLateFusion


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_robust_bundles(
    bundle_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    train_bundle = torch.load(bundle_dir / "train_bundle.pt", weights_only=False)
    val_bundle = torch.load(bundle_dir / "validation_bundle.pt", weights_only=False)
    test_bundle = torch.load(bundle_dir / "test_bundle.pt", weights_only=False)
    return train_bundle, val_bundle, test_bundle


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
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0

    print(f"\n=======================================================")
    print(f"Starting Training: {model_name}")
    print(f"Device: {device} | Max Epochs: {max_epochs} | Patience: {patience}")
    print(f"=======================================================")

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

        with torch.no_grad():
            for features, targets in val_loader:
                features = features.to(device)
                targets = targets.to(device)

                logits = model(features)
                loss = criterion(logits, targets)
                val_loss_total += loss.item() * features.size(0)
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(targets.cpu().numpy())

        val_loss = val_loss_total / len(val_loader.dataset)
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)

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
        }
        history.append(epoch_stats)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
                "model_name": model_name,
            }
            torch.save(checkpoint, checkpoint_path)
            star = " * (Best Checkpoint Saved)"
        else:
            patience_counter += 1
            star = f" (Patience {patience_counter}/{patience})"

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% F1: {train_f1*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% F1: {val_f1*100:.2f}%{star}"
        )

        if patience_counter >= patience:
            print(f"\n[Early Stopping Triggered] No improvement in validation loss for {patience} epochs.")
            break

    print(
        f"\n{model_name} Training Completed. Best Epoch: {best_epoch} | "
        f"Val Loss: {best_val_loss:.4f} | Val Acc: {best_val_acc*100:.2f}% | Val F1: {best_val_f1*100:.2f}%"
    )

    # Reload best weights
    best_checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    return model, pd.DataFrame(history)


def evaluate_test_set(
    model: nn.Module,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    device: torch.device,
    model_name: str,
) -> Dict[str, Any]:
    model.eval()
    with torch.no_grad():
        feats = test_features.to(device)
        logits = model(feats)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

    y_true = test_labels.numpy()
    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, zero_division=0)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    auc = roc_auc_score(y_true, probs)
    loss = log_loss(y_true, np.column_stack([1 - probs, probs]))

    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(f"\n--- {model_name} Test Results ---")
    print(f"Accuracy:    {acc * 100:.2f}%")
    print(f"Recall:      {rec * 100:.2f}% (Scam Sensitivity)")
    print(f"Specificity: {spec * 100:.2f}% (Legit Correct)")
    print(f"Precision:   {prec * 100:.2f}%")
    print(f"F1 Score:    {f1 * 100:.2f}%")
    print(f"ROC-AUC:     {auc:.4f}")
    print(f"Log Loss:    {loss:.4f}")
    print(f"Confusion Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

    return {
        "model": model_name,
        "accuracy": round(float(acc), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "precision": round(float(prec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "log_loss": round(float(loss), 4),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    bundle_dir = PROJECT_ROOT / "datasets" / "features" / "VISHGUARD" / "fusion_robust"
    checkpoints_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "checkpoints"
    eval_dir = PROJECT_ROOT / "experiments" / "phase_9_3" / "evaluations"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    print("Loading robust fusion bundles...")
    train_bundle, val_bundle, test_bundle = load_robust_bundles(bundle_dir)

    train_labels = train_bundle["labels"]
    val_labels = val_bundle["labels"]
    test_labels = test_bundle["labels"]

    # ----------------------------------------------------
    # 1. Train Robust EmbeddingFusionMLP
    # ----------------------------------------------------
    train_joint = train_bundle["joint_embeddings"]
    val_joint = val_bundle["joint_embeddings"]
    test_joint = test_bundle["joint_embeddings"]

    emb_train_ds = TensorDataset(train_joint, train_labels)
    emb_val_ds = TensorDataset(val_joint, val_labels)

    emb_train_loader = DataLoader(emb_train_ds, batch_size=32, shuffle=True)
    emb_val_loader = DataLoader(emb_val_ds, batch_size=32, shuffle=False)

    emb_model = EmbeddingFusionMLP(
        input_dim=1024,
        hidden_dim1=256,
        hidden_dim2=64,
        num_classes=2,
        dropout_rate=0.3,
    ).to(device)

    emb_criterion = nn.CrossEntropyLoss()
    emb_optimizer = torch.optim.AdamW(emb_model.parameters(), lr=1e-3, weight_decay=1e-4)
    emb_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        emb_optimizer, mode="min", factor=0.5, patience=2
    )

    emb_checkpoint_path = checkpoints_dir / "best_embedding_fusion_robust.pt"
    best_emb_model, emb_history_df = train_single_model(
        model=emb_model,
        train_loader=emb_train_loader,
        val_loader=emb_val_loader,
        criterion=emb_criterion,
        optimizer=emb_optimizer,
        scheduler=emb_scheduler,
        device=device,
        max_epochs=40,
        patience=8,
        checkpoint_path=emb_checkpoint_path,
        model_name="EmbeddingFusionMLP (Robust)",
    )

    emb_history_path = eval_dir / "embedding_training_history_robust.csv"
    emb_history_df.to_csv(emb_history_path, index=False)
    emb_test_metrics = evaluate_test_set(
        best_emb_model, test_joint, test_labels, device, "EmbeddingFusionMLP (Robust)"
    )

    # ----------------------------------------------------
    # 2. Train Robust ConfidenceAwareLateFusion
    # ----------------------------------------------------
    train_late = train_bundle["late_features"]
    val_late = val_bundle["late_features"]
    test_late = test_bundle["late_features"]

    late_train_ds = TensorDataset(train_late, train_labels)
    late_val_ds = TensorDataset(val_late, val_labels)

    late_train_loader = DataLoader(late_train_ds, batch_size=32, shuffle=True)
    late_val_loader = DataLoader(late_val_ds, batch_size=32, shuffle=False)

    late_model = ConfidenceAwareLateFusion(
        input_dim=5,
        hidden_dim=16,
        num_classes=2,
        dropout_rate=0.1,
    ).to(device)

    late_criterion = nn.CrossEntropyLoss()
    late_optimizer = torch.optim.AdamW(late_model.parameters(), lr=2e-3, weight_decay=1e-4)
    late_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        late_optimizer, mode="min", factor=0.5, patience=3
    )

    late_checkpoint_path = checkpoints_dir / "best_late_fusion_robust.pt"
    best_late_model, late_history_df = train_single_model(
        model=late_model,
        train_loader=late_train_loader,
        val_loader=late_val_loader,
        criterion=late_criterion,
        optimizer=late_optimizer,
        scheduler=late_scheduler,
        device=device,
        max_epochs=40,
        patience=8,
        checkpoint_path=late_checkpoint_path,
        model_name="ConfidenceAwareLateFusion (Robust)",
    )

    late_history_path = eval_dir / "late_training_history_robust.csv"
    late_history_df.to_csv(late_history_path, index=False)
    late_test_metrics = evaluate_test_set(
        best_late_model, test_late, test_labels, device, "ConfidenceAwareLateFusion (Robust)"
    )

    # Save summary metrics
    fusion_summary = {
        "embedding_fusion": emb_test_metrics,
        "late_fusion": late_test_metrics,
    }
    with open(eval_dir / "robust_fusion_test_metrics.json", "w") as f:
        json.dump(fusion_summary, f, indent=2)
    print(f"\nSaved test metrics to {eval_dir / 'robust_fusion_test_metrics.json'}")


if __name__ == "__main__":
    main()

