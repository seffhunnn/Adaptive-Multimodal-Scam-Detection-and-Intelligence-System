"""
Robust Multimodal Feature and Probability Extraction Pipeline.
Extracts aligned representations using:
  1. Improved Robust Audio CNN (experiments/phase_9_3/checkpoints/best_audio_cnn_robust.pt)
  2. Improved Robust DistilBERT (experiments/phase_9_3/checkpoints/distilbert_robust/pytorch_model.bin)

Generates:
  - 1,024-dimensional joint embeddings (256 audio + 768 text)
  - 5-dimensional decision signals [p_audio, p_text, c_audio, c_text, |p_audio - p_text|]
Saves feature bundles under datasets/features/VISHGUARD/fusion_robust/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.cnn_model import AudioScamCNN
from src.audio.train_cnn import VishguardMelDataset
from src.text.distilbert_model import DistilBertScamClassifier
from src.text.train_distilbert import VishguardTranscriptDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fusion_feature_extraction_robust")


def extract_robust_features(
    project_root: Optional[Path] = None,
    output_fusion_dir: Optional[Path] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Extract aligned multimodal features using improved models."""
    root = project_root or PROJECT_ROOT
    fusion_dir = output_fusion_dir or root / "datasets" / "features" / "VISHGUARD" / "fusion_robust"
    fusion_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Extracting robust multimodal features on device: %s", device)

    # 1. Load Improved Robust Audio CNN
    audio_ckpt_path = root / "experiments" / "phase_9_3" / "checkpoints" / "best_audio_cnn_robust.pt"
    if not audio_ckpt_path.exists():
        raise FileNotFoundError(f"Robust Audio CNN checkpoint not found at {audio_ckpt_path}")
    audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(device)
    audio_ckpt = torch.load(audio_ckpt_path, map_location=device, weights_only=False)
    audio_model.load_state_dict(audio_ckpt["model_state_dict"])
    audio_model.eval()
    logger.info("Loaded Robust Audio CNN checkpoint from %s", audio_ckpt_path)

    # 2. Load Improved Robust DistilBERT
    text_ckpt_dir = root / "experiments" / "phase_9_3" / "checkpoints" / "distilbert_robust"
    text_weights_path = text_ckpt_dir / "pytorch_model.bin"
    if not text_weights_path.exists():
        raise FileNotFoundError(f"Robust DistilBERT weights not found at {text_weights_path}")
    text_model = DistilBertScamClassifier(num_classes=2).to(device)
    text_state = torch.load(text_weights_path, map_location=device, weights_only=False)
    text_model.load_state_dict(text_state)
    text_model.eval()
    logger.info("Loaded Robust DistilBERT checkpoint from %s", text_ckpt_dir)

    split_summaries: Dict[str, Any] = {}
    total_start = time.time()

    for split_name in ["train", "validation", "test"]:
        split_start = time.time()
        logger.info("Processing %s split...", split_name)

        audio_manifest = root / "datasets" / "features" / "VISHGUARD" / f"{split_name}_features.csv"
        text_manifest = root / "datasets" / "processed" / "VISHGUARD" / "splits" / f"transcripts_{split_name}.csv"

        if not audio_manifest.exists() or not text_manifest.exists():
            raise FileNotFoundError(f"Missing manifest for split {split_name}")

        audio_ds = VishguardMelDataset(audio_manifest, root)
        text_ds = VishguardTranscriptDataset(text_manifest, max_length=128)

        # Verification of sample alignment
        audio_ids = [rec[2] for rec in audio_ds.records]
        text_ids = [rec[2] for rec in text_ds.records]
        if audio_ids != text_ids:
            raise ValueError(f"Recording ID mismatch in split {split_name}!")

        audio_labels = [rec[1] for rec in audio_ds.records]
        text_labels = [rec[1] for rec in text_ds.records]
        if audio_labels != text_labels:
            raise ValueError(f"Label mismatch in split {split_name}!")

        audio_loader = DataLoader(audio_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        text_loader = DataLoader(text_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        joint_embeddings_list: List[torch.Tensor] = []
        audio_embeddings_list: List[torch.Tensor] = []
        text_embeddings_list: List[torch.Tensor] = []
        late_features_list: List[torch.Tensor] = []
        labels_list: List[int] = []
        recording_ids_list: List[str] = []

        with torch.no_grad():
            for (audio_batch, text_batch) in zip(audio_loader, text_loader):
                mel_x, a_lbl, a_id = audio_batch
                t_ids = text_batch["input_ids"]
                t_mask = text_batch["attention_mask"]

                mel_x = mel_x.to(device, non_blocking=True)
                t_ids = t_ids.to(device, non_blocking=True)
                t_mask = t_mask.to(device, non_blocking=True)

                # Audio branch outputs
                a_logits = audio_model(mel_x)
                a_emb = audio_model.extract_features(mel_x)  # [B, 256]
                a_probs = F.softmax(a_logits, dim=-1)         # [B, 2]
                a_scam_p = a_probs[:, 1]
                a_conf = torch.max(a_probs, dim=-1)[0]

                # Text branch outputs
                t_out = text_model(t_ids, t_mask)
                t_logits = t_out["logits"]
                t_emb = text_model.extract_features(t_ids, t_mask)  # [B, 768]
                t_probs = F.softmax(t_logits, dim=-1)               # [B, 2]
                t_scam_p = t_probs[:, 1]
                t_conf = torch.max(t_probs, dim=-1)[0]

                # Disagreement signal
                disagreement = torch.abs(a_scam_p - t_scam_p)

                # Joint 1,024-dimensional concatenated embedding
                joint_emb = torch.cat([a_emb, t_emb], dim=-1)  # [B, 1024]

                # 5-dim decision signal
                late_feats = torch.stack([a_scam_p, t_scam_p, a_conf, t_conf, disagreement], dim=-1)

                joint_embeddings_list.append(joint_emb.cpu())
                audio_embeddings_list.append(a_emb.cpu())
                text_embeddings_list.append(t_emb.cpu())
                late_features_list.append(late_feats.cpu())
                labels_list.extend(a_lbl.numpy())
                recording_ids_list.extend(a_id)

        # Assemble full bundle
        joint_tensor = torch.cat(joint_embeddings_list, dim=0)
        audio_tensor = torch.cat(audio_embeddings_list, dim=0)
        text_tensor = torch.cat(text_embeddings_list, dim=0)
        late_tensor = torch.cat(late_features_list, dim=0)
        labels_tensor = torch.tensor(labels_list, dtype=torch.long)

        bundle = {
            "split": split_name,
            "recording_ids": recording_ids_list,
            "labels": labels_tensor,
            "joint_embeddings": joint_tensor,
            "audio_embeddings": audio_tensor,
            "text_embeddings": text_tensor,
            "late_features": late_tensor,
        }

        bundle_path = fusion_dir / f"{split_name}_bundle.pt"
        torch.save(bundle, bundle_path)
        logger.info(
            "Saved %s bundle to %s (Samples: %d, Joint shape: %s, Late shape: %s, Time: %.2fs)",
            split_name, bundle_path, len(labels_list), list(joint_tensor.shape), list(late_tensor.shape), time.time() - split_start
        )

        split_summaries[split_name] = {
            "num_samples": len(labels_list),
            "bundle_file": str(bundle_path),
            "joint_shape": list(joint_tensor.shape),
            "late_shape": list(late_tensor.shape),
        }

    logger.info("All multimodal feature bundles generated in %.2fs", time.time() - total_start)
    return split_summaries


if __name__ == "__main__":
    extract_robust_features()

