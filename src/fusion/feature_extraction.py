"""
Multimodal Feature and Probability Extraction Pipeline.

Extracts:
  1. 256-dimensional acoustic embeddings and probabilities from AudioScamCNN.
  2. 768-dimensional contextual text embeddings and probabilities from DistilBertScamClassifier.
  3. 1,024-dimensional concatenated joint embeddings (256 audio + 768 text).
  4. Decision and confidence signals (audio prob, text prob, audio conf, text conf, disagreement).

Strictly adheres to Phase 3 stratified group partitions (train, validation, test)
and verifies 100% recording-level alignment.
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
logger = logging.getLogger("fusion_feature_extraction")


def extract_multimodal_features(
    project_root: Optional[Path] = None,
    output_fusion_dir: Optional[Path] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """
    Extract aligned audio, text, and joint multimodal representations across all splits.
    """
    root = project_root or PROJECT_ROOT
    fusion_dir = output_fusion_dir or root / "datasets" / "features" / "VISHGUARD" / "fusion"
    fusion_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Extracting multimodal features on device: %s", device)

    # 1. Load Audio CNN
    audio_ckpt_path = root / "models" / "audio" / "best_audio_cnn.pt"
    if not audio_ckpt_path.exists():
        raise FileNotFoundError(f"Audio CNN checkpoint not found at {audio_ckpt_path}")
    audio_model = AudioScamCNN(in_channels=1, num_classes=2).to(device)
    audio_ckpt = torch.load(audio_ckpt_path, map_location=device, weights_only=False)
    audio_model.load_state_dict(audio_ckpt["model_state_dict"])
    audio_model.eval()
    logger.info("Loaded Audio CNN checkpoint (Val Loss: %.4f)", audio_ckpt.get("val_loss", 0.0))

    # 2. Load DistilBERT
    text_ckpt_dir = root / "models" / "text" / "best_distilbert"
    text_weights_path = text_ckpt_dir / "pytorch_model.bin"
    if not text_weights_path.exists():
        raise FileNotFoundError(f"DistilBERT weights not found at {text_weights_path}")
    text_model = DistilBertScamClassifier(num_classes=2).to(device)
    text_state = torch.load(text_weights_path, map_location=device, weights_only=False)
    text_model.load_state_dict(text_state)
    text_model.eval()
    logger.info("Loaded DistilBERT checkpoint from %s", text_ckpt_dir)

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

        split_out_dir = fusion_dir / split_name
        split_out_dir.mkdir(parents=True, exist_ok=True)

        joint_embeddings_list: List[torch.Tensor] = []
        audio_embeddings_list: List[torch.Tensor] = []
        text_embeddings_list: List[torch.Tensor] = []
        late_features_list: List[torch.Tensor] = []
        labels_list: List[int] = []
        recording_ids_list: List[str] = []
        manifest_rows: List[Dict[str, Any]] = []

        with torch.no_grad():
            for (audio_batch, text_batch) in zip(audio_loader, text_loader):
                mel_x, a_lbl, a_id = audio_batch
                t_ids = text_batch["input_ids"]
                t_mask = text_batch["attention_mask"]
                t_lbl = text_batch["label"]
                t_id = text_batch["recording_id"]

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

                # Confidence-aware late fusion feature vector [5]:
                # [audio_scam_prob, text_scam_prob, audio_conf, text_conf, disagreement]
                late_feats = torch.stack([a_scam_p, t_scam_p, a_conf, t_conf, disagreement], dim=-1)

                # Move to CPU for serialization
                joint_emb_cpu = joint_emb.cpu()
                a_emb_cpu = a_emb.cpu()
                t_emb_cpu = t_emb.cpu()
                late_feats_cpu = late_feats.cpu()

                for b in range(joint_emb.size(0)):
                    rec_id = a_id[b]
                    lbl = a_lbl[b].item()

                    record_dict = {
                        "recording_id": rec_id,
                        "label_idx": lbl,
                        "label": "scam" if lbl == 1 else "legitimate",
                        "audio_embedding": a_emb_cpu[b],
                        "text_embedding": t_emb_cpu[b],
                        "joint_embedding": joint_emb_cpu[b],
                        "audio_scam_prob": float(a_scam_p[b].cpu()),
                        "text_scam_prob": float(t_scam_p[b].cpu()),
                        "audio_confidence": float(a_conf[b].cpu()),
                        "text_confidence": float(t_conf[b].cpu()),
                        "disagreement": float(disagreement[b].cpu()),
                    }

                    # Save individual .pt file
                    pt_file = split_out_dir / f"{rec_id}.pt"
                    torch.save(record_dict, pt_file)

                    manifest_rows.append({
                        "recording_id": rec_id,
                        "split": split_name,
                        "label": record_dict["label"],
                        "label_idx": lbl,
                        "feature_file_path": str(pt_file.relative_to(root)).replace("\\", "/"),
                        "audio_scam_prob": round(record_dict["audio_scam_prob"], 5),
                        "text_scam_prob": round(record_dict["text_scam_prob"], 5),
                        "audio_confidence": round(record_dict["audio_confidence"], 5),
                        "text_confidence": round(record_dict["text_confidence"], 5),
                        "disagreement": round(record_dict["disagreement"], 5),
                    })

                joint_embeddings_list.append(joint_emb_cpu)
                audio_embeddings_list.append(a_emb_cpu)
                text_embeddings_list.append(t_emb_cpu)
                late_features_list.append(late_feats_cpu)
                labels_list.extend(a_lbl.tolist())
                recording_ids_list.extend(a_id)

        # Consolidate into full split tensor bundle for ultra-fast training & analysis
        split_bundle = {
            "split": split_name,
            "recording_ids": recording_ids_list,
            "labels": torch.tensor(labels_list, dtype=torch.long),
            "joint_embeddings": torch.cat(joint_embeddings_list, dim=0),      # [N, 1024]
            "audio_embeddings": torch.cat(audio_embeddings_list, dim=0),      # [N, 256]
            "text_embeddings": torch.cat(text_embeddings_list, dim=0),        # [N, 768]
            "late_features": torch.cat(late_features_list, dim=0),            # [N, 5]
        }
        bundle_path = fusion_dir / f"{split_name}_bundle.pt"
        torch.save(split_bundle, bundle_path)

        # Save manifest CSV
        manifest_df = pd.DataFrame(manifest_rows)
        manifest_path = fusion_dir / f"{split_name}_fusion_manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)

        split_duration = time.time() - split_start
        split_summaries[split_name] = {
            "recordings": len(recording_ids_list),
            "joint_shape": list(split_bundle["joint_embeddings"].shape),
            "audio_shape": list(split_bundle["audio_embeddings"].shape),
            "text_shape": list(split_bundle["text_embeddings"].shape),
            "late_features_shape": list(split_bundle["late_features"].shape),
            "bundle_path": str(bundle_path),
            "duration_sec": round(split_duration, 2),
        }
        logger.info(
            "Completed %s split in %.2fs: %d tensors extracted (Joint Shape: %s)",
            split_name,
            split_duration,
            len(recording_ids_list),
            list(split_bundle["joint_embeddings"].shape),
        )

    total_time = time.time() - total_start
    logger.info("All multimodal features extracted in %.2f seconds.", total_time)

    # Save summary metadata JSON
    extraction_config = {
        "audio_model": str(audio_ckpt_path),
        "text_model": str(text_ckpt_dir),
        "embedding_dimensions": {
            "audio": 256,
            "text": 768,
            "joint": 1024,
            "late_features": 5,
        },
        "split_summaries": split_summaries,
        "total_extraction_time_seconds": round(total_time, 2),
    }
    with open(fusion_dir / "fusion_config.json", "w", encoding="utf-8") as f:
        json.dump(extraction_config, f, indent=2)

    return extraction_config


def main():
    parser = argparse.ArgumentParser(description="Extract multimodal embeddings and probabilities")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    args = parser.parse_args()

    res = extract_multimodal_features(
        project_root=PROJECT_ROOT,
        batch_size=args.batch_size,
    )

    print("\n" + "=" * 60)
    print("MULTIMODAL FEATURE EXTRACTION COMPLETE")
    print("=" * 60)
    for sp, s in res["split_summaries"].items():
        print(f"Split {sp:12s}: {s['recordings']} samples | Joint Shape: {s['joint_shape']} | Late Feats: {s['late_features_shape']}")
    print(f"Total Time: {res['total_extraction_time_seconds']}s")
    print("=" * 60)


if __name__ == "__main__":
    main()

