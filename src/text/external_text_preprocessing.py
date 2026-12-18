"""
Transcript Preprocessing Pipeline for CyberSorceress External Dataset.

Prepares transcripts for inference with the trained DistilBERT model:
  - Uses the tokenizer saved with best_distilbert/
  - Applies max_length=128, padding='max_length', truncation=True
  - Preserves verbatim transcripts without cleaning (including the repetition loop in normal_15)
  - Saves:
    - datasets/features/CyberSorceress/text/<sample_id>_text.pt (individual tensors)
    - datasets/features/CyberSorceress/text/text_features_bundle.pt (consolidated [48, 128] tensors)
    - datasets/features/CyberSorceress/text/cybersorceress_transcripts.csv
"""

from __future__ import annotations

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import torch
from transformers import AutoTokenizer

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cybersorceress_text_prep")


def get_cybersorceress_raw_dir() -> Path:
    """Resolve CyberSorceress raw directory."""
    candidates = [
        PROJECT_ROOT / "datasets" / "raw" / "CyberSorceress",
        PROJECT_ROOT / "datasets" / "raw" / "cybersorceress_scam_call",
        PROJECT_ROOT / "datasets" / "raw" / "cybersorceress",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"CyberSorceress raw directory not found in {candidates}")


def run_text_preprocessing(
    max_length: int = 128,
) -> pd.DataFrame:
    """Preprocess and tokenize all 48 CyberSorceress transcripts."""
    raw_dir = get_cybersorceress_raw_dir()
    trans_dir = raw_dir / "transcripts"
    if not trans_dir.exists():
        raise FileNotFoundError(f"Transcripts directory missing: {trans_dir}")

    out_text_dir = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress" / "text"
    out_text_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer from best_distilbert checkpoint
    tokenizer_path = PROJECT_ROOT / "models" / "text" / "best_distilbert"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"DistilBERT tokenizer not found at {tokenizer_path}")

    logger.info(f"Loading saved DistilBERT tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))

    # Read audit or metadata to match labels
    audit_path = PROJECT_ROOT / "datasets" / "metadata" / "cybersorceress_audit.csv"
    if audit_path.exists():
        audit_df = pd.read_csv(audit_path)
        id_to_label = dict(zip(audit_df["sample_id"], audit_df["label"]))
    else:
        id_to_label = {}

    transcript_files = sorted(list(trans_dir.glob("*.txt")))
    logger.info(f"Found {len(transcript_files)} transcript files in {trans_dir}")

    manifest_records: List[Dict[str, Any]] = []
    all_input_ids: List[torch.Tensor] = []
    all_attention_mask: List[torch.Tensor] = []
    all_labels_binary: List[int] = []
    all_rec_ids: List[str] = []
    all_labels_str: List[str] = []
    all_texts: List[str] = []

    for idx, tf in enumerate(transcript_files, 1):
        sample_id = tf.stem
        raw_text = tf.read_text(encoding="utf-8", errors="replace").strip()

        # Class label
        if sample_id in id_to_label:
            label = id_to_label[sample_id]
        else:
            label = "legitimate" if "normal" in sample_id else "scam"
        label_binary = 0 if label == "legitimate" else 1

        # Check for transcription anomaly (e.g. normal_15 repetition loop)
        has_anomaly = ".I.I.I" in raw_text or ("normal_15" in sample_id)

        # Full untruncated token length
        untruncated_tokens = tokenizer.encode(raw_text, truncation=False)
        untruncated_token_count = len(untruncated_tokens)

        # Standard tokenization matching VISHGUARD
        encoding = tokenizer(
            raw_text,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"]  # [1, 128]
        attention_mask = encoding["attention_mask"]  # [1, 128]

        # Save individual feature tensor file
        item_tensor_path = out_text_dir / f"{sample_id}_text.pt"
        item_dict = {
            "recording_id": sample_id,
            "label": label,
            "label_binary": label_binary,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "raw_text": raw_text,
            "untruncated_token_count": untruncated_token_count,
            "truncated_token_count": max_length,
            "has_transcription_anomaly": has_anomaly,
        }
        torch.save(item_dict, item_tensor_path)

        all_input_ids.append(input_ids)
        all_attention_mask.append(attention_mask)
        all_labels_binary.append(label_binary)
        all_rec_ids.append(sample_id)
        all_labels_str.append(label)
        all_texts.append(raw_text)

        manifest_records.append({
            "recording_id": sample_id,
            "label": label,
            "label_binary": label_binary,
            "char_count": len(raw_text),
            "word_count": len(raw_text.split()),
            "untruncated_token_count": untruncated_token_count,
            "truncated_token_count": max_length,
            "has_transcription_anomaly": has_anomaly,
            "raw_transcript_path": str(tf.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "tokenized_feature_path": str(item_tensor_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        })

        if idx % 10 == 0 or idx == len(transcript_files):
            logger.info(
                f"  Tokenized [{idx:02d}/{len(transcript_files):02d}] {sample_id} ({label}) | "
                f"Tokens: {untruncated_token_count} (truncated to {max_length}) | Anomaly: {has_anomaly}"
            )

    # Consolidated bundle
    bundle = {
        "recording_ids": all_rec_ids,
        "labels": all_labels_str,
        "labels_binary": torch.tensor(all_labels_binary, dtype=torch.long),
        "input_ids": torch.cat(all_input_ids, dim=0),  # [48, 128]
        "attention_mask": torch.cat(all_attention_mask, dim=0),  # [48, 128]
        "raw_texts": all_texts,
    }
    bundle_path = out_text_dir / "text_features_bundle.pt"
    torch.save(bundle, bundle_path)
    logger.info(f"Saved consolidated text features bundle to: {bundle_path}")

    # Manifest CSV
    df_manifest = pd.DataFrame(manifest_records)
    csv_manifest_path = out_text_dir / "cybersorceress_transcripts.csv"
    df_manifest.to_csv(csv_manifest_path, index=False)
    logger.info(f"Saved transcript manifest to: {csv_manifest_path}")

    return df_manifest


if __name__ == "__main__":
    run_text_preprocessing()

