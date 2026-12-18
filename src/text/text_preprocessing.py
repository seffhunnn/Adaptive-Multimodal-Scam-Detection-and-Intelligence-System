"""
Transcript Preprocessing and Manifest Generation for DistilBERT Scam Classification.

Matches raw transcripts with existing Phase 3 group-stratified splits (train, validation, test),
extracts text length statistics, validates transcript content, and generates
clean text manifests for model training.

Preserves exact split assignments and script_group_id mappings from Phase 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("text_preprocessing")


def load_canonical_transcripts(project_root: Path) -> Dict[str, str]:
    """
    Load verbatim transcripts for all recordings from annotations JSON or disk.
    """
    ann_candidates = [
        project_root / "datasets" / "raw" / "VISHGUARD" / "metadata" / "vishguard_english_annotations.json",
        project_root / "datasets" / "raw" / "VISHGAURD" / "metadata" / "vishguard_english_annotations.json",
    ]
    ann_path = next((p for p in ann_candidates if p.exists()), None)
    transcript_lookup: Dict[str, str] = {}

    if ann_path:
        with open(ann_path, "r", encoding="utf-8") as f:
            ann_data = json.load(f)
        for item in ann_data:
            rec_id = item["id"]
            script = item.get("script", "").strip()
            transcript_lookup[rec_id] = script
        logger.info("Loaded %d canonical transcripts from %s", len(transcript_lookup), ann_path.name)
    else:
        logger.warning("Annotations JSON not found, scanning transcripts from raw audio directory.")
        raw_trans_candidates = [
            project_root / "datasets" / "raw" / "VISHGUARD" / "transcripts",
            project_root / "datasets" / "raw" / "VISHGAURD" / "transcripts",
        ]
        trans_dir = next((p for p in raw_trans_candidates if p.exists()), None)
        if not trans_dir:
            raise FileNotFoundError("Could not find raw transcripts directory.")
        for p in trans_dir.glob("*.txt"):
            transcript_lookup[p.stem] = p.read_text(encoding="utf-8").strip()
        logger.info("Loaded %d transcripts from disk.", len(transcript_lookup))

    return transcript_lookup


def build_transcript_manifests(
    project_root: Path,
    splits_dir: Path,
    tokenizer_name: str = "distilbert-base-uncased",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Create aligned transcript manifests for train, validation, and test splits.
    """
    transcript_lookup = load_canonical_transcripts(project_root)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    all_records = []
    stats = {
        "total_transcripts": len(transcript_lookup),
        "empty_transcripts": 0,
        "token_lengths": [],
        "word_lengths": [],
        "char_lengths": [],
        "split_counts": {},
    }

    for split_name in ["train", "validation", "test"]:
        split_csv = splits_dir / f"{split_name}.csv"
        if not split_csv.exists():
            raise FileNotFoundError(f"Split CSV not found at {split_csv}")

        split_df = pd.read_csv(split_csv)
        split_records = []

        for _, row in split_df.iterrows():
            rec_id = row["recording_id"]
            label = row["original_label"]
            label_idx = int(row["label_idx"])
            script_gid = row["script_group_id"]
            trans_ref = row.get("transcript_reference", f"transcripts/{rec_id}.txt")

            text = transcript_lookup.get(rec_id, "")
            if not text:
                stats["empty_transcripts"] += 1
                logger.warning("Empty or missing transcript for %s", rec_id)

            char_count = len(text)
            word_count = len(text.split())
            tokens = tokenizer.encode(text, add_special_tokens=True)
            token_count = len(tokens)

            stats["char_lengths"].append(char_count)
            stats["word_lengths"].append(word_count)
            stats["token_lengths"].append(token_count)

            record = {
                "recording_id": rec_id,
                "script_group_id": script_gid,
                "split": split_name,
                "label": label,
                "label_idx": label_idx,
                "transcript_reference": trans_ref,
                "text": text,
                "char_count": char_count,
                "word_count": word_count,
                "token_count": token_count,
            }
            split_records.append(record)
            all_records.append(record)

        # Save per-split manifest
        split_out_csv = splits_dir / f"transcripts_{split_name}.csv"
        pd.DataFrame(split_records).to_csv(split_out_csv, index=False)
        stats["split_counts"][split_name] = len(split_records)
        logger.info("Saved %s transcript manifest with %d rows to %s", split_name, len(split_records), split_out_csv)

    all_manifest_df = pd.DataFrame(all_records)
    combined_out_csv = splits_dir / "transcripts_manifest.csv"
    all_manifest_df.to_csv(combined_out_csv, index=False)
    logger.info("Saved combined transcript manifest to %s", combined_out_csv)

    # Compute length summary statistics
    token_arr = stats["token_lengths"]
    word_arr = stats["word_lengths"]
    char_arr = stats["char_lengths"]

    stats["token_stats"] = {
        "min": int(min(token_arr)),
        "max": int(max(token_arr)),
        "mean": round(float(sum(token_arr) / len(token_arr)), 2),
        "pct_le_128": round(sum(1 for t in token_arr if t <= 128) / len(token_arr) * 100, 2),
        "pct_le_256": round(sum(1 for t in token_arr if t <= 256) / len(token_arr) * 100, 2),
    }
    stats["word_stats"] = {
        "min": int(min(word_arr)),
        "max": int(max(word_arr)),
        "mean": round(float(sum(word_arr) / len(word_arr)), 2),
    }
    stats["char_stats"] = {
        "min": int(min(char_arr)),
        "max": int(max(char_arr)),
        "mean": round(float(sum(char_arr) / len(char_arr)), 2),
    }

    return all_manifest_df, stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess VISHGUARD transcripts for DistilBERT")
    parser.add_argument("--splits-dir", type=str, default=None, help="Splits directory")
    args = parser.parse_args()

    splits_d = Path(args.splits_dir) if args.splits_dir else PROJECT_ROOT / "datasets" / "processed" / "VISHGUARD" / "splits"

    df, stats = build_transcript_manifests(
        project_root=PROJECT_ROOT,
        splits_dir=splits_d,
    )

    print("\n" + "=" * 60)
    print("TRANSCRIPT PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total transcripts:       {len(df)}")
    print(f"Empty transcripts:       {stats['empty_transcripts']}")
    print(f"Split breakdown:         {stats['split_counts']}")
    print(f"Word length range:       {stats['word_stats']['min']} - {stats['word_stats']['max']} words (mean: {stats['word_stats']['mean']})")
    print(f"Token length range:      {stats['token_stats']['min']} - {stats['token_stats']['max']} tokens (mean: {stats['token_stats']['mean']})")
    print(f"Fit within 128 tokens:   {stats['token_stats']['pct_le_128']}%")
    print("=" * 60)


if __name__ == "__main__":
    main()

