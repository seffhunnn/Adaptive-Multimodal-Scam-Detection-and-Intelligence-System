"""
CyberSorceress Group-Aware Four-Fold Dataset Loader for Phase 11.
Enforces atomic group preservation across 4 cross-validation folds.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import Dataset

from experiments.phase_11.configs.pipeline_config import (
    CYBERSORCERESS_CV_MANIFEST,
    CYBERSORCERESS_PROCESSED_MANIFEST,
    PROJECT_ROOT,
)
from experiments.phase_11.preprocessing.condition_b_audio import ConditionBAudioPreprocessor
from experiments.phase_11.preprocessing.text_pipeline import TextPreprocessor

logger = logging.getLogger("phase11_cybersorceress_dataset")


class CyberSorceressFoldDataset(Dataset):
    """
    Group-Aware Four-Fold Dataset for CyberSorceress (N=48).
    
    Supports:
      - split="in_fold_train": all samples not in fold_idx (36, 33, 38, or 37 samples).
      - split="held_out_test": all samples in fold_idx (12, 15, 10, or 11 samples).
      - split="all": all 48 recordings.
    """

    EXPECTED_PARTITIONS = {
        1: {"in_fold": 36, "held_out": 12},
        2: {"in_fold": 33, "held_out": 15},
        3: {"in_fold": 38, "held_out": 10},
        4: {"in_fold": 37, "held_out": 11},
    }

    LABEL_MAP = {
        "legitimate": 0,
        "scam": 1,
    }

    def __init__(
        self,
        fold_idx: int = 1,
        split: str = "in_fold_train",
        project_root: Optional[Path] = None,
        audio_preprocessor: Optional[ConditionBAudioPreprocessor] = None,
        text_preprocessor: Optional[TextPreprocessor] = None,
        cache_features: bool = False,
    ) -> None:
        if fold_idx not in (1, 2, 3, 4):
            raise ValueError(f"Invalid fold_idx {fold_idx}. Must be 1, 2, 3, or 4.")
        if split not in ("in_fold_train", "held_out_test", "all"):
            raise ValueError(f"Invalid split '{split}'. Must be 'in_fold_train', 'held_out_test', or 'all'.")

        self.fold_idx = fold_idx
        self.split = split
        self.root = Path(project_root) if project_root else PROJECT_ROOT
        self.audio_preprocessor = audio_preprocessor or ConditionBAudioPreprocessor()
        self.text_preprocessor = text_preprocessor or TextPreprocessor()
        self.cache_features = cache_features
        self._cache: Dict[int, Dict[str, Any]] = {}

        if not CYBERSORCERESS_CV_MANIFEST.exists():
            raise FileNotFoundError(f"CV manifest not found: {CYBERSORCERESS_CV_MANIFEST}")
        if not CYBERSORCERESS_PROCESSED_MANIFEST.exists():
            raise FileNotFoundError(f"Processed manifest not found: {CYBERSORCERESS_PROCESSED_MANIFEST}")

        df_cv = pd.read_csv(CYBERSORCERESS_CV_MANIFEST)
        df_proc = pd.read_csv(CYBERSORCERESS_PROCESSED_MANIFEST)

        # Merge fold assignments with file paths
        merged = pd.merge(
            df_cv,
            df_proc[["recording_id", "original_audio_path", "processed_audio_path", "transcript_path"]],
            left_on="sample_id",
            right_on="recording_id",
            how="inner",
        )

        if len(merged) != 48:
            raise ValueError(f"Expected 48 CyberSorceress recordings in merged manifest, got {len(merged)}")

        # Partition by fold role
        if split == "in_fold_train":
            self.df = merged[merged["cv_fold"] != fold_idx].copy().reset_index(drop=True)
            expected_n = self.EXPECTED_PARTITIONS[fold_idx]["in_fold"]
        elif split == "held_out_test":
            self.df = merged[merged["cv_fold"] == fold_idx].copy().reset_index(drop=True)
            expected_n = self.EXPECTED_PARTITIONS[fold_idx]["held_out"]
        else:
            self.df = merged.copy().reset_index(drop=True)
            expected_n = 48

        if len(self.df) != expected_n:
            raise ValueError(
                f"Fold {fold_idx} split '{split}' count mismatch: expected {expected_n}, got {len(self.df)}"
            )

        logger.info(
            "CyberSorceress Fold %d (%s): %d samples across %d atomic groups",
            fold_idx,
            split,
            len(self.df),
            self.df["group_id"].nunique(),
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.cache_features and idx in self._cache:
            return self._cache[idx]

        row = self.df.iloc[idx]
        sample_id = str(row["sample_id"])
        raw_label = str(row["label"]).lower()
        lbl_idx = self.LABEL_MAP.get(raw_label, 1 if "scam" in raw_label else 0)
        group_id = str(row["group_id"])
        group_name = str(row["group_name"])

        # Resolve audio file (processed WAV or raw)
        audio_candidate = self.root / str(row["processed_audio_path"])
        if not audio_candidate.exists():
            raw_candidate = self.root / "datasets" / "raw" / "CyberSorceress" / str(row["original_audio_path"])
            audio_target = raw_candidate if raw_candidate.exists() else audio_candidate
        else:
            audio_target = audio_candidate

        # Audio Condition B preprocessing
        audio_out = self.audio_preprocessor.process(audio_target)

        # Resolve transcript file
        trans_candidate = self.root / str(row["transcript_path"])
        text_out = self.text_preprocessor.load_and_tokenize_file(trans_candidate)

        item = {
            "mel_spectrogram": audio_out["mel_spectrogram"],        # [1, 128, 2320]
            "unpadded_frames": int(audio_out["unpadded_frames"]),
            "is_padded": bool(audio_out["is_padded"]),
            "duration_seconds": float(audio_out["duration_sec"]),
            "input_ids": text_out["input_ids"],                    # [128]
            "attention_mask": text_out["attention_mask"],          # [128]
            "word_count": int(text_out["word_count"]),
            "label": lbl_idx,
            "recording_id": sample_id,
            "script_group_id": group_id,
            "dataset_source": "CyberSorceress",
            "atomic_group_id": group_id,
            "group_name": group_name,
            "cv_fold": int(row["cv_fold"]),
        }

        if self.cache_features:
            self._cache[idx] = item

        return item

