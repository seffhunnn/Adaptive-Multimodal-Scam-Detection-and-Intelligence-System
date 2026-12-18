"""
VISHGUARD Dataset Loader for Phase 11.
Loads official frozen splits (Train=743, Validation=161, Test=161)
with Condition B audio preprocessing and DistilBERT text tokenization.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import Dataset

from experiments.phase_11.configs.pipeline_config import (
    PROJECT_ROOT,
    VISHGUARD_SPLITS_DIR,
    VISHGUARD_TEST_AUDIO_CSV,
    VISHGUARD_TEST_TEXT_CSV,
    VISHGUARD_TRAIN_AUDIO_CSV,
    VISHGUARD_TRAIN_TEXT_CSV,
    VISHGUARD_VAL_AUDIO_CSV,
    VISHGUARD_VAL_TEXT_CSV,
)
from experiments.phase_11.preprocessing.condition_b_audio import ConditionBAudioPreprocessor
from experiments.phase_11.preprocessing.text_pipeline import TextPreprocessor

logger = logging.getLogger("phase11_vishguard_dataset")


class VishguardMultimodalDataset(Dataset):
    """
    Multimodal Dataset for VISHGUARD English official frozen splits.
    Yields aligned Condition B Log-Mel spectrograms and DistilBERT tokens.
    """

    EXPECTED_COUNTS = {
        "train": 743,
        "validation": 161,
        "test": 161,
    }

    def __init__(
        self,
        split: str = "train",
        project_root: Optional[Path] = None,
        audio_preprocessor: Optional[ConditionBAudioPreprocessor] = None,
        text_preprocessor: Optional[TextPreprocessor] = None,
        cache_features: bool = False,
    ) -> None:
        if split not in self.EXPECTED_COUNTS:
            raise ValueError(f"Invalid split '{split}'. Expected one of {list(self.EXPECTED_COUNTS.keys())}")

        self.split = split
        self.root = Path(project_root) if project_root else PROJECT_ROOT
        self.audio_preprocessor = audio_preprocessor or ConditionBAudioPreprocessor()
        self.text_preprocessor = text_preprocessor or TextPreprocessor()
        self.cache_features = cache_features
        self._cache: Dict[int, Dict[str, Any]] = {}

        # Select split CSVs
        if split == "train":
            audio_csv = VISHGUARD_TRAIN_AUDIO_CSV
            text_csv = VISHGUARD_TRAIN_TEXT_CSV
        elif split == "validation":
            audio_csv = VISHGUARD_VAL_AUDIO_CSV
            text_csv = VISHGUARD_VAL_TEXT_CSV
        else:
            audio_csv = VISHGUARD_TEST_AUDIO_CSV
            text_csv = VISHGUARD_TEST_TEXT_CSV

        if not audio_csv.exists():
            raise FileNotFoundError(f"Audio split CSV not found: {audio_csv}")
        if not text_csv.exists():
            raise FileNotFoundError(f"Text split CSV not found: {text_csv}")

        df_audio = pd.read_csv(audio_csv)
        df_text = pd.read_csv(text_csv)

        # Merge on recording_id to align audio paths with transcripts
        self.df = pd.merge(
            df_audio,
            df_text[["recording_id", "text", "word_count"]],
            on="recording_id",
            how="inner",
        )

        expected_count = self.EXPECTED_COUNTS[split]
        if len(self.df) != expected_count:
            raise ValueError(
                f"Split '{split}' count mismatch: expected {expected_count}, got {len(self.df)}"
            )

        # Validate class balance
        class_counts = self.df["label_idx"].value_counts().to_dict()
        logger.info(
            "Loaded VISHGUARD %s split: %d samples (class dist: %s)",
            split,
            len(self.df),
            class_counts,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.cache_features and idx in self._cache:
            return self._cache[idx]

        row = self.df.iloc[idx]
        rec_id = str(row["recording_id"])
        lbl = int(row["label_idx"])
        script_group = str(row["script_group_id"])

        # Resolve audio path
        proc_path = self.root / str(row["processed_file_path"])
        if not proc_path.exists():
            orig_path = self.root / str(row["original_file_path"])
            audio_target = orig_path if orig_path.exists() else proc_path
        else:
            audio_target = proc_path

        # Audio Condition B preprocessing
        audio_out = self.audio_preprocessor.process(audio_target)

        # Text preprocessing
        text = str(row["text"]) if pd.notna(row["text"]) else ""
        text_out = self.text_preprocessor.tokenize(text)

        item = {
            "mel_spectrogram": audio_out["mel_spectrogram"],        # [1, 128, 2320]
            "unpadded_frames": int(audio_out["unpadded_frames"]),
            "is_padded": bool(audio_out["is_padded"]),
            "duration_seconds": float(audio_out["duration_sec"]),
            "input_ids": text_out["input_ids"],                    # [128]
            "attention_mask": text_out["attention_mask"],          # [128]
            "word_count": int(text_out["word_count"]),
            "label": lbl,
            "recording_id": rec_id,
            "script_group_id": script_group,
            "dataset_source": "VISHGUARD",
        }

        if self.cache_features:
            self._cache[idx] = item

        return item

