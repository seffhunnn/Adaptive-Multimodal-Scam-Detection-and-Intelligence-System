"""
Text Preprocessing Pipeline for Phase 11.
Provides deterministic DistilBERT tokenization, missing transcript handling,
and transcript loading for VISHGUARD and CyberSorceress.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from transformers import AutoTokenizer

from experiments.phase_11.configs.pipeline_config import (
    MAX_TEXT_LENGTH,
    TOKENIZER_NAME,
)

logger = logging.getLogger("phase11_text_pipeline")


class TextPreprocessor:
    """
    Standardized Text Preprocessing and Tokenization for DistilBERT.
    Generates [128] input_ids and [128] attention_mask tensors with robust handling
    for empty, missing, or malformed transcripts.
    """

    def __init__(
        self,
        tokenizer_name: str = TOKENIZER_NAME,
        max_length: int = MAX_TEXT_LENGTH,
    ) -> None:
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def tokenize(self, text: Optional[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize text into PyTorch tensors.
        
        Returns:
            Dict containing:
              - 'input_ids': torch.Tensor of shape [max_length] (dtype=torch.long)
              - 'attention_mask': torch.Tensor of shape [max_length] (dtype=torch.long)
              - 'word_count': int
              - 'char_count': int
              - 'is_empty': bool
        """
        # Handle None, NaN, non-string, or empty whitespace
        if text is None or not isinstance(text, str) or len(text.strip()) == 0:
            clean_text = ""
            is_empty = True
            word_count = 0
            char_count = 0
        else:
            clean_text = text.strip()
            is_empty = False
            word_count = len(clean_text.split())
            char_count = len(clean_text)

        encoding = self.tokenizer(
            clean_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),        # [128]
            "attention_mask": encoding["attention_mask"].squeeze(0),# [128]
            "word_count": word_count,
            "char_count": char_count,
            "is_empty": is_empty,
        }

    def load_and_tokenize_file(self, transcript_path: Union[str, Path]) -> Dict[str, torch.Tensor]:
        """
        Load transcript from a text file on disk and tokenize.
        """
        path = Path(transcript_path)
        if not path.exists():
            logger.warning("Transcript file not found at %s. Returning empty transcript encoding.", path)
            return self.tokenize("")

        try:
            content = path.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning("Failed to read transcript at %s: %s. Returning empty encoding.", path, e)
            content = ""

        return self.tokenize(content)

