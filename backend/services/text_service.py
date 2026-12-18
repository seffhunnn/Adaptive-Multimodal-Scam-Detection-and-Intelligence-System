"""
Transcript Preprocessing and Tokenization Service.

Applies the verified tokenization pipeline using the saved DistilBERT tokenizer:
  - Standardizes text inputs
  - Applies max_length=128, padding='max_length', truncation=True
  - Generates input_ids and attention_mask tensors for DistilBERT
"""

from __future__ import annotations

from typing import Dict, Any, Optional
from backend.config import MAX_TEXT_LENGTH
from backend.services.model_loader import get_model_container


class TextService:
    """Prepares transcripts for inference with DistilBERT."""

    def tokenize_transcript(
        self,
        text: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """
        Tokenize raw transcript text.
        Returns dict with input_ids, attention_mask, word_count, char_count, or None if empty.
        """
        if text is None:
            return None

        cleaned_text = text.strip()
        if not cleaned_text:
            return None

        container = get_model_container()
        if container.tokenizer is None:
            raise RuntimeError("DistilBERT tokenizer is not initialized.")

        encoding = container.tokenizer(
            cleaned_text,
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LENGTH,
            return_tensors="pt",
        )

        word_count = len(cleaned_text.split())
        char_count = len(cleaned_text)

        return {
            "input_ids": encoding["input_ids"],  # [1, 128]
            "attention_mask": encoding["attention_mask"],  # [1, 128]
            "raw_text": cleaned_text,
            "word_count": word_count,
            "char_count": char_count,
        }


_text_service = TextService()


def get_text_service() -> TextService:
    return _text_service

