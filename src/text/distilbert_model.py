"""
DistilBERT Sequence Classification Model for Text Scam Detection.

Wraps HuggingFace's distilbert-base-uncased for binary scam/legitimate classification.
Includes extraction of 768-dimensional contextual text embeddings for downstream
multimodal fusion.

Binary classes:
  - 0: Legitimate
  - 1: Scam
"""

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoConfig


class DistilBertScamClassifier(nn.Module):
    """
    DistilBERT-based binary sequence classification model for scam call transcripts.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_classes: int = 2,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_classes,
            seq_classif_dropout=dropout_rate,
        )
        self.distilbert_model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
        )

    def extract_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract the 768-dimensional pooled contextual embedding (pre-classifier)
        from the DistilBERT backbone. Essential for multimodal fusion.
        """
        distilbert_output = self.distilbert_model.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Extract the representation of the [CLS] token (index 0)
        cls_hidden_state = distilbert_output[0][:, 0]  # [batch_size, 768]
        # Pass through the pre-classifier projection and activation
        pooled_embedding = self.distilbert_model.pre_classifier(cls_hidden_state)
        return pooled_embedding

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning dictionary containing 'logits' and optionally 'loss'.
        """
        outputs = self.distilbert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return {
            "loss": outputs.loss if labels is not None else None,
            "logits": outputs.logits,
        }

    def get_num_parameters(self) -> Tuple[int, int]:
        """Return (total_parameters, trainable_parameters)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


if __name__ == "__main__":
    # Model sanity check
    model = DistilBertScamClassifier()
    total_p, train_p = model.get_num_parameters()
    dummy_input_ids = torch.randint(0, 1000, (2, 128))
    dummy_attention_mask = torch.ones(2, 128)
    dummy_labels = torch.tensor([0, 1])

    out = model(dummy_input_ids, dummy_attention_mask, dummy_labels)
    emb = model.extract_features(dummy_input_ids, dummy_attention_mask)

    print("DistilBERT Sanity Check Passed:")
    print(f"  Logits Shape:    {list(out['logits'].shape)}")
    print(f"  Loss:            {out['loss'].item():.4f}")
    print(f"  Embedding Shape: {list(emb.shape)}")
    print(f"  Total Params:    {total_p:,} (Trainable: {train_p:,})")

