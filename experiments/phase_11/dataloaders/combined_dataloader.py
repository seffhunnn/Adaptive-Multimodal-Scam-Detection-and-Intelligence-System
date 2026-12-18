"""
Combined Multimodal DataLoader and Controlled Dataset Sampling for Phase 11.
Implements Strategy C training batch generation, WeightedRandomSampler,
batch collation, and empirical sampling contribution tracking.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from experiments.phase_11.configs.pipeline_config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CYBERSORCERESS_SAMPLING_WEIGHT,
    EVAL_BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    RANDOM_SEED,
    VISHGUARD_SAMPLING_WEIGHT,
)
from experiments.phase_11.dataloaders.cybersorceress_dataset import CyberSorceressFoldDataset
from experiments.phase_11.dataloaders.vishguard_dataset import VishguardMultimodalDataset

logger = logging.getLogger("phase11_combined_dataloader")


def set_deterministic_seed(seed: int = RANDOM_SEED) -> None:
    """Ensure strict determinism across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class CombinedMultimodalDataset(Dataset):
    """
    Concatenates VISHGUARD and CyberSorceress datasets while tracking sample origin.
    Provides sample weights for controlled dataset sampling.
    """

    def __init__(
        self,
        vishguard_dataset: VishguardMultimodalDataset,
        cybersorceress_dataset: CyberSorceressFoldDataset,
        cs_sampling_weight: float = DEFAULT_CYBERSORCERESS_SAMPLING_WEIGHT,
        vish_sampling_weight: float = VISHGUARD_SAMPLING_WEIGHT,
    ) -> None:
        self.vishguard_dataset = vishguard_dataset
        self.cybersorceress_dataset = cybersorceress_dataset
        self.n_vish = len(vishguard_dataset)
        self.n_cs = len(cybersorceress_dataset)
        self.total_length = self.n_vish + self.n_cs
        self.cs_sampling_weight = float(cs_sampling_weight)
        self.vish_sampling_weight = float(vish_sampling_weight)

        # Precompute per-sample weights for WeightedRandomSampler
        weights = [self.vish_sampling_weight] * self.n_vish + [self.cs_sampling_weight] * self.n_cs
        self.sample_weights = torch.tensor(weights, dtype=torch.double)

        logger.info(
            "Initialized Combined Dataset: %d VISHGUARD (weight=%.1f) + %d CyberSorceress (weight=%.1f) = %d total",
            self.n_vish,
            self.vish_sampling_weight,
            self.n_cs,
            self.cs_sampling_weight,
            self.total_length,
        )

    def __len__(self) -> int:
        return self.total_length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < self.n_vish:
            item = self.vishguard_dataset[idx]
        else:
            item = self.cybersorceress_dataset[idx - self.n_vish]
        return item

    def get_sampling_weights(self) -> torch.Tensor:
        """Return double tensor of sampling weights for WeightedRandomSampler."""
        return self.sample_weights


def multimodal_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate individual sample dictionaries into batched PyTorch tensors.
    """
    mel_list = [item["mel_spectrogram"] for item in batch]
    unpadded_frames = [item["unpadded_frames"] for item in batch]
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]
    labels = [item["label"] for item in batch]
    recording_ids = [item["recording_id"] for item in batch]
    dataset_sources = [item["dataset_source"] for item in batch]
    durations = [item["duration_seconds"] for item in batch]
    word_counts = [item["word_count"] for item in batch]

    # Stack tensors
    batched_mel = torch.stack(mel_list, dim=0)                    # [B, 1, 128, 2320]
    batched_frames = torch.tensor(unpadded_frames, dtype=torch.long) # [B]
    batched_ids = torch.stack(input_ids, dim=0)                    # [B, 128]
    batched_mask = torch.stack(attention_mask, dim=0)              # [B, 128]
    batched_labels = torch.tensor(labels, dtype=torch.long)        # [B]
    batched_durations = torch.tensor(durations, dtype=torch.float32) # [B]
    batched_words = torch.tensor(word_counts, dtype=torch.long)    # [B]

    return {
        "mel_spectrogram": batched_mel,
        "unpadded_frames": batched_frames,
        "input_ids": batched_ids,
        "attention_mask": batched_mask,
        "labels": batched_labels,
        "recording_ids": recording_ids,
        "dataset_sources": dataset_sources,
        "duration_seconds": batched_durations,
        "word_counts": batched_words,
        "batch_size": len(batch),
    }


class BatchContributionTracker:
    """
    Tracks and audits actual sampled batch contributions per epoch.
    Prevents unsubstantiated sampling claims by measuring real batch draws.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_samples: int = 0
        self.vishguard_samples: int = 0
        self.cybersorceress_samples: int = 0
        self.legitimate_samples: int = 0
        self.scam_samples: int = 0
        self.sampled_recording_ids: List[str] = []

    def update(self, batch: Dict[str, Any]) -> None:
        sources = batch["dataset_sources"]
        labels = batch["labels"].tolist()
        rec_ids = batch["recording_ids"]

        b_size = len(sources)
        self.total_samples += b_size
        self.vishguard_samples += sum(1 for s in sources if s == "VISHGUARD")
        self.cybersorceress_samples += sum(1 for s in sources if s == "CyberSorceress")
        self.legitimate_samples += sum(1 for l in labels if l == 0)
        self.scam_samples += sum(1 for l in labels if l == 1)
        self.sampled_recording_ids.extend(rec_ids)

    def compute_summary(self) -> Dict[str, Any]:
        """Compute summary statistics for the tracked epoch."""
        if self.total_samples == 0:
            return {"total_samples": 0}

        cs_ratio = self.cybersorceress_samples / self.total_samples
        vish_ratio = self.vishguard_samples / self.total_samples
        legit_ratio = self.legitimate_samples / self.total_samples
        scam_ratio = self.scam_samples / self.total_samples

        return {
            "total_samples": self.total_samples,
            "vishguard_samples": self.vishguard_samples,
            "cybersorceress_samples": self.cybersorceress_samples,
            "empirical_cybersorceress_ratio": round(cs_ratio, 4),
            "empirical_vishguard_ratio": round(vish_ratio, 4),
            "legitimate_samples": self.legitimate_samples,
            "scam_samples": self.scam_samples,
            "empirical_legit_ratio": round(legit_ratio, 4),
            "empirical_scam_ratio": round(scam_ratio, 4),
            "unique_recordings_drawn": len(set(self.sampled_recording_ids)),
        }


def build_strategy_c_dataloaders(
    fold_idx: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    cs_sampling_weight: float = DEFAULT_CYBERSORCERESS_SAMPLING_WEIGHT,
    seed: int = RANDOM_SEED,
    cache_features: bool = False,
) -> Dict[str, Any]:
    """
    Construct complete DataLoader suite for a Strategy C cross-validation fold.
    
    Returns:
      - 'train_loader': DataLoader with WeightedRandomSampler (VISHGUARD Train + CS in-fold)
      - 'val_loader': DataLoader (VISHGUARD Validation, N=161)
      - 'held_out_cs_loader': DataLoader (CyberSorceress Fold held-out test partition)
      - 'vishguard_test_loader': DataLoader (VISHGUARD Test, N=161, for 4-fold ensemble evaluation)
      - 'tracker': BatchContributionTracker instance
      - 'dataset_combined': CombinedMultimodalDataset instance
    """
    set_deterministic_seed(seed)

    # 1. Training sets
    vish_train = VishguardMultimodalDataset(split="train", cache_features=cache_features)
    cs_train = CyberSorceressFoldDataset(fold_idx=fold_idx, split="in_fold_train", cache_features=cache_features)
    combined_train = CombinedMultimodalDataset(
        vishguard_dataset=vish_train,
        cybersorceress_dataset=cs_train,
        cs_sampling_weight=cs_sampling_weight,
    )

    # Seeded generator for PyTorch sampler determinism
    generator = torch.Generator()
    generator.manual_seed(seed)

    sampler = WeightedRandomSampler(
        weights=combined_train.get_sampling_weights(),
        num_samples=len(combined_train),
        replacement=True,
        generator=generator,
    )

    train_loader = DataLoader(
        combined_train,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )

    # 2. Validation set (VISHGUARD Validation, N=161)
    vish_val = VishguardMultimodalDataset(split="validation", cache_features=cache_features)
    val_loader = DataLoader(
        vish_val,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
    )

    # 3. Held-out test set for this CyberSorceress fold
    cs_test = CyberSorceressFoldDataset(fold_idx=fold_idx, split="held_out_test", cache_features=cache_features)
    held_out_cs_loader = DataLoader(
        cs_test,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
    )

    # 4. Untouched VISHGUARD Test set (N=161)
    vish_test = VishguardMultimodalDataset(split="test", cache_features=cache_features)
    vishguard_test_loader = DataLoader(
        vish_test,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "held_out_cs_loader": held_out_cs_loader,
        "vishguard_test_loader": vishguard_test_loader,
        "tracker": BatchContributionTracker(),
        "dataset_combined": combined_train,
        "fold_idx": fold_idx,
    }


def build_control_dataloaders(
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = RANDOM_SEED,
    cache_features: bool = False,
) -> Dict[str, Any]:
    """
    Construct DataLoader suite for the Condition B Experimental Control (VISHGUARD only).
    """
    set_deterministic_seed(seed)

    vish_train = VishguardMultimodalDataset(split="train", cache_features=cache_features)
    vish_val = VishguardMultimodalDataset(split="validation", cache_features=cache_features)
    vish_test = VishguardMultimodalDataset(split="test", cache_features=cache_features)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        vish_train,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )

    val_loader = DataLoader(
        vish_val,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
    )

    test_loader = DataLoader(
        vish_test,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=multimodal_collate_fn,
        pin_memory=PIN_MEMORY,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "tracker": BatchContributionTracker(),
    }

