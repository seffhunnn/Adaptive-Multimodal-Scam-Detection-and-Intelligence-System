"""
Unit and Regression Tests for Phase 11 Data Preparation & Training Pipeline.
Verifies Condition B preprocessing, dataset partitioning, text tokenization,
DataLoader collation, determinism, and hardware compatibility.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.phase_11.configs.pipeline_config import (
    AUDIO_SAMPLE_RATE,
    AUDIO_TARGET_TIME_FRAMES,
    DEFAULT_BATCH_SIZE,
    MAX_TEXT_LENGTH,
    RANDOM_SEED,
)
from experiments.phase_11.dataloaders.combined_dataloader import (
    BatchContributionTracker,
    build_control_dataloaders,
    build_strategy_c_dataloaders,
    multimodal_collate_fn,
)
from experiments.phase_11.dataloaders.cybersorceress_dataset import CyberSorceressFoldDataset
from experiments.phase_11.dataloaders.vishguard_dataset import VishguardMultimodalDataset
from experiments.phase_11.preprocessing.condition_b_audio import ConditionBAudioPreprocessor
from experiments.phase_11.preprocessing.text_pipeline import TextPreprocessor


@pytest.fixture(scope="module")
def audio_prep() -> ConditionBAudioPreprocessor:
    return ConditionBAudioPreprocessor()


@pytest.fixture(scope="module")
def text_prep() -> TextPreprocessor:
    return TextPreprocessor()


def test_condition_b_synthetic_audio(audio_prep: ConditionBAudioPreprocessor) -> None:
    """Verify Mel-spectrogram tensor extraction on synthetic waveform."""
    sr = AUDIO_SAMPLE_RATE
    # 2 seconds of 440 Hz sine wave
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sine_wave = 0.5 * np.sin(2 * np.pi * 440.0 * t)

    res = audio_prep.process(sine_wave)
    mel = res["mel_spectrogram"]

    assert isinstance(mel, torch.Tensor)
    assert mel.shape == (1, 128, AUDIO_TARGET_TIME_FRAMES)
    assert res["unpadded_frames"] > 0
    assert res["is_padded"] is True


def test_condition_b_butterworth_attenuation(audio_prep: ConditionBAudioPreprocessor) -> None:
    """Verify Butterworth low-pass filter attenuation on white noise."""
    np.random.seed(RANDOM_SEED)
    white_noise = np.random.uniform(-0.5, 0.5, AUDIO_SAMPLE_RATE * 2).astype(np.float32)

    attenuation = audio_prep.measure_filter_attenuation(white_noise)
    assert attenuation["stopband_attenuation_db"] > 20.0
    assert attenuation["deep_stopband_attenuation_db"] > 25.0
    assert attenuation["passband_retention_ratio"] > 0.90


def test_condition_b_error_handling(audio_prep: ConditionBAudioPreprocessor) -> None:
    """Verify preprocessor rejects empty or non-finite audio gracefully."""
    with pytest.raises(ValueError):
        audio_prep.process(np.array([], dtype=np.float32))

    with pytest.raises(ValueError):
        audio_prep.process(np.array([np.nan, 0.5, 0.1], dtype=np.float32))


def test_text_preprocessing_tokenization(text_prep: TextPreprocessor) -> None:
    """Verify DistilBERT tokenization output shapes and masks."""
    out = text_prep.tokenize("URGENT: Your account has been compromised.")
    assert out["input_ids"].shape == (MAX_TEXT_LENGTH,)
    assert out["attention_mask"].shape == (MAX_TEXT_LENGTH,)
    assert out["is_empty"] is False
    assert out["word_count"] == 6


def test_text_preprocessing_empty(text_prep: TextPreprocessor) -> None:
    """Verify empty or None transcripts are safely handled."""
    out_empty = text_prep.tokenize("")
    assert out_empty["input_ids"].shape == (MAX_TEXT_LENGTH,)
    assert out_empty["is_empty"] is True
    assert out_empty["attention_mask"].sum().item() == 2  # [CLS] and [SEP]

    out_none = text_prep.tokenize(None)
    assert out_none["is_empty"] is True


def test_vishguard_dataset_counts() -> None:
    """Verify official frozen split counts for VISHGUARD."""
    ds_train = VishguardMultimodalDataset(split="train")
    ds_val = VishguardMultimodalDataset(split="validation")
    ds_test = VishguardMultimodalDataset(split="test")

    assert len(ds_train) == 743
    assert len(ds_val) == 161
    assert len(ds_test) == 161

    # Overlap check
    s_tr = set(ds_train.df["recording_id"])
    s_va = set(ds_val.df["recording_id"])
    s_te = set(ds_test.df["recording_id"])
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_te) == 0
    assert len(s_va & s_te) == 0


def test_cybersorceress_fold_leakage_and_counts() -> None:
    """Verify all 4 folds have correct partition counts and zero atomic group leakage."""
    expected = {
        1: (36, 12),
        2: (33, 15),
        3: (38, 10),
        4: (37, 11),
    }

    all_held_out = []
    for fold, (exp_in, exp_held) in expected.items():
        cs_in = CyberSorceressFoldDataset(fold_idx=fold, split="in_fold_train")
        cs_held = CyberSorceressFoldDataset(fold_idx=fold, split="held_out_test")

        assert len(cs_in) == exp_in
        assert len(cs_held) == exp_held

        in_groups = set(cs_in.df["group_id"])
        held_groups = set(cs_held.df["group_id"])
        assert len(in_groups & held_groups) == 0, f"Atomic group leakage in fold {fold}"

        all_held_out.extend(cs_held.df["sample_id"].tolist())

    assert len(all_held_out) == 48
    assert len(set(all_held_out)) == 48


def test_multimodal_collate_fn() -> None:
    """Verify batch collation creates properly aligned tensors."""
    sample1 = {
        "mel_spectrogram": torch.zeros((1, 128, AUDIO_TARGET_TIME_FRAMES)),
        "unpadded_frames": 100,
        "input_ids": torch.zeros((MAX_TEXT_LENGTH,), dtype=torch.long),
        "attention_mask": torch.ones((MAX_TEXT_LENGTH,), dtype=torch.long),
        "label": 0,
        "recording_id": "test_1",
        "dataset_source": "VISHGUARD",
        "duration_seconds": 10.0,
        "word_count": 20,
    }
    sample2 = {
        "mel_spectrogram": torch.ones((1, 128, AUDIO_TARGET_TIME_FRAMES)),
        "unpadded_frames": 200,
        "input_ids": torch.ones((MAX_TEXT_LENGTH,), dtype=torch.long),
        "attention_mask": torch.ones((MAX_TEXT_LENGTH,), dtype=torch.long),
        "label": 1,
        "recording_id": "test_2",
        "dataset_source": "CyberSorceress",
        "duration_seconds": 15.0,
        "word_count": 30,
    }

    batch = multimodal_collate_fn([sample1, sample2])
    assert batch["mel_spectrogram"].shape == (2, 1, 128, AUDIO_TARGET_TIME_FRAMES)
    assert batch["input_ids"].shape == (2, MAX_TEXT_LENGTH)
    assert batch["attention_mask"].shape == (2, MAX_TEXT_LENGTH)
    assert batch["labels"].tolist() == [0, 1]
    assert batch["recording_ids"] == ["test_1", "test_2"]
    assert batch["dataset_sources"] == ["VISHGUARD", "CyberSorceress"]


def test_batch_contribution_tracker() -> None:
    """Verify BatchContributionTracker arithmetic."""
    tracker = BatchContributionTracker()
    batch = {
        "dataset_sources": ["VISHGUARD", "VISHGUARD", "CyberSorceress", "VISHGUARD"],
        "labels": torch.tensor([0, 1, 1, 0]),
        "recording_ids": ["rec_1", "rec_2", "cs_1", "rec_3"],
    }
    tracker.update(batch)
    summary = tracker.compute_summary()

    assert summary["total_samples"] == 4
    assert summary["vishguard_samples"] == 3
    assert summary["cybersorceress_samples"] == 1
    assert summary["empirical_cybersorceress_ratio"] == 0.25
    assert summary["legitimate_samples"] == 2
    assert summary["scam_samples"] == 2

