"""
External Feature Generation for CyberSorceress Audio Recordings.

Generates standardized 128-band Log-Mel spectrogram tensors matching the exact
VISHGUARD feature configuration:
  - Input: 16 kHz Mono WAV audio from datasets/processed/CyberSorceress/audio/
  - Target shape per window: [1, 128, 2320]
  - STFT config: n_fft=1024, win_length=1024, hop_length=256, n_mels=128, f_min=0, f_max=8000, top_db=80.0
  - Windowing Strategy: Sequential contiguous tiling of long recordings (window_size = 593,664 samples ~= 37.104s = 2320 frames).
    Only the final short segment is padded with pad_value=-80.0 dB.
  - Generates:
    - datasets/features/CyberSorceress/audio/<class>/<sample_id>_win<idx>.pt
    - datasets/features/CyberSorceress/cybersorceress_window_manifest.csv
    - datasets/features/CyberSorceress/feature_config.json
"""

from __future__ import annotations

import os
import sys
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.transforms as T

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cybersorceress_features")


class ExternalMelExtractor:
    """Extracts standardized Log-Mel spectrograms matching VISHGUARD specifications."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
    ) -> None:
        if config_path is None:
            config_path = PROJECT_ROOT / "datasets" / "features" / "VISHGUARD" / "feature_config.json"

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.sample_rate = self.cfg["sample_rate"]
        self.n_fft = self.cfg["n_fft"]
        self.win_length = self.cfg["win_length"]
        self.hop_length = self.cfg["hop_length"]
        self.n_mels = self.cfg["n_mels"]
        self.f_min = self.cfg["f_min"]
        self.f_max = self.cfg["f_max"]
        self.top_db = self.cfg["top_db"]
        self.target_time_frames = self.cfg["target_time_frames"]
        self.pad_value = self.cfg["pad_value"]

        # Number of samples corresponding to target_time_frames (593,664 samples for 2320 frames)
        self.window_samples = (self.target_time_frames - 1) * self.hop_length  # 593,664

        self.mel_transform = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
            power=2.0,
        )
        self.amp_to_db = T.AmplitudeToDB(stype="power", top_db=self.top_db)

    def extract_from_waveform(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Extract Log-Mel spectrogram and pad/crop to target_time_frames.
        Waveform shape: [1, samples] or [samples]
        Returns:
            padded_mel: [1, n_mels, target_time_frames]
            unpadded_frames: int
        """
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)

        with torch.no_grad():
            raw_mel = self.mel_transform(waveform)
            log_mel = self.amp_to_db(raw_mel)  # [1, 128, frames]
            unpadded_frames = log_mel.shape[-1]

            if unpadded_frames < self.target_time_frames:
                pad_amount = self.target_time_frames - unpadded_frames
                padded_mel = F.pad(log_mel, (0, pad_amount), mode="constant", value=self.pad_value)
            else:
                padded_mel = log_mel[:, :, : self.target_time_frames]

        return padded_mel, unpadded_frames

    def process_recording_windows(
        self,
        audio_path: Path,
        label: str,
        label_binary: int,
        output_dir: Path,
    ) -> List[Dict[str, Any]]:
        """
        Slice recording into sequential contiguous windows, extract spectrograms, and save tensors.
        """
        data, sr = sf.read(str(audio_path), dtype="float32")
        if sr != self.sample_rate:
            raise ValueError(f"Sample rate mismatch: {sr} != {self.sample_rate}")

        total_samples = len(data)
        total_duration = total_samples / sr
        sample_id = audio_path.stem

        # Determine start positions for contiguous non-overlapping windows
        # Window size is 593,664 samples (37.104s)
        window_size = self.window_samples

        if total_samples <= window_size:
            slices = [(0, total_samples)]
        else:
            slices = []
            start = 0
            while start < total_samples:
                end = min(start + window_size, total_samples)
                slices.append((start, end))
                start = end

        total_windows = len(slices)
        window_records: List[Dict[str, Any]] = []

        for win_idx, (start_samp, end_samp) in enumerate(slices):
            window_id = f"{sample_id}_win{win_idx}"
            audio_slice = data[start_samp:end_samp]
            is_padded = len(audio_slice) < window_size

            # Extract spectrogram
            tensor_waveform = torch.from_numpy(audio_slice).float()
            mel_tensor, unpadded_frames = self.extract_from_waveform(tensor_waveform)

            # Sanity checks
            if mel_tensor.shape != torch.Size([1, self.n_mels, self.target_time_frames]):
                raise ValueError(f"Invalid tensor shape {mel_tensor.shape} for {window_id}")
            if not torch.all(torch.isfinite(mel_tensor)):
                raise ValueError(f"Non-finite values detected in {window_id}")

            # Save tensor
            class_dir = output_dir / label
            class_dir.mkdir(parents=True, exist_ok=True)
            out_tensor_path = class_dir / f"{window_id}.pt"
            torch.save(mel_tensor, out_tensor_path)

            record = {
                "window_id": window_id,
                "recording_id": sample_id,
                "window_index": win_idx,
                "total_windows": total_windows,
                "label": label,
                "label_binary": label_binary,
                "start_sample": start_samp,
                "end_sample": end_samp,
                "start_sec": round(start_samp / sr, 4),
                "end_sec": round(end_samp / sr, 4),
                "original_duration_sec": round(total_duration, 4),
                "unpadded_frames": unpadded_frames,
                "padded_frames": self.target_time_frames,
                "is_padded": is_padded,
                "tensor_path": str(out_tensor_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "is_finite": True,
            }
            window_records.append(record)

        return window_records


def run_feature_generation() -> pd.DataFrame:
    """Generate Mel-spectrogram features for all processed CyberSorceress recordings."""
    processed_audio_dir = PROJECT_ROOT / "datasets" / "processed" / "CyberSorceress" / "audio"
    if not processed_audio_dir.exists():
        raise FileNotFoundError(f"Processed audio directory missing: {processed_audio_dir}")

    features_root = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress"
    features_audio_dir = features_root / "audio"
    features_audio_dir.mkdir(parents=True, exist_ok=True)

    # Provenance: copy VISHGUARD feature config
    src_cfg = PROJECT_ROOT / "datasets" / "features" / "VISHGUARD" / "feature_config.json"
    dst_cfg = features_root / "feature_config.json"
    shutil.copy2(src_cfg, dst_cfg)
    logger.info(f"Copied feature config to {dst_cfg}")

    extractor = ExternalMelExtractor(config_path=dst_cfg)

    # Read audit or metadata to get labels
    meta_path = PROJECT_ROOT / "datasets" / "metadata" / "cybersorceress_audit.csv"
    if meta_path.exists():
        meta_df = pd.read_csv(meta_path)
        id_to_label = dict(zip(meta_df["sample_id"], meta_df["label"]))
    else:
        id_to_label = {}

    audio_files = sorted(list(processed_audio_dir.rglob("*.wav")))
    logger.info(f"Found {len(audio_files)} processed WAV files to extract features from.")

    all_window_records: List[Dict[str, Any]] = []
    for idx, wav_path in enumerate(audio_files, 1):
        sample_id = wav_path.stem
        # Derive label from audit metadata or parent directory
        if sample_id in id_to_label:
            label = id_to_label[sample_id]
        else:
            label = "legitimate" if "legit" in wav_path.parent.name.lower() or "normal" in sample_id else "scam"

        label_binary = 0 if label == "legitimate" else 1

        win_recs = extractor.process_recording_windows(
            audio_path=wav_path,
            label=label,
            label_binary=label_binary,
            output_dir=features_audio_dir,
        )
        all_window_records.extend(win_recs)
        logger.info(
            f"[{idx:02d}/{len(audio_files):02d}] {sample_id} ({label}) -> {len(win_recs)} window(s)"
        )

    df_windows = pd.DataFrame(all_window_records)
    manifest_path = features_root / "cybersorceress_window_manifest.csv"
    df_windows.to_csv(manifest_path, index=False)
    logger.info(f"Saved window feature manifest to {manifest_path}")

    logger.info(
        f"Feature generation complete: {len(df_windows)} total windows generated across {len(audio_files)} recordings."
    )
    return df_windows


if __name__ == "__main__":
    run_feature_generation()

