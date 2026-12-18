"""
Audio Preprocessing Pipeline for CyberSorceress External Dataset.

Standardizes external audio recordings (WAV, MP3, AAC, 3GP) to:
  - 16,000 Hz sample rate
  - 1-channel Mono
  - Standard uncompressed 16-bit linear PCM WAV (subtype='PCM_16')
  - Uses high-quality band-limited sinc interpolation via soxr (soxr_vhq)
  - Preserves exact raw files untouched under datasets/raw/CyberSorceress/
  - Saves standardized audio under datasets/processed/CyberSorceress/audio/
"""

from __future__ import annotations

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import av
import soundfile as sf
import soxr

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cybersorceress_audio_prep")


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


class ExternalAudioPreprocessor:
    """Standardizes external audio to 16 kHz mono linear PCM WAV."""

    def __init__(
        self,
        target_sample_rate: int = 16000,
        resample_quality: str = "soxr_vhq",
        output_subtype: str = "PCM_16",
    ) -> None:
        self.target_sample_rate = target_sample_rate
        self.resample_quality = resample_quality
        self.output_subtype = output_subtype

    def decode_audio(self, file_path: Path) -> Tuple[np.ndarray, int, int]:
        """
        Decode audio file returning (waveform_float32, sample_rate, channels).
        Tries PyAV first (for AAC, 3GP, MP3, WAV), then soundfile.
        """
        try:
            container = av.open(str(file_path))
            if len(container.streams.audio) == 0:
                raise ValueError("No audio streams found in container")
            stream = container.streams.audio[0]
            sr = stream.sample_rate
            channels = stream.channels

            frames = [f.to_ndarray() for f in container.decode(stream)]
            if len(frames) == 0:
                raise ValueError("Container yielded 0 audio frames")

            waveform = np.concatenate(frames, axis=1)  # (channels, samples)

            # Convert to float32 in [-1.0, 1.0]
            if waveform.dtype == np.int16:
                wf_float = waveform.astype(np.float32) / 32768.0
            elif waveform.dtype == np.int32:
                wf_float = waveform.astype(np.float32) / 2147483648.0
            else:
                wf_float = waveform.astype(np.float32)

            return wf_float, sr, channels
        except Exception as e_av:
            # Fallback to soundfile for WAV/MP3
            try:
                data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
                # data is (samples, channels)
                wf_float = data.T  # (channels, samples)
                channels = wf_float.shape[0]
                return wf_float, sr, channels
            except Exception as e_sf:
                raise RuntimeError(f"Decoding failed with av ({e_av}) and soundfile ({e_sf})")

    def process_file(
        self,
        input_path: Path,
        output_path: Path,
    ) -> Dict[str, Any]:
        """
        Process single audio file: decode, convert to mono, resample to 16 kHz, save WAV.
        """
        metrics: Dict[str, Any] = {
            "sample_id": input_path.stem,
            "filename": input_path.name,
            "original_path": str(input_path),
            "processed_path": str(output_path),
            "original_sr": 0,
            "processed_sr": self.target_sample_rate,
            "original_channels": 0,
            "processed_channels": 1,
            "original_duration": 0.0,
            "processed_duration": 0.0,
            "duration_diff": 0.0,
            "original_samples": 0,
            "processed_samples": 0,
            "peak_amplitude": 0.0,
            "is_clipped": False,
            "status": "FAILED",
            "error_message": "",
        }

        try:
            wf_float, orig_sr, orig_channels = self.decode_audio(input_path)
            metrics["original_sr"] = orig_sr
            metrics["original_channels"] = orig_channels

            # Downmix to mono: average across channels
            if wf_float.ndim == 2:
                mono_audio = np.mean(wf_float, axis=0)
            elif wf_float.ndim == 1:
                mono_audio = wf_float
            else:
                raise ValueError(f"Unexpected waveform dimension: {wf_float.ndim}")

            orig_samples = len(mono_audio)
            metrics["original_samples"] = orig_samples
            orig_duration = orig_samples / orig_sr
            metrics["original_duration"] = round(orig_duration, 4)

            # Resample to 16,000 Hz if needed
            if orig_sr != self.target_sample_rate:
                resampled_audio = soxr.resample(
                    mono_audio,
                    orig_sr,
                    self.target_sample_rate,
                    quality=self.resample_quality,
                )
            else:
                resampled_audio = mono_audio

            # Finite check
            if not np.all(np.isfinite(resampled_audio)):
                raise ValueError("Resampled audio contains non-finite values (NaN or Inf)")

            # Check peak and avoid PCM clipping
            peak = float(np.max(np.abs(resampled_audio))) if len(resampled_audio) > 0 else 0.0
            metrics["peak_amplitude"] = round(peak, 6)
            if peak > 1.0:
                metrics["is_clipped"] = True
                resampled_audio = np.clip(resampled_audio, -1.0, 1.0)

            # Write WAV file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(
                str(output_path),
                resampled_audio,
                self.target_sample_rate,
                subtype=self.output_subtype,
            )

            processed_samples = len(resampled_audio)
            processed_duration = processed_samples / self.target_sample_rate
            metrics["processed_samples"] = processed_samples
            metrics["processed_duration"] = round(processed_duration, 4)
            metrics["duration_diff"] = round(abs(processed_duration - orig_duration), 4)
            metrics["status"] = "SUCCESS"

        except Exception as e:
            metrics["error_message"] = str(e)
            logger.error(f"Error processing {input_path.name}: {e}")

        return metrics


def run_audio_preprocessing() -> pd.DataFrame:
    """Preprocess all CyberSorceress audio recordings."""
    raw_dir = get_cybersorceress_raw_dir()
    audio_raw = raw_dir / "audio"
    if not audio_raw.exists():
        raise FileNotFoundError(f"Missing raw audio directory: {audio_raw}")

    processed_dir = PROJECT_ROOT / "datasets" / "processed" / "CyberSorceress" / "audio"
    processed_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = ExternalAudioPreprocessor(
        target_sample_rate=16000,
        resample_quality="soxr_vhq",
        output_subtype="PCM_16",
    )

    audio_files = sorted([f for f in audio_raw.rglob("*") if f.is_file()])
    logger.info(f"Found {len(audio_files)} audio files to process in {audio_raw}")

    results = []
    for idx, af in enumerate(audio_files, 1):
        # Preserve class folder structure (legitimate vs scam)
        rel_parent = af.parent.relative_to(audio_raw)
        out_file = processed_dir / rel_parent / f"{af.stem}.wav"

        res = preprocessor.process_file(af, out_file)
        results.append(res)
        logger.info(
            f"[{idx:02d}/{len(audio_files):02d}] {af.name} -> {out_file.name} | "
            f"Orig SR: {res['original_sr']} | Dur: {res['processed_duration']:.2f}s | Status: {res['status']}"
        )

    df_results = pd.DataFrame(results)
    meta_path = PROJECT_ROOT / "datasets" / "processed" / "CyberSorceress" / "audio_processing_metadata.csv"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(meta_path, index=False)
    logger.info(f"Saved audio processing metadata to {meta_path}")

    # Summary
    success_count = (df_results["status"] == "SUCCESS").sum()
    logger.info(f"Successfully processed {success_count}/{len(df_results)} audio recordings.")
    return df_results


if __name__ == "__main__":
    run_audio_preprocessing()

