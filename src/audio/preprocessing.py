"""
Audio Preprocessing Pipeline for VISHGUARD English Dataset.

This module resamples audio recordings to a unified 16,000 Hz sample rate and
converts stereo channels to mono, saving the standardized recordings to the
processed directory and maintaining comprehensive processing metadata.

Key capabilities:
  - High-quality band-limited sinc interpolation via soxr (Very High Quality mode).
  - Clean downmixing from multi-channel to mono (channel averaging).
  - Non-destructive processing (original raw files are strictly untouched).
  - Preservation of directory hierarchy and file naming.
  - Generates recording-level metadata tracking sample rates, channels, durations, and errors.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

# Project root resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("audio_preprocessing")


class AudioPreprocessor:
    """Standardizes audio to 16 kHz mono linear PCM format."""

    def __init__(
        self,
        target_sample_rate: int = 16000,
        resample_quality: str = "soxr_vhq",
        output_subtype: str = "PCM_16",
    ):
        self.target_sample_rate = target_sample_rate
        self.resample_quality = resample_quality
        self.output_subtype = output_subtype

    def process_file(
        self,
        input_path: Path,
        output_path: Path,
    ) -> Dict[str, Any]:
        """
        Process a single audio file: load, downmix to mono, resample to 16 kHz,
        and save as uncompressed PCM_16 WAV.
        """
        metrics: Dict[str, Any] = {
            "original_file": str(input_path),
            "processed_file": str(output_path),
            "original_sr": None,
            "processed_sr": self.target_sample_rate,
            "original_channels": None,
            "processed_channels": 1,
            "original_duration": 0.0,
            "processed_duration": 0.0,
            "duration_diff": 0.0,
            "original_samples": 0,
            "processed_samples": 0,
            "status": "FAILED",
            "error_message": "",
            "peak_amplitude": 0.0,
            "is_clipped": False,
        }

        try:
            # Read input audio with soundfile as float32 in range [-1.0, 1.0]
            audio_data, orig_sr = sf.read(str(input_path), dtype="float32", always_2d=False)
            metrics["original_sr"] = int(orig_sr)

            # Determine original channels and duration
            if audio_data.ndim == 1:
                orig_channels = 1
                mono_data = audio_data
            elif audio_data.ndim == 2:
                orig_channels = audio_data.shape[1]
                # Downmix to mono: average all channels
                mono_data = np.mean(audio_data, axis=1)
            else:
                raise ValueError(f"Unsupported audio dimension: {audio_data.ndim}")

            metrics["original_channels"] = orig_channels
            metrics["original_samples"] = len(mono_data)
            metrics["original_duration"] = round(len(mono_data) / orig_sr, 4)

            # Resample to target sample rate if needed
            if orig_sr != self.target_sample_rate:
                resampled_data = soxr.resample(
                    mono_data,
                    orig_sr,
                    self.target_sample_rate,
                    quality=self.resample_quality,
                )
            else:
                resampled_data = mono_data

            # Numerical validity check
            if not np.all(np.isfinite(resampled_data)):
                raise ValueError("Resampled audio contains non-finite values (NaN or Inf)")

            # Peak amplitude and clipping check
            peak = float(np.max(np.abs(resampled_data))) if len(resampled_data) > 0 else 0.0
            metrics["peak_amplitude"] = round(peak, 6)
            if peak > 1.0:
                metrics["is_clipped"] = True
                # Clip gently to avoid PCM overflow
                resampled_data = np.clip(resampled_data, -1.0, 1.0)

            # Ensure parent output directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save processed audio as 16-bit PCM WAV
            sf.write(
                str(output_path),
                resampled_data,
                self.target_sample_rate,
                subtype=self.output_subtype,
            )

            metrics["processed_samples"] = len(resampled_data)
            metrics["processed_duration"] = round(len(resampled_data) / self.target_sample_rate, 4)
            metrics["duration_diff"] = round(
                abs(metrics["processed_duration"] - metrics["original_duration"]), 4
            )
            metrics["status"] = "SUCCESS"

        except Exception as e:
            metrics["status"] = "FAILED"
            metrics["error_message"] = str(e)
            logger.error("Failed processing %s: %s", input_path.name, e)

        return metrics


def find_raw_dataset_dir(project_root: Path) -> Path:
    """Find the raw VISHGUARD dataset directory."""
    candidates = [
        project_root / "datasets" / "raw" / "VISHGUARD",
        project_root / "datasets" / "raw" / "VISHGAURD",
        project_root / "datasets" / "raw" / "vishguard",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand
    raise FileNotFoundError("Could not locate raw VISHGUARD dataset directory.")


def run_preprocessing(
    project_root: Optional[Path] = None,
    raw_dir: Optional[Path] = None,
    output_audio_dir: Optional[Path] = None,
    metadata_output_path: Optional[Path] = None,
    target_sr: int = 16000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run audio preprocessing for all recordings in the VISHGUARD dataset.
    """
    root = project_root or PROJECT_ROOT
    raw_dataset_dir = raw_dir or find_raw_dataset_dir(root)
    out_audio_dir = output_audio_dir or root / "datasets" / "processed" / "VISHGUARD" / "audio"
    out_meta_path = (
        metadata_output_path
        or root / "datasets" / "processed" / "VISHGUARD" / "processed_metadata.csv"
    )

    logger.info("Raw dataset source: %s", raw_dataset_dir)
    logger.info("Processed audio destination: %s", out_audio_dir)
    logger.info("Processed metadata destination: %s", out_meta_path)

    # Load audit CSV or discover files
    audit_csv_path = root / "datasets" / "metadata" / "vishguard_audit.csv"
    if audit_csv_path.exists():
        audit_df = pd.read_csv(audit_csv_path)
        logger.info("Loaded audit catalog with %d recordings.", len(audit_df))
    else:
        audit_df = None
        logger.warning("Audit CSV not found at %s. Scanning disk directly.", audit_csv_path)

    preprocessor = AudioPreprocessor(target_sample_rate=target_sr)
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    out_meta_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    start_time = time.time()

    if audit_df is not None:
        total = len(audit_df)
        for idx, row in audit_df.iterrows():
            orig_rel_proj = row["relative_path"]
            input_file = root / orig_rel_proj
            subfolder = row["folder_label"]
            file_name = row["file_name"]
            output_file = out_audio_dir / subfolder / file_name

            res = preprocessor.process_file(input_file, output_file)

            # Relative paths for metadata
            rec = {
                "original_file_path": str(input_file.relative_to(root)).replace("\\", "/"),
                "processed_file_path": str(output_file.relative_to(root)).replace("\\", "/"),
                "original_sample_rate": res["original_sr"],
                "processed_sample_rate": res["processed_sr"],
                "original_channel_count": res["original_channels"],
                "processed_channel_count": res["processed_channels"],
                "original_duration": res["original_duration"],
                "processed_duration": res["processed_duration"],
                "duration_diff": res["duration_diff"],
                "original_label": row["folder_label"],
                "transcript_reference": row.get("transcript_relative_path", ""),
                "processing_status": res["status"],
                "processing_errors": res["error_message"],
                "peak_amplitude": res["peak_amplitude"],
                "is_clipped": res["is_clipped"],
            }
            records.append(rec)
            if (idx + 1) % 200 == 0 or (idx + 1) == total:
                logger.info("Processed %d / %d recordings (%.1f%%)", idx + 1, total, (idx + 1) / total * 100)
    else:
        # Fallback disk discovery
        raw_audio_files = sorted(list(raw_dataset_dir.glob("audio/**/*.wav")))
        total = len(raw_audio_files)
        for idx, input_file in enumerate(raw_audio_files):
            rel_to_audio = input_file.relative_to(raw_dataset_dir / "audio")
            output_file = out_audio_dir / rel_to_audio
            res = preprocessor.process_file(input_file, output_file)
            subfolder = input_file.parent.name
            rec = {
                "original_file_path": str(input_file.relative_to(root)).replace("\\", "/"),
                "processed_file_path": str(output_file.relative_to(root)).replace("\\", "/"),
                "original_sample_rate": res["original_sr"],
                "processed_sample_rate": res["processed_sr"],
                "original_channel_count": res["original_channels"],
                "processed_channel_count": res["processed_channels"],
                "original_duration": res["original_duration"],
                "processed_duration": res["processed_duration"],
                "duration_diff": res["duration_diff"],
                "original_label": subfolder,
                "transcript_reference": f"transcripts/{input_file.stem}.txt",
                "processing_status": res["status"],
                "processing_errors": res["error_message"],
                "peak_amplitude": res["peak_amplitude"],
                "is_clipped": res["is_clipped"],
            }
            records.append(rec)

    elapsed = time.time() - start_time
    proc_df = pd.DataFrame(records)
    proc_df.to_csv(out_meta_path, index=False)
    logger.info("Saved processed metadata CSV to %s (%d rows)", out_meta_path, len(proc_df))

    succeeded = (proc_df["processing_status"] == "SUCCESS").sum()
    failed = (proc_df["processing_status"] == "FAILED").sum()
    summary = {
        "total_recordings": len(proc_df),
        "succeeded": int(succeeded),
        "failed": int(failed),
        "elapsed_seconds": round(elapsed, 2),
        "processed_metadata_path": str(out_meta_path),
        "processed_audio_dir": str(out_audio_dir),
    }

    logger.info(
        "Preprocessing complete in %.2fs: %d succeeded, %d failed",
        elapsed,
        succeeded,
        failed,
    )
    return proc_df, summary


def main():
    parser = argparse.ArgumentParser(description="Preprocess VISHGUARD audio to 16kHz mono")
    parser.add_argument("--raw-dir", type=str, default=None, help="Raw dataset root directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for audio")
    parser.add_argument("--output-meta", type=str, default=None, help="Output metadata CSV path")
    parser.add_argument("--target-sr", type=int, default=16000, help="Target sample rate (Hz)")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    out_meta = Path(args.output_meta) if args.output_meta else None

    proc_df, summary = run_preprocessing(
        project_root=PROJECT_ROOT,
        raw_dir=raw_dir,
        output_audio_dir=out_dir,
        metadata_output_path=out_meta,
        target_sr=args.target_sr,
    )

    print("\n" + "=" * 60)
    print("VISHGUARD AUDIO PREPROCESSING EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Total recordings:      {summary['total_recordings']}")
    print(f"Succeeded:             {summary['succeeded']}")
    print(f"Failed:                {summary['failed']}")
    print(f"Elapsed time:          {summary['elapsed_seconds']}s")
    print(f"Processed audio dir:   {summary['processed_audio_dir']}")
    print(f"Processed metadata:    {summary['processed_metadata_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()

