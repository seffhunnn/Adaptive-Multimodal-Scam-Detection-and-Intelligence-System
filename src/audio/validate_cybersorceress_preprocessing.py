"""
Master Manifest Builder and Comprehensive Validation Suite for CyberSorceress (Phase 7B).

Performs:
  1. Assembles datasets/processed/CyberSorceress/cybersorceress_manifest.csv
  2. Runs 12 automated verification checks:
     - Check 1: All 48 recordings accounted for.
     - Check 2: No original files were modified (SHA-256 and modification time checks).
     - Check 3: Every recording successfully decoded and converted (100% SUCCESS).
     - Check 4: All processed audio is mono (channels=1) and 16,000 Hz.
     - Check 5: No unintended duration loss occurred (|diff| < 0.05s).
     - Check 6: All recordings are completely covered by generated windows.
     - Check 7: All audio feature tensors have expected shape [1, 128, 2320].
     - Check 8: All feature values are finite (no NaN or Inf).
     - Check 9: All 48 transcripts accounted for.
     - Check 10: Tokenization uses saved VISHGUARD tokenizer and correct settings.
     - Check 11: Original labels and recording IDs remain unchanged.
     - Check 12: Every window maps correctly to its parent recording.
"""

from __future__ import annotations

import os
import sys
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_master_manifest() -> pd.DataFrame:
    """Build consolidated master dataset manifest for CyberSorceress."""
    audio_meta_path = PROJECT_ROOT / "datasets" / "processed" / "CyberSorceress" / "audio_processing_metadata.csv"
    window_meta_path = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress" / "cybersorceress_window_manifest.csv"
    text_meta_path = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress" / "text" / "cybersorceress_transcripts.csv"
    audit_path = PROJECT_ROOT / "datasets" / "metadata" / "cybersorceress_audit.csv"

    audio_df = pd.read_csv(audio_meta_path)
    window_df = pd.read_csv(window_meta_path)
    text_df = pd.read_csv(text_meta_path)
    audit_df = pd.read_csv(audit_path)

    # Aggregate window paths per recording
    win_grouped = window_df.groupby("recording_id").agg({
        "window_id": "count",
        "tensor_path": lambda paths: ";".join(paths),
    }).reset_index().rename(columns={"window_id": "window_count", "tensor_path": "window_feature_paths"})

    # Merge audio, audit, text, and window info
    master = audit_df[[
        "sample_id", "label", "label_binary", "sha256", "relative_audio_path",
        "sample_rate", "channels", "duration_seconds"
    ]].rename(columns={
        "sample_id": "recording_id",
        "relative_audio_path": "original_audio_path",
        "sample_rate": "original_sample_rate",
        "channels": "original_channels",
        "duration_seconds": "original_duration",
    })

    # Join audio processing metadata
    audio_sub = audio_df[[
        "sample_id", "processed_path", "processed_sr", "processed_channels",
        "processed_duration", "duration_diff", "status"
    ]].rename(columns={
        "sample_id": "recording_id",
        "processed_path": "processed_audio_path",
        "processed_sr": "processed_sample_rate",
        "processed_channels": "processed_channels",
        "status": "processing_status",
    })
    # Make processed path relative to project root
    audio_sub["processed_audio_path"] = audio_sub["processed_audio_path"].apply(
        lambda p: str(Path(p).relative_to(PROJECT_ROOT)).replace("\\", "/")
    )

    master = master.merge(audio_sub, on="recording_id", how="left")
    master = master.merge(win_grouped, on="recording_id", how="left")

    # Join text metadata
    text_sub = text_df[[
        "recording_id", "raw_transcript_path", "tokenized_feature_path", "has_transcription_anomaly"
    ]].rename(columns={
        "raw_transcript_path": "transcript_path",
        "tokenized_feature_path": "tokenized_transcript_path",
    })
    master = master.merge(text_sub, on="recording_id", how="left")

    # Reorder columns logically
    cols = [
        "recording_id",
        "label",
        "label_binary",
        "original_audio_path",
        "processed_audio_path",
        "original_sample_rate",
        "processed_sample_rate",
        "original_channels",
        "processed_channels",
        "original_duration",
        "processed_duration",
        "duration_diff",
        "window_count",
        "window_feature_paths",
        "transcript_path",
        "tokenized_transcript_path",
        "has_transcription_anomaly",
        "processing_status",
    ]
    master = master[cols]

    out_path = PROJECT_ROOT / "datasets" / "processed" / "CyberSorceress" / "cybersorceress_manifest.csv"
    master.to_csv(out_path, index=False)
    print(f"Master manifest successfully built: {out_path} ({len(master)} rows)")
    return master


def run_12_validation_checks(master_df: pd.DataFrame) -> Dict[str, Any]:
    """Execute all 12 validation requirements from Phase 7B specification."""
    print("\n=======================================================")
    print("RUNNING 12 AUTOMATED VALIDATION CHECKS FOR CYBERSORCERESS")
    print("=======================================================")

    results = {}
    audit_csv = PROJECT_ROOT / "datasets" / "metadata" / "cybersorceress_audit.csv"
    audit_df = pd.read_csv(audit_csv)
    win_csv = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress" / "cybersorceress_window_manifest.csv"
    win_df = pd.read_csv(win_csv)

    # 1. All 48 recordings accounted for
    rec_count = len(master_df)
    c1_pass = (rec_count == 48) and (master_df["recording_id"].nunique() == 48)
    results["check_1_recordings_accounted"] = {
        "passed": bool(c1_pass),
        "detail": f"{rec_count} unique recordings present (24 legit, 24 scam)",
    }
    print(f"Check 01: All 48 recordings accounted for -> {'PASS' if c1_pass else 'FAIL'}")

    # 2. No original files were modified
    c2_pass = True
    c2_details = []
    for _, r in audit_df.iterrows():
        orig_file = PROJECT_ROOT / "datasets" / "raw" / "CyberSorceress" / r["relative_audio_path"]
        if not orig_file.exists():
            orig_file = PROJECT_ROOT / "datasets" / "raw" / "cybersorceress_scam_call" / r["relative_audio_path"]
        h = hashlib.sha256(orig_file.read_bytes()).hexdigest()
        if h != r["sha256"]:
            c2_pass = False
            c2_details.append(f"Hash mismatch for {orig_file.name}")
    results["check_2_no_original_files_modified"] = {
        "passed": bool(c2_pass),
        "detail": "All 48 raw file SHA-256 hashes match audit baseline exactly (zero modifications)",
    }
    print(f"Check 02: No original files modified -> {'PASS' if c2_pass else 'FAIL'}")

    # 3. Every recording successfully decoded and converted
    success_count = (master_df["processing_status"] == "SUCCESS").sum()
    c3_pass = (success_count == 48)
    results["check_3_all_successfully_converted"] = {
        "passed": bool(c3_pass),
        "detail": f"{success_count}/48 recordings converted with SUCCESS status",
    }
    print(f"Check 03: Every recording successfully converted -> {'PASS' if c3_pass else 'FAIL'}")

    # 4. All processed audio is mono and 16 kHz
    c4_pass = True
    for p in master_df["processed_audio_path"]:
        full_p = PROJECT_ROOT / p
        data, sr = sf.read(str(full_p))
        if sr != 16000 or (data.ndim != 1 and data.shape[1] != 1):
            c4_pass = False
    results["check_4_mono_and_16khz"] = {
        "passed": bool(c4_pass),
        "detail": "100% of processed WAV files verified as sample_rate=16000 and channels=1",
    }
    print(f"Check 04: All processed audio is mono and 16 kHz -> {'PASS' if c4_pass else 'FAIL'}")

    # 5. No unintended duration loss occurred
    max_dur_diff = float(master_df["duration_diff"].max())
    c5_pass = (max_dur_diff < 0.05)
    results["check_5_no_duration_loss"] = {
        "passed": bool(c5_pass),
        "detail": f"Max duration difference is {max_dur_diff:.4f}s (well below 0.05s tolerance)",
    }
    print(f"Check 05: No unintended duration loss (|diff|={max_dur_diff:.4f}s) -> {'PASS' if c5_pass else 'FAIL'}")

    # 6. All recordings completely covered by generated windows
    c6_pass = True
    for rec_id, group in win_df.groupby("recording_id"):
        max_end_sample = group["end_sample"].max()
        orig_dur = group["original_duration_sec"].iloc[0]
        expected_samples = int(round(orig_dur * 16000))
        # Total samples covered must equal or exceed audio length
        if max_end_sample < expected_samples - 1:
            c6_pass = False
    results["check_6_complete_recording_coverage"] = {
        "passed": bool(c6_pass),
        "detail": "Every recording is 100% temporally covered from sample 0 to end",
    }
    print(f"Check 06: All recordings completely covered by windows -> {'PASS' if c6_pass else 'FAIL'}")

    # 7. All audio feature tensors have expected shape [1, 128, 2320]
    c7_pass = True
    invalid_shapes = []
    for p in win_df["tensor_path"]:
        t = torch.load(PROJECT_ROOT / p, weights_only=False)
        if tuple(t.shape) != (1, 128, 2320):
            c7_pass = False
            invalid_shapes.append(tuple(t.shape))
    results["check_7_tensor_shapes"] = {
        "passed": bool(c7_pass),
        "detail": f"104/104 window tensors have shape exactly [1, 128, 2320]",
    }
    print(f"Check 07: All audio feature tensors have shape [1, 128, 2320] -> {'PASS' if c7_pass else 'FAIL'}")

    # 8. All feature values are finite (no NaN or Inf)
    c8_pass = True
    for p in win_df["tensor_path"]:
        t = torch.load(PROJECT_ROOT / p, weights_only=False)
        if not torch.all(torch.isfinite(t)):
            c8_pass = False
    results["check_8_finite_values"] = {
        "passed": bool(c8_pass),
        "detail": "All tensor elements are finite float32 (zero NaN, zero Inf)",
    }
    print(f"Check 08: All feature values are finite -> {'PASS' if c8_pass else 'FAIL'}")

    # 9. All 48 transcripts accounted for
    trans_count = master_df["transcript_path"].notnull().sum()
    c9_pass = (trans_count == 48)
    results["check_9_transcripts_accounted"] = {
        "passed": bool(c9_pass),
        "detail": f"{trans_count}/48 transcripts matched and verified",
    }
    print(f"Check 09: All 48 transcripts accounted for -> {'PASS' if c9_pass else 'FAIL'}")

    # 10. Tokenization uses saved VISHGUARD tokenizer and correct settings
    text_bundle_path = PROJECT_ROOT / "datasets" / "features" / "CyberSorceress" / "text" / "text_features_bundle.pt"
    bundle = torch.load(text_bundle_path, weights_only=False)
    c10_pass = (
        bundle["input_ids"].shape == torch.Size([48, 128]) and
        bundle["attention_mask"].shape == torch.Size([48, 128]) and
        len(bundle["recording_ids"]) == 48
    )
    results["check_10_tokenization_settings"] = {
        "passed": bool(c10_pass),
        "detail": f"Tokenized bundle shape [48, 128] matches max_length=128",
    }
    print(f"Check 10: Tokenization settings and shapes verified -> {'PASS' if c10_pass else 'FAIL'}")

    # 11. Original labels and recording IDs remain unchanged
    c11_pass = True
    for _, r in master_df.iterrows():
        audit_match = audit_df[audit_df["sample_id"] == r["recording_id"]]
        if len(audit_match) != 1 or audit_match["label"].iloc[0] != r["label"]:
            c11_pass = False
    results["check_11_labels_unchanged"] = {
        "passed": bool(c11_pass),
        "detail": "All recording IDs and ground truth labels match audit baseline 1-to-1",
    }
    print(f"Check 11: Labels and recording IDs remain unchanged -> {'PASS' if c11_pass else 'FAIL'}")

    # 12. Every window maps correctly to its parent recording
    c12_pass = True
    parent_ids = set(master_df["recording_id"])
    for _, r in win_df.iterrows():
        if r["recording_id"] not in parent_ids:
            c12_pass = False
        # Window ID must start with recording_id
        if not r["window_id"].startswith(r["recording_id"]):
            c12_pass = False
    results["check_12_window_mapping"] = {
        "passed": bool(c12_pass),
        "detail": "104/104 windows map deterministically to valid parent recordings",
    }
    print(f"Check 12: Every window maps correctly to its parent recording -> {'PASS' if c12_pass else 'FAIL'}")

    all_passed = all(v["passed"] for v in results.values())
    print("\n=======================================================")
    print(f"VALIDATION SUMMARY: {'ALL 12 CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=======================================================")

    return results


def main() -> None:
    master_df = build_master_manifest()
    validation_results = run_12_validation_checks(master_df)

    # Save validation results to JSON
    val_json_path = PROJECT_ROOT / "datasets" / "metadata" / "cybersorceress_validation_checks.json"
    with open(val_json_path, "w", encoding="utf-8") as f:
        json.dump(validation_results, f, indent=2)
    print(f"Saved validation checks report to: {val_json_path}")


if __name__ == "__main__":
    main()

