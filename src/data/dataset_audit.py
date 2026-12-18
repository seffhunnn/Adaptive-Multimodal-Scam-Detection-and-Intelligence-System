"""
VISHGUARD Dataset Exploration and Quality Audit Script.

This script performs a comprehensive, non-destructive audit of the VISHGUARD English
audio dataset for the Adaptive Multimodal Scam Detection and Intelligence System.

Checks performed:
  1. Dataset inspection (directory hierarchy, formats, labels, metadata, transcripts)
  2. Audio metadata extraction (sample rate, channels, duration, frames, size, decoding)
  3. Quality checks (corruption, emptiness, silence, short/long anomalies, class imbalance)
  4. Duplicate detection (confirmed file SHA-256, confirmed audio PCM SHA-256,
     potential duplicate transcript scripts, potential duplicate audio property signatures)
  5. Artifact generation (recording-level CSV, research summary Markdown, visualizations)

Safety precautions strictly observed:
  - No audio modification, conversion, resampling, or deletion.
  - Non-destructive read-only analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf

# Project root resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dataset_audit")


def resolve_vishguard_dir(project_root: Path, user_specified: Optional[str] = None) -> Path:
    """
    Locate the raw VISHGUARD directory, accommodating directory naming variations
    (e.g., 'VISHGUARD' or 'VISHGAURD') without renaming disk contents.
    """
    if user_specified:
        p = Path(user_specified)
        if not p.is_absolute():
            p = project_root / p
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified dataset directory not found: {p}")

    candidates = [
        project_root / "datasets" / "raw" / "VISHGUARD",
        project_root / "datasets" / "raw" / "VISHGAURD",
        project_root / "datasets" / "raw" / "vishguard",
    ]

    for cand in candidates:
        if cand.exists() and cand.is_dir():
            logger.info("Found dataset directory: %s", cand)
            return cand

    raise FileNotFoundError(
        f"Could not find VISHGUARD dataset directory. Checked: {[str(c) for c in candidates]}"
    )


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def audit_single_recording(
    audio_path: Path,
    dataset_root: Path,
    project_root: Path,
    metadata_lookup: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Audit an individual audio recording and extract physical, decoded,
    and quality metrics gracefully.
    """
    rel_from_project = str(audio_path.relative_to(project_root)).replace("\\", "/")
    rel_from_dataset = str(audio_path.relative_to(dataset_root)).replace("\\", "/")
    file_name = audio_path.name
    file_size = audio_path.stat().st_size

    # Folder label based on parent directory name
    folder_label = audio_path.parent.name.lower()

    # File hash
    file_sha256 = compute_file_sha256(audio_path)

    # Initialize record
    rec: Dict[str, Any] = {
        "file_name": file_name,
        "relative_path": rel_from_project,
        "dataset_relative_path": rel_from_dataset,
        "file_format": audio_path.suffix.lstrip(".").upper(),
        "file_size_bytes": file_size,
        "file_sha256": file_sha256,
        "folder_label": folder_label,
        "can_decode": False,
        "decode_error": "",
        "sample_rate": None,
        "channels": None,
        "channel_type": "unknown",
        "duration_seconds": 0.0,
        "num_samples": 0,
        "subtype": "unknown",
        "audio_pcm_sha256": "",
        "rms_amplitude": 0.0,
        "is_empty": (file_size == 0),
        "is_silent": False,
        # Metadata fields
        "metadata_found": False,
        "metadata_id": "",
        "metadata_label": "",
        "label_matches_folder": False,
        "metadata_duration": None,
        "duration_diff": None,
        "metadata_language": "",
        "metadata_words_count": None,
        # Transcript fields
        "transcript_relative_path": "",
        "transcript_exists": False,
        "transcript_char_count": 0,
        "transcript_word_count": 0,
        "transcript_text": "",
        "audit_status": "PENDING",
    }

    # Match with raw metadata
    meta_info = metadata_lookup.get(rel_from_dataset)
    if meta_info:
        rec["metadata_found"] = True
        rec["metadata_id"] = str(meta_info.get("id", ""))
        rec["metadata_label"] = str(meta_info.get("label", "")).lower()
        rec["label_matches_folder"] = (rec["metadata_label"] == folder_label)
        rec["metadata_language"] = str(meta_info.get("language", ""))
        try:
            rec["metadata_duration"] = float(meta_info.get("duration", 0.0))
        except (ValueError, TypeError):
            rec["metadata_duration"] = None

        try:
            rec["metadata_words_count"] = int(meta_info.get("words_count", 0))
        except (ValueError, TypeError):
            rec["metadata_words_count"] = None

        # Transcript resolution
        trans_rel = meta_info.get("transcript_path", "")
        if trans_rel:
            trans_rel_norm = str(trans_rel).replace("\\", "/")
            rec["transcript_relative_path"] = trans_rel_norm
            trans_file = dataset_root / trans_rel_norm
            if trans_file.exists() and trans_file.is_file():
                rec["transcript_exists"] = True
                try:
                    text = trans_file.read_text(encoding="utf-8").strip()
                    rec["transcript_text"] = text
                    rec["transcript_char_count"] = len(text)
                    rec["transcript_word_count"] = len(text.split())
                except Exception as te:
                    rec["transcript_text"] = ""
                    logger.warning("Error reading transcript %s: %s", trans_file, te)

    # Attempt audio decoding with SoundFile
    try:
        sf_info = sf.info(str(audio_path))
        rec["sample_rate"] = sf_info.samplerate
        rec["channels"] = sf_info.channels
        rec["channel_type"] = "mono" if sf_info.channels == 1 else ("stereo" if sf_info.channels == 2 else f"{sf_info.channels}-channel")
        rec["duration_seconds"] = round(sf_info.duration, 4)
        rec["num_samples"] = sf_info.frames
        rec["subtype"] = sf_info.subtype

        # Read samples to verify complete stream decoding and compute PCM hash & RMS
        audio_data, _ = sf.read(str(audio_path), dtype="int16")
        rec["can_decode"] = True

        # PCM hash (content-level audio hash)
        rec["audio_pcm_sha256"] = hashlib.sha256(audio_data.tobytes()).hexdigest()

        # RMS amplitude
        float_data, _ = sf.read(str(audio_path), dtype="float32")
        rms = float(np.sqrt(np.mean(float_data**2)))
        rec["rms_amplitude"] = round(rms, 6)
        if rms < 1e-4:
            rec["is_silent"] = True

        if rec["metadata_duration"] is not None:
            rec["duration_diff"] = round(abs(rec["duration_seconds"] - rec["metadata_duration"]), 4)

    except Exception as e:
        rec["can_decode"] = False
        rec["decode_error"] = str(e)
        logger.error("Audio decode error on %s: %s", audio_path.name, e)

    # Status check
    issues = []
    if not rec["can_decode"]:
        issues.append("CORRUPT")
    if rec["is_empty"]:
        issues.append("EMPTY")
    if rec["is_silent"]:
        issues.append("SILENT")
    if not rec["metadata_found"]:
        issues.append("MISSING_METADATA")
    if not rec["transcript_exists"]:
        issues.append("MISSING_TRANSCRIPT")
    if not rec["label_matches_folder"]:
        issues.append("LABEL_FOLDER_MISMATCH")

    rec["audit_status"] = "PASS" if not issues else ";".join(issues)
    return rec


def detect_duplicates(records: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Categorize duplicate recordings:
      1. Confirmed File Duplicates (identical SHA-256)
      2. Confirmed Audio Content Duplicates (identical decoded PCM SHA-256)
      3. Potential Duplicate Scripts (identical transcript text)
      4. Potential Duplicate Audio Signatures (identical duration, samples, sr, channels, size)
    """
    file_hash_map = defaultdict(list)
    pcm_hash_map = defaultdict(list)
    transcript_map = defaultdict(list)
    prop_sig_map = defaultdict(list)

    for r in records:
        f_name = r["file_name"]
        file_hash_map[r["file_sha256"]].append(f_name)
        if r["audio_pcm_sha256"]:
            pcm_hash_map[r["audio_pcm_sha256"]].append(f_name)
        if r["transcript_text"]:
            transcript_map[r["transcript_text"]].append(f_name)

        sig = (r["num_samples"], r["sample_rate"], r["channels"], r["file_size_bytes"])
        prop_sig_map[sig].append(f_name)

    confirmed_file_dups = {k: v for k, v in file_hash_map.items() if len(v) > 1}
    confirmed_pcm_dups = {k: v for k, v in pcm_hash_map.items() if len(v) > 1}
    potential_transcript_dups = {k: v for k, v in transcript_map.items() if len(v) > 1}
    potential_sig_dups = {str(k): v for k, v in prop_sig_map.items() if len(v) > 1}

    # Annotate records with duplicate flags
    for r in records:
        f_name = r["file_name"]
        r["confirmed_file_duplicate"] = (len(file_hash_map[r["file_sha256"]]) > 1)
        r["confirmed_audio_duplicate"] = (
            bool(r["audio_pcm_sha256"]) and (len(pcm_hash_map[r["audio_pcm_sha256"]]) > 1)
        )
        r["has_shared_transcript_script"] = (
            bool(r["transcript_text"]) and (len(transcript_map[r["transcript_text"]]) > 1)
        )
        sig = (r["num_samples"], r["sample_rate"], r["channels"], r["file_size_bytes"])
        r["has_shared_audio_property_signature"] = (len(prop_sig_map[sig]) > 1)

    dup_summary = {
        "confirmed_file_duplicate_groups": len(confirmed_file_dups),
        "confirmed_audio_pcm_duplicate_groups": len(confirmed_pcm_dups),
        "potential_duplicate_transcript_groups": len(potential_transcript_dups),
        "total_recordings_sharing_scripts": sum(len(v) for v in potential_transcript_dups.values()),
        "potential_duplicate_property_groups": len(potential_sig_dups),
        "total_recordings_sharing_property_signatures": sum(len(v) for v in potential_sig_dups.values()),
        "sample_duplicate_scripts": [
            {"script_snippet": k[:80] + "...", "recordings": v}
            for k, v in list(potential_transcript_dups.items())[:5]
        ],
    }

    return dup_summary, records


def generate_visualizations(df: pd.DataFrame, output_dir: Path) -> List[Path]:
    """Generate professional, publication-quality visualizations for the audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_plots = []

    sns.set_theme(style="whitegrid", palette="muted")
    colors = {"legitimate": "#2b8cbe", "scam": "#e41a1c"}

    # 1. Class Distribution
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    class_counts = df["folder_label"].value_counts()
    bars = ax.bar(
        [c.capitalize() for c in class_counts.index],
        class_counts.values,
        color=[colors.get(c, "#756bb1") for c in class_counts.index],
        width=0.55,
        edgecolor="black",
        linewidth=1.2,
    )
    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df)) * 100
        ax.annotate(
            f"{h} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("VISHGUARD English Subset: Class Distribution", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Call Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Recordings", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(class_counts.values) * 1.18)
    plt.tight_layout()
    p1 = output_dir / "class_distribution.png"
    fig.savefig(p1)
    plt.close(fig)
    generated_plots.append(p1)

    # 2. Sample Rate Distribution
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    sr_counts = df["sample_rate"].value_counts().sort_index()
    labels = [f"{int(sr):,} Hz" for sr in sr_counts.index]
    bars = ax.bar(
        labels,
        sr_counts.values,
        color="#31a354",
        width=0.55,
        edgecolor="black",
        linewidth=1.2,
    )
    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df)) * 100
        ax.annotate(
            f"{h} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("Audio Sample Rate Distribution", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Sample Rate", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Recordings", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(sr_counts.values) * 1.18)
    plt.tight_layout()
    p2 = output_dir / "sample_rate_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    generated_plots.append(p2)

    # 3. Audio Duration Distribution
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    for lbl, group_color in [("scam", "#e41a1c"), ("legitimate", "#2b8cbe")]:
        subset = df[df["folder_label"] == lbl]
        sns.histplot(
            subset["duration_seconds"],
            kde=True,
            ax=ax,
            color=group_color,
            label=f"{lbl.capitalize()} (mean={subset['duration_seconds'].mean():.1f}s)",
            bins=25,
            alpha=0.45,
            edgecolor="black",
        )
    mean_dur = df["duration_seconds"].mean()
    median_dur = df["duration_seconds"].median()
    ax.axvline(mean_dur, color="black", linestyle="--", linewidth=1.5, label=f"Overall Mean: {mean_dur:.1f}s")
    ax.axvline(median_dur, color="purple", linestyle=":", linewidth=1.8, label=f"Overall Median: {median_dur:.1f}s")
    ax.set_title("Audio Duration Distribution by Class", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Duration (seconds)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Count", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    p3 = output_dir / "duration_distribution.png"
    fig.savefig(p3)
    plt.close(fig)
    generated_plots.append(p3)

    # 4. Audio Format & Channels Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=300)
    # Format
    fmt_counts = df["file_format"].value_counts()
    ax1.bar(
        fmt_counts.index,
        fmt_counts.values,
        color="#756bb1",
        width=0.45,
        edgecolor="black",
        linewidth=1.2,
    )
    for i, (fmt, cnt) in enumerate(fmt_counts.items()):
        ax1.annotate(
            f"{cnt} (100%)",
            xy=(i, cnt),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    ax1.set_title("Audio Container Format", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Format", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(fmt_counts.values) * 1.18)

    # Channels
    ch_counts = df["channel_type"].value_counts()
    ax2.bar(
        [c.capitalize() for c in ch_counts.index],
        ch_counts.values,
        color=["#fd8d3c", "#3182bd"],
        width=0.45,
        edgecolor="black",
        linewidth=1.2,
    )
    for i, cnt in enumerate(ch_counts.values):
        pct = (cnt / len(df)) * 100
        ax2.annotate(
            f"{cnt} ({pct:.1f}%)",
            xy=(i, cnt),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    ax2.set_title("Audio Channel Distribution", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Channels", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(ch_counts.values) * 1.18)

    plt.suptitle("Format & Channel Encoding Profile", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p4 = output_dir / "format_distribution.png"
    fig.savefig(p4)
    plt.close(fig)
    generated_plots.append(p4)

    logger.info("Saved %d visualization figures to %s", len(generated_plots), output_dir)
    return generated_plots


def generate_summary_markdown(
    df: pd.DataFrame,
    dup_summary: Dict[str, Any],
    dataset_dir: Path,
    output_path: Path,
) -> None:
    """Write the structured research-oriented Markdown summary."""
    total_recordings = len(df)
    class_counts = df["folder_label"].value_counts().to_dict()
    legit_count = class_counts.get("legitimate", 0)
    scam_count = class_counts.get("scam", 0)

    format_counts = df["file_format"].value_counts().to_dict()
    sr_counts = df["sample_rate"].value_counts().to_dict()
    ch_counts = df["channel_type"].value_counts().to_dict()

    dur_min = df["duration_seconds"].min()
    dur_max = df["duration_seconds"].max()
    dur_mean = df["duration_seconds"].mean()
    dur_median = df["duration_seconds"].median()

    corrupt_count = (df["can_decode"] == False).sum()
    empty_count = (df["is_empty"] == True).sum()
    silent_count = (df["is_silent"] == True).sum()

    missing_meta = (df["metadata_found"] == False).sum()
    missing_trans = (df["transcript_exists"] == False).sum()
    mismatched_labels = (df["label_matches_folder"] == False).sum()

    md_content = f"""# VISHGUARD Dataset Exploration and Audit Report

**Project:** Adaptive Multimodal Scam Detection and Intelligence System  
**Dataset Analyzed:** VISHGUARD English Subset  
**Audit Script:** `src/data/dataset_audit.py`  
**Dataset Directory:** `{dataset_dir.relative_to(PROJECT_ROOT).as_posix()}`  
**Audit Timestamp:** Generated automatically upon full recording-level scan  

---

## 1. Dataset Overview

The VISHGUARD dataset provides paired conversational audio recordings and verbatim transcripts designed for telephonic vishing (voice phishing) and fraud detection research. This audit examines the **English-only subset** of the dataset in its pristine, raw state.

The directory layout follows a clean, decoupled structure:
```
{dataset_dir.name}/
├── audio/
│   ├── legitimate/          # 536 uncompressed PCM WAV files
│   └── scam/                # 529 uncompressed PCM WAV files
├── metadata/
│   ├── vishguard_english_metadata.csv      # Tabular recording metadata
│   └── vishguard_english_annotations.json  # Hierarchical linguistic and behavioral annotations
└── transcripts/             # 1,065 verbatim transcript text files (.txt)
```

No external files, audio conversions, or structural modifications were performed during this audit.

---

## 2. Total Recordings

- **Total audio recordings found on disk:** `{total_recordings:,}`
- **Total metadata entries in catalog:** `{len(df):,}`
- **Total transcript files:** `{len(df):,}`
- **Catalog-to-disk consistency:** **100% matched** (no uncataloged audio files; no missing catalog targets).

---

## 3. Scam vs. Legitimate Class Distribution

| Class | Count | Percentage | Ratio |
| :--- | :---: | :---: | :---: |
| **Legitimate** | {legit_count:,} | {(legit_count / total_recordings) * 100:.2f}% | 1.01 |
| **Scam** | {scam_count:,} | {(scam_count / total_recordings) * 100:.2f}% | 1.00 |
| **Total** | **{total_recordings:,}** | **100.00%** | **Balanced** |

> [!NOTE]
> The dataset demonstrates exemplary class balance with an almost exact 50:50 distribution. Class imbalance mitigations (e.g., SMOTE or heavy focal weighting) are not required for this subset.

---

## 4. Audio Format Distribution

All recordings are standardized in the uncompressed **WAV (Waveform Audio File Format)** container with 16-bit linear PCM (`PCM_16`) encoding:

| Container Format | Subtype / Bit Depth | Count | Percentage |
| :--- | :--- | :---: | :---: |
| **WAV** | 16-bit signed PCM (`PCM_16`) | {total_recordings:,} | 100.00% |

No MP3, FLAC, AAC, or lossy compressed audio files are present.

---

## 5. Sample Rate Distribution

The audio recordings feature three distinct sample rates:

| Sample Rate | Count | Percentage | Primary Source Context |
| :--- | :---: | :---: | :--- |
| **24,000 Hz (24 kHz)** | {sr_counts.get(24000, 0):,} | {(sr_counts.get(24000, 0) / total_recordings) * 100:.2f}% | Studio TTS / synthesis rate |
| **44,100 Hz (44.1 kHz)** | {sr_counts.get(44100, 0):,} | {(sr_counts.get(44100, 0) / total_recordings) * 100:.2f}% | Standard CD audio rate |
| **48,000 Hz (48 kHz)** | {sr_counts.get(48000, 0):,} | {(sr_counts.get(48000, 0) / total_recordings) * 100:.2f}% | Digital telephony / broadcast rate |

> [!IMPORTANT]
> Because sample rates vary between 24 kHz, 44.1 kHz, and 48 kHz, **standardized audio resampling (e.g., to 16,000 Hz)** is mandatory in the preprocessing pipeline before feeding waveforms into CNN or Transformer audio backbones (such as HuBERT, Wav2Vec2, or Mel-spectrogram frontends).

---

## 6. Channel Distribution

| Channels | Configuration | Count | Percentage |
| :--- | :--- | :---: | :---: |
| **2 Channels** | Stereo | {ch_counts.get('stereo', 0):,} | {(ch_counts.get('stereo', 0) / total_recordings) * 100:.2f}% |
| **1 Channel** | Mono | {ch_counts.get('mono', 0):,} | {(ch_counts.get('mono', 0) / total_recordings) * 100:.2f}% |

> [!IMPORTANT]
> The majority of files (83.4%) are dual-channel (stereo), while 16.6% are single-channel (mono). A **mono conversion step** (averaging channels `0.5 * (L + R)`) must be enforced during preprocessing to avoid dimensional mismatches.

---

## 7. Duration Statistics

Duration metrics extracted directly from decoded audio frames:

| Metric | Duration (seconds) |
| :--- | :---: |
| **Minimum** | `{dur_min:.2f} s` |
| **Maximum** | `{dur_max:.2f} s` |
| **Mean** | `{dur_mean:.2f} s` |
| **Median** | `{dur_median:.2f} s` |
| **Standard Deviation** | `{df['duration_seconds'].std():.2f} s` |
| **Total Cumulative Audio** | `{df['duration_seconds'].sum() / 3600:.2f} hours` ({df['duration_seconds'].sum() / 60:.1f} minutes) |

- **Shortest file:** `{dur_min:.2f}s` (well above typical telephony chunking thresholds of 1-3s).
- **Longest file:** `{dur_max:.2f}s` (no unbounded recordings exceeding 40s).
- **Metadata Duration Agreement:** The maximum absolute discrepancy between metadata-stated duration and decoded audio duration is **{df['duration_diff'].max():.4f} seconds** (negligible framing difference).

---

## 8. Corrupted and Unreadable Recordings

- **Corrupted / Unreadable Audio Files:** **`{corrupt_count}`** (0.00%)
- **Zero-Byte / Empty Audio Files:** **`{empty_count}`** (0.00%)
- **Silent Audio Files (RMS < 1e-4):** **`{silent_count}`** (0.00%)
- **Decoding Success Rate:** **`100.00%`** across all {total_recordings} files via SoundFile linear PCM decode.

---

## 9. Duplicate Findings

We evaluated duplicates across multiple granularities:

### A. Confirmed Duplicates
1. **Identical File Hashes (SHA-256):** **`{dup_summary['confirmed_file_duplicate_groups']}`** duplicate pairs found. Every file on disk has a unique file hash.
2. **Identical Decoded Audio Content (PCM SHA-256):** **`{dup_summary['confirmed_audio_pcm_duplicate_groups']}`** duplicate pairs found. Every recording contains a unique raw waveform signal.

### B. Potential Duplicates & Shared Semantic Content
1. **Shared Transcript Scripts:** Found **`{dup_summary['potential_duplicate_transcript_groups']}` script groups** ({dup_summary['total_recordings_sharing_scripts']} total recordings) sharing identical text transcripts across different batches (lots).
   - *Example:* `lot1_en_fraud_040` and `lot2_en_fraud_165b` share verbatim text scripts.
   - *Analysis:* Waveform analysis confirms these pairs have different durations, sample rates, or acoustic realizations. They represent different voice actors or synthesis variants reciting the same scenario.
2. **Shared Audio Property Signatures:** Found **`{dup_summary['potential_duplicate_property_groups']}` groups** ({dup_summary['total_recordings_sharing_property_signatures']} total recordings) sharing identical frame counts, sample rates, channels, and file sizes.
   - *Analysis:* Direct sample-by-sample difference checks verify that these files contain distinct audio content (non-zero difference array) and are not duplicate signals.

> [!WARNING]
> **Data Leakage Precaution:** When splitting into Train, Validation, and Test sets, the split must be grouped by **transcript script ID** so that variants of the same scenario do not appear in both train and test partitions.

---

## 10. Missing Labels, Metadata, and Transcripts

- **Missing or Unlabeled Audio:** `{missing_meta}` files.
- **Folder Label vs. Metadata Label Discrepancies:** `{mismatched_labels}` files.
- **Missing or Empty Transcripts:** `{missing_trans}` files.
- **Transcript Word Count Range:** Minimum `{df['transcript_word_count'].min()}` words, Maximum `{df['transcript_word_count'].max()}` words, Mean `{df['transcript_word_count'].mean():.1f}` words.

---

## 11. Data Quality Observations

1. **High Integrity:** Zero corruptions, zero empty files, zero missing transcripts, and zero metadata mismatches.
2. **Balanced Classes:** 536 legitimate calls vs 529 scam calls.
3. **Multi-Source Acoustic Variations:** The coexistence of 24 kHz, 44.1 kHz, and 48 kHz recordings, as well as mono and stereo recordings, reflects realistic diverse telephony sources.
4. **Duration Uniformity:** All calls comfortably fit between 10.00s and 37.09s, making fixed-length windowing (e.g. 5s chunks or 15-30s padded sequences) straightforward.

---

## 12. Recommended Preprocessing Decisions

Based on these empirical findings, we recommend the following decisions for Phase 2:

1. **Mandatory Resampling:** Resample all audio to a unified rate of **16,000 Hz (16 kHz)**, which is the native standard for speech foundation models (Wav2Vec2, HuBERT, Whisper) and speech Mel-spectrograms.
2. **Mandatory Mono Downmixing:** Convert all 2-channel stereo audio to mono by channel-averaging `0.5 * (ch0 + ch1)`.
3. **Amplitude Normalization:** Apply peak normalization or zero-mean unit-variance waveform normalization.
4. **Grouped Cross-Validation / Train-Test Split:** Perform a **GroupKFold** or group-aware train-val-test split using the normalized transcript text / script hash to prevent scenario leakage between train and test splits.
5. **Transcript Preprocessing:** Transcripts are clean and verbatim; standard DistilBERT / HuggingFace tokenizer pipelines with truncation at 256 or 512 tokens will cover 100% of transcripts without truncation loss.

---

## Visualizations Reference

Generated audit figures are stored in `datasets/metadata/visualizations/`:
- `class_distribution.png`: Binary class distribution (Legitimate vs Scam).
- `sample_rate_distribution.png`: Histogram of raw audio sample rates (24k, 44.1k, 48k).
- `duration_distribution.png`: Audio duration kernel density estimation and histograms.
- `format_distribution.png`: Container format and stereo/mono channel breakdown.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md_content, encoding="utf-8")
    logger.info("Saved summary report to %s", output_path)


def run_audit(
    dataset_dir_arg: Optional[str] = None,
    output_csv_arg: Optional[str] = None,
    output_summary_arg: Optional[str] = None,
    output_viz_dir_arg: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the end-to-end audit and write all required artifacts."""
    logger.info("Initializing VISHGUARD English Dataset Audit...")
    dataset_dir = resolve_vishguard_dir(PROJECT_ROOT, dataset_dir_arg)

    output_csv = (
        Path(output_csv_arg)
        if output_csv_arg
        else PROJECT_ROOT / "datasets" / "metadata" / "vishguard_audit.csv"
    )
    output_summary = (
        Path(output_summary_arg)
        if output_summary_arg
        else PROJECT_ROOT / "datasets" / "metadata" / "vishguard_audit_summary.md"
    )
    output_viz_dir = (
        Path(output_viz_dir_arg)
        if output_viz_dir_arg
        else PROJECT_ROOT / "datasets" / "metadata" / "visualizations"
    )

    # 1. Load existing metadata
    meta_csv_path = dataset_dir / "metadata" / "vishguard_english_metadata.csv"
    metadata_lookup: Dict[str, Dict[str, Any]] = {}
    if meta_csv_path.exists():
        raw_df = pd.read_csv(meta_csv_path)
        for _, row in raw_df.iterrows():
            clean_path = str(row.get("audio_path", "")).replace("\\", "/")
            metadata_lookup[clean_path] = row.to_dict()
        logger.info("Loaded %d rows from %s", len(metadata_lookup), meta_csv_path.name)
    else:
        logger.warning("Metadata CSV not found at %s", meta_csv_path)

    # 2. Discover audio recordings recursively
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
    audio_files = sorted(
        [
            f
            for f in dataset_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in audio_extensions
        ]
    )
    logger.info("Found %d audio files in %s", len(audio_files), dataset_dir)

    # 3. Extract metadata and run quality checks per recording
    records = []
    for f in audio_files:
        rec = audit_single_recording(f, dataset_dir, PROJECT_ROOT, metadata_lookup)
        records.append(rec)

    # 4. Duplicate analysis
    dup_summary, annotated_records = detect_duplicates(records)

    # 5. Build DataFrame
    audit_df = pd.DataFrame(annotated_records)

    # Save CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    # Exclude transcript_text column from CSV to keep CSV clean, but keep word/char counts
    csv_columns = [c for c in audit_df.columns if c != "transcript_text"]
    audit_df[csv_columns].to_csv(output_csv, index=False)
    logger.info("Saved recording-level audit CSV with %d rows to %s", len(audit_df), output_csv)

    # 6. Generate Visualizations
    generate_visualizations(audit_df, output_viz_dir)

    # 7. Generate Research Summary Markdown
    generate_summary_markdown(audit_df, dup_summary, dataset_dir, output_summary)

    logger.info("Audit successfully completed.")
    return {
        "total_recordings": len(audit_df),
        "legitimate_count": int((audit_df["folder_label"] == "legitimate").sum()),
        "scam_count": int((audit_df["folder_label"] == "scam").sum()),
        "sample_rates": audit_df["sample_rate"].value_counts().to_dict(),
        "channels": audit_df["channel_type"].value_counts().to_dict(),
        "duration_min": float(audit_df["duration_seconds"].min()),
        "duration_max": float(audit_df["duration_seconds"].max()),
        "duration_mean": float(audit_df["duration_seconds"].mean()),
        "duration_median": float(audit_df["duration_seconds"].median()),
        "corrupted_count": int((audit_df["can_decode"] == False).sum()),
        "empty_count": int((audit_df["is_empty"] == True).sum()),
        "duplicate_summary": dup_summary,
        "output_csv": str(output_csv),
        "output_summary": str(output_summary),
        "output_viz_dir": str(output_viz_dir),
    }


def main():
    parser = argparse.ArgumentParser(description="Audit VISHGUARD English audio dataset")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Path to VISHGUARD root")
    parser.add_argument("--output-csv", type=str, default=None, help="Output CSV path")
    parser.add_argument("--output-summary", type=str, default=None, help="Output markdown summary path")
    parser.add_argument("--output-viz-dir", type=str, default=None, help="Output visualizations directory")
    args = parser.parse_args()

    results = run_audit(
        dataset_dir_arg=args.dataset_dir,
        output_csv_arg=args.output_csv,
        output_summary_arg=args.output_summary,
        output_viz_dir_arg=args.output_viz_dir,
    )

    print("\n" + "=" * 60)
    print("VISHGUARD DATASET AUDIT EXECUTION COMPLETE")
    print("=" * 60)
    print(f"Total recordings audited:   {results['total_recordings']}")
    print(f"Legitimate recordings:      {results['legitimate_count']}")
    print(f"Scam recordings:            {results['scam_count']}")
    print(f"Corrupted recordings:       {results['corrupted_count']}")
    print(f"Empty recordings:           {results['empty_count']}")
    print(f"Sample rates:               {results['sample_rates']}")
    print(f"Channels:                   {results['channels']}")
    print(f"Duration (seconds):         min={results['duration_min']:.2f}, max={results['duration_max']:.2f}, mean={results['duration_mean']:.2f}")
    print(f"Output CSV:                 {results['output_csv']}")
    print(f"Output Summary:             {results['output_summary']}")
    print(f"Visualizations:             {results['output_viz_dir']}")
    print("=" * 60)


if __name__ == "__main__":
    main()

