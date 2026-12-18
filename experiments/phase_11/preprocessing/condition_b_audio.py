"""
Condition B Audio Preprocessing Pipeline.
Implements PyAV multi-format decoding, float32 mono downmixing,
16 kHz sinc resampling, 8th-order Butterworth 3.8 kHz low-pass filtering,
and standardized 128-bin Log-Mel spectrogram extraction.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import av
import numpy as np
import scipy.signal
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio.transforms as T

from experiments.phase_11.configs.pipeline_config import (
    AUDIO_F_MAX,
    AUDIO_F_MIN,
    AUDIO_HOP_LENGTH,
    AUDIO_N_FFT,
    AUDIO_N_MELS,
    AUDIO_PAD_VALUE,
    AUDIO_SAMPLE_RATE,
    AUDIO_TARGET_TIME_FRAMES,
    AUDIO_TOP_DB,
    AUDIO_WIN_LENGTH,
    AUDIO_WINDOW_SAMPLES,
    BUTTERWORTH_NORMALIZED_CUTOFF,
    BUTTERWORTH_ORDER,
    MEL_STOPBAND_BIN_START,
    SUPPORTED_AUDIO_EXTENSIONS,
)

logger = logging.getLogger("phase11_condition_b_audio")


class ConditionBAudioPreprocessor:
    """
    Standardized Audio Preprocessing Pipeline enforcing Condition B Bandwidth Limits.
    Standardizes all audio to:
      1. 16 kHz Mono float32 [-1.0, 1.0].
      2. 8th-order Butterworth Low-Pass Filtered (fc = 3.8 kHz, zero-phase SOS).
      3. 128-bin Log-Mel Spectrogram with shape [1, 128, 2320].
    """

    def __init__(
        self,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        n_fft: int = AUDIO_N_FFT,
        win_length: int = AUDIO_WIN_LENGTH,
        hop_length: int = AUDIO_HOP_LENGTH,
        n_mels: int = AUDIO_N_MELS,
        f_min: float = AUDIO_F_MIN,
        f_max: float = AUDIO_F_MAX,
        top_db: float = AUDIO_TOP_DB,
        target_frames: int = AUDIO_TARGET_TIME_FRAMES,
        pad_value: float = AUDIO_PAD_VALUE,
        filter_order: int = BUTTERWORTH_ORDER,
        filter_cutoff_norm: float = BUTTERWORTH_NORMALIZED_CUTOFF,
        apply_lowpass: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.target_frames = target_frames
        self.pad_value = pad_value
        self.apply_lowpass = apply_lowpass

        # 8th-order Butterworth low-pass filter in Second-Order Sections (SOS)
        self.sos = scipy.signal.butter(
            N=filter_order,
            Wn=filter_cutoff_norm,
            btype="low",
            output="sos",
        )

        # Mel Spectrogram and Log-DB transforms
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,
        )
        self.amp_to_db = T.AmplitudeToDB(stype="power", top_db=top_db)

    def decode_and_resample(
        self,
        audio_source: Union[str, Path, bytes, io.BytesIO, np.ndarray],
        file_ext: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Decode audio from file path, bytes, or numpy array, downmix to mono, and resample to 16 kHz float32.
        
        Returns:
            mono_16k: 1D numpy array of float32 values in [-1.0, 1.0].
            duration_sec: duration of the audio in seconds.
        """
        # Fast path if audio_source is already a numpy waveform
        if isinstance(audio_source, np.ndarray):
            if audio_source.ndim == 2:
                mono = np.mean(audio_source, axis=1)
            elif audio_source.ndim == 1:
                mono = audio_source
            else:
                raise ValueError(f"Unsupported numpy audio dimension: {audio_source.ndim}")
            
            mono_16k = mono.astype(np.float32)
            duration_sec = len(mono_16k) / self.sample_rate
            return mono_16k, duration_sec

        mono_16k: Optional[np.ndarray] = None
        duration_sec: float = 0.0

        # Strategy 1: Attempt SoundFile decode (fast, bit-exact for uncompressed / lossless formats)
        sf_error: Optional[Exception] = None
        try:
            if isinstance(audio_source, (str, Path)):
                file_path = Path(audio_source)
                if not file_path.exists():
                    raise FileNotFoundError(f"Audio file not found: {file_path}")
                data, orig_sr = sf.read(str(file_path), dtype="float32", always_2d=False)
            else:
                buf = io.BytesIO(audio_source) if isinstance(audio_source, bytes) else audio_source
                buf.seek(0)
                data, orig_sr = sf.read(buf, dtype="float32", always_2d=False)

            if len(data) == 0:
                raise ValueError("Decoded 0 audio samples.")

            # Downmix across channels if multi-channel
            if data.ndim == 2:
                mono = np.mean(data, axis=1)
            elif data.ndim == 1:
                mono = data
            else:
                raise ValueError(f"Unsupported audio dimensionality: {data.ndim}")

            duration_sec = len(mono) / orig_sr

            # Band-limited sinc resampling to target rate (16 kHz)
            if orig_sr != self.sample_rate:
                mono_16k = soxr.resample(mono, orig_sr, self.sample_rate, quality="soxr_vhq")
            else:
                mono_16k = mono

        except Exception as e:
            sf_error = e

        # Strategy 2: Fall back to PyAV container decode (handles AAC, 3GP, MP3, M4A, Opus, etc.)
        if mono_16k is None:
            try:
                if isinstance(audio_source, (str, Path)):
                    container = av.open(str(audio_source))
                else:
                    buf = io.BytesIO(audio_source) if isinstance(audio_source, bytes) else audio_source
                    buf.seek(0)
                    container = av.open(buf)

                if len(container.streams.audio) == 0:
                    raise ValueError("No audio streams found in container.")

                stream = container.streams.audio[0]
                orig_sr = stream.sample_rate or self.sample_rate

                resampler = av.AudioResampler(format="fltp", layout="mono", rate=self.sample_rate)
                chunks: List[np.ndarray] = []

                for frame in container.decode(stream):
                    for rframe in resampler.resample(frame):
                        chunks.append(rframe.to_ndarray())

                for rframe in resampler.resample(None):
                    chunks.append(rframe.to_ndarray())

                if len(chunks) == 0:
                    raise ValueError("PyAV yielded 0 audio frames.")

                # Concat along samples dimension [1, N_samples] -> 1D [N_samples]
                mono_16k = np.concatenate(chunks, axis=1).squeeze(0)
                duration_sec = len(mono_16k) / self.sample_rate

            except Exception as av_error:
                raise ValueError(
                    f"Failed to decode audio. Soundfile error: {sf_error}. PyAV error: {av_error}"
                )

        if mono_16k is None or len(mono_16k) == 0:
            raise ValueError("Decoded audio signal is empty (0 samples).")

        # Sanity check: finite values
        if not np.all(np.isfinite(mono_16k)):
            raise ValueError("Audio signal contains non-finite values (NaN or Inf).")

        # Clip peak overflow to [-1.0, 1.0]
        peak = np.max(np.abs(mono_16k))
        if peak > 1.0:
            mono_16k = np.clip(mono_16k, -1.0, 1.0)

        return mono_16k.astype(np.float32), duration_sec

    def apply_butterworth_filter(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply 8th-order Butterworth low-pass filter (fc = 3.8 kHz) using zero-phase sosfiltfilt.
        """
        if not self.apply_lowpass:
            return audio

        # sosfiltfilt requires minimum length of padlen (default 3 * (2 * n_sections + 1))
        min_len = 3 * (2 * self.sos.shape[0] + 1)
        if len(audio) < min_len:
            # Pad temporarily if signal is unusually short
            pad_needed = min_len - len(audio)
            padded = np.pad(audio, (0, pad_needed), mode="constant")
            filtered = scipy.signal.sosfiltfilt(self.sos, padded)
            return filtered[:len(audio)].astype(np.float32)

        filtered = scipy.signal.sosfiltfilt(self.sos, audio)
        return filtered.astype(np.float32)

    def extract_mel_spectrogram(
        self,
        audio: np.ndarray,
    ) -> Tuple[torch.Tensor, int, bool]:
        """
        Extract standardized Log-Mel Spectrogram tensor of shape [1, 128, 2320].
        
        Returns:
            mel_tensor: torch.Tensor [1, 128, 2320]
            unpadded_frames: number of active speech frames before padding
            is_padded: boolean indicating whether padding was applied
        """
        # Truncate to maximum window length if longer
        if len(audio) > AUDIO_WINDOW_SAMPLES:
            slice_audio = audio[:AUDIO_WINDOW_SAMPLES]
        else:
            slice_audio = audio

        is_padded = len(slice_audio) < AUDIO_WINDOW_SAMPLES
        tensor_waveform = torch.from_numpy(slice_audio).float().unsqueeze(0)  # [1, samples]

        with torch.no_grad():
            raw_mel = self.mel_transform(tensor_waveform)
            log_mel = self.amp_to_db(raw_mel)  # [1, 128, frames]
            raw_frames = log_mel.shape[-1]
            unpadded_frames = min(raw_frames, self.target_frames)

            if raw_frames < self.target_frames:
                pad_amt = self.target_frames - raw_frames
                padded_mel = F.pad(log_mel, (0, pad_amt), mode="constant", value=self.pad_value)
            else:
                padded_mel = log_mel[:, :, :self.target_frames]

        return padded_mel, unpadded_frames, is_padded

    def process(
        self,
        audio_source: Union[str, Path, bytes, io.BytesIO],
        file_ext: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Complete Condition B pipeline for a single audio input.
        Returns:
            Dict containing:
              - 'mel_spectrogram': torch.Tensor [1, 128, 2320]
              - 'unpadded_frames': int
              - 'is_padded': bool
              - 'duration_sec': float
              - 'waveform_16k': np.ndarray
        """
        mono_16k, duration_sec = self.decode_and_resample(audio_source, file_ext)
        filtered_16k = self.apply_butterworth_filter(mono_16k)
        mel_tensor, unpadded_frames, is_padded = self.extract_mel_spectrogram(filtered_16k)

        return {
            "mel_spectrogram": mel_tensor,
            "unpadded_frames": unpadded_frames,
            "is_padded": is_padded,
            "duration_sec": duration_sec,
            "waveform_16k": filtered_16k,
        }

    def measure_filter_attenuation(
        self,
        test_audio: np.ndarray,
    ) -> Dict[str, float]:
        """
        Diagnostic measurement: verifies frequency-domain attenuation of the filter.
        Compares unfiltered vs. filtered stopband energy across both:
          - Bins 96 to 127 (> 3,800 Hz, transition-edge stopband)
          - Bins 98 to 127 (> 4,000 Hz, deep stopband)
        """
        filtered = self.apply_butterworth_filter(test_audio)

        tensor_unfilt = torch.from_numpy(test_audio).float().unsqueeze(0)
        tensor_filt = torch.from_numpy(filtered).float().unsqueeze(0)

        with torch.no_grad():
            mel_unfilt = self.mel_transform(tensor_unfilt).squeeze(0)  # [128, frames]
            mel_filt = self.mel_transform(tensor_filt).squeeze(0)      # [128, frames]

        # Stopband: Bins 96 to 127 (> 3,800 Hz)
        unfilt_96 = mel_unfilt[96:, :].sum().item()
        filt_96 = mel_filt[96:, :].sum().item()
        attenuation_96_db = (
            10.0 * np.log10(unfilt_96 / filt_96) if (filt_96 > 0 and unfilt_96 > 0) else 100.0
        )

        # Deep Stopband: Bins 98 to 127 (> 4,000 Hz)
        unfilt_98 = mel_unfilt[98:, :].sum().item()
        filt_98 = mel_filt[98:, :].sum().item()
        attenuation_98_db = (
            10.0 * np.log10(unfilt_98 / filt_98) if (filt_98 > 0 and unfilt_98 > 0) else 100.0
        )

        # Passband: Bins 0 to 93 (< 3,765.6 Hz)
        unfilt_passband_power = mel_unfilt[:94, :].sum().item()
        filt_passband_power = mel_filt[:94, :].sum().item()
        passband_retention_ratio = (
            (filt_passband_power / unfilt_passband_power) if unfilt_passband_power > 0 else 1.0
        )

        return {
            "stopband_attenuation_db": float(attenuation_96_db),
            "deep_stopband_attenuation_db": float(attenuation_98_db),
            "passband_retention_ratio": float(passband_retention_ratio),
            "unfiltered_stopband_power": float(unfilt_96),
            "filtered_stopband_power": float(filt_96),
        }
