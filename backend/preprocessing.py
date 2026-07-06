"""
Audio preprocessing pipeline for AVDCS inference.

This mirrors, step for step, the pipeline used during training in the
export notebook (load -> resample -> RMS-normalize -> pad/trim ->
log-mel spectrogram -> z-score normalize). Any drift from this pipeline
will silently degrade model accuracy, so keep it in lockstep with the
training notebook if that ever changes.
"""

from __future__ import annotations

import numpy as np
import librosa


def load_audio(filepath: str):
    """Load an audio file as mono, keeping its native sample rate."""
    y, sr = librosa.load(filepath, sr=None, mono=True)
    return y, sr


def resample_audio(y: np.ndarray, native_sr: int, target_sr: int) -> np.ndarray:
    """Resample waveform to target sample rate if needed."""
    if native_sr != target_sr:
        y = librosa.resample(y, orig_sr=native_sr, target_sr=target_sr)
    return y


def rms_normalize(y: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Normalize loudness so all clips have a similar volume level."""
    rms = np.sqrt(np.mean(y ** 2))
    if rms > 1e-8:  # avoid divide-by-zero on silent clips
        y = y * (target_rms / rms)
    return y


def pad_or_trim(y: np.ndarray, target_samples: int) -> np.ndarray:
    """Force waveform to exact length - pad with zeros or cut."""
    if len(y) < target_samples:
        pad_amount = target_samples - len(y)
        y = np.pad(y, (0, pad_amount), mode="constant")
    else:
        y = y[:target_samples]
    return y


def compute_log_mel(
    y: np.ndarray, sr: int, n_mels: int, n_fft: int, hop_length: int
) -> np.ndarray:
    """Convert waveform into a log-mel spectrogram - the 'image' the model sees."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel


def preprocess_file(filepath: str, config: dict) -> np.ndarray:
    """
    Full pipeline: filepath -> model-ready, normalized spectrogram.

    Always applies the saved norm_mean / norm_std from config.json,
    since this is the inference-time path (equivalent to
    apply_norm_stats=True in the training notebook).

    Returns an array of shape (n_mels, spec_time_frames), NOT yet
    expanded with the channel / batch dimensions.
    """
    sample_rate = config["sample_rate"]
    target_samples = config["target_samples"]
    n_mels = config["n_mels"]
    n_fft = config["n_fft"]
    hop_length = config["hop_length"]
    norm_mean = config["norm_mean"]
    norm_std = config["norm_std"]

    y, sr = load_audio(filepath)
    y = resample_audio(y, sr, sample_rate)
    y = rms_normalize(y)
    y = pad_or_trim(y, target_samples)
    log_mel = compute_log_mel(y, sample_rate, n_mels, n_fft, hop_length)

    log_mel = (log_mel - norm_mean) / (norm_std + 1e-8)

    expected_frames = config.get("spec_time_frames")
    if expected_frames is not None and log_mel.shape[1] != expected_frames:
        # Defensive pad/trim on the time axis in case a clip's duration
        # produces an off-by-one frame count after STFT framing.
        if log_mel.shape[1] < expected_frames:
            pad = expected_frames - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad)), mode="constant")
        else:
            log_mel = log_mel[:, :expected_frames]

    return log_mel


def to_model_input(log_mel: np.ndarray) -> np.ndarray:
    """Add channel and batch dimensions: (n_mels, T) -> (1, n_mels, T, 1)."""
    x = log_mel[..., np.newaxis]  # (n_mels, T, 1)
    x = x[np.newaxis, ...]  # (1, n_mels, T, 1)
    return x.astype(np.float32)
