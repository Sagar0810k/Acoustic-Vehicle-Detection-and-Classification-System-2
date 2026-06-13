"""
features.py
─────────────────────────────────────────────────────────────────────────────
Mel spectrogram feature extraction.
Takes a raw waveform → returns a (3, 128, 128) tensor:
  Channel 0: static mel spectrogram
  Channel 1: delta (first derivative — velocity)
  Channel 2: delta-delta (second derivative — acceleration)

Why 3 channels?
  - Static mel shows WHAT frequencies are present
  - Delta shows HOW FAST the spectrum is changing
  - Delta-delta shows the rate of that change
  Together they give the CNN spatial + temporal texture to work with,
  similar to how RGB gives a colour image 3 viewpoints of the same scene.
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from omegaconf import DictConfig

from src.data.contracts import AudioSegment, SpectrogramFeature


class MelSpectrogramExtractor:
    """
    Converts raw audio waveforms into 3-channel mel spectrogram tensors.

    Usage:
        extractor = MelSpectrogramExtractor(cfg)
        feature = extractor.extract(audio_segment)
        # feature.mel_spec has shape (3, 128, 128)
    """

    def __init__(self, cfg: DictConfig) -> None:
        """
        Args:
            cfg: OmegaConf config loaded from configs/crnn_v1.yaml
        """
        feat = cfg.features
        data = cfg.data

        self.sample_rate = data.sample_rate
        self.n_samples = int(data.segment_length * data.sample_rate)  # 20480

        # Step 1: Convert raw waveform → mel spectrogram (power scale)
        self.mel_transform = T.MelSpectrogram(
            sample_rate=feat.sample_rate if hasattr(feat, "sample_rate")
                        else data.sample_rate,
            n_fft=feat.n_fft,
            hop_length=feat.hop_length,
            win_length=feat.win_length,
            n_mels=feat.n_mels,
            f_min=feat.f_min,
            f_max=feat.f_max,
            power=2.0,          # power spectrogram (squared magnitude)
        )

        # Step 2: Convert power → decibels (log scale)
        # Top_db=80 means we clip anything more than 80dB below the peak.
        # This removes very quiet noise that would confuse the model.
        self.amplitude_to_db = T.AmplitudeToDB(
            stype="power",
            top_db=feat.top_db,
        )

        self.top_db = feat.top_db

    def extract(self, segment: AudioSegment) -> SpectrogramFeature:
        """
        Full pipeline: AudioSegment → SpectrogramFeature.

        Args:
            segment: AudioSegment with 16kHz float32 waveform

        Returns:
            SpectrogramFeature with mel_spec of shape (3, 128, 128)
        """
        waveform = self._prepare_waveform(segment.waveform)
        mel_db = self._compute_mel_db(waveform)          # (1, 128, 128)
        delta1 = torchaudio.functional.compute_deltas(mel_db)   # velocity
        delta2 = torchaudio.functional.compute_deltas(delta1)   # acceleration
        stacked = torch.cat([mel_db, delta1, delta2], dim=0)    # (3, 128, 128)
        stacked = self._normalise(stacked)

        snr = self._estimate_snr(segment.waveform)

        return SpectrogramFeature(
            mel_spec=stacked.numpy(),
            timestamp_ms=segment.timestamp_ms,
            snr_estimate_db=snr,
            source=segment.source,
        )

    def extract_from_numpy(
        self,
        waveform: np.ndarray,
        timestamp_ms: float = 0.0,
    ) -> SpectrogramFeature:
        """
        Convenience method: extract directly from a numpy array.
        Used in the inference pipeline and file analyser.
        """
        seg = AudioSegment(
            waveform=waveform.astype(np.float32),
            sample_rate=self.sample_rate,
            timestamp_ms=timestamp_ms,
        )
        return self.extract(seg)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _prepare_waveform(self, waveform: np.ndarray) -> torch.Tensor:
        """
        Ensure waveform is:
        - float32
        - exactly self.n_samples long (pad with zeros or trim)
        - shape (1, n_samples) as torchaudio expects
        """
        wav = waveform.astype(np.float32)

        # Pad if too short
        if len(wav) < self.n_samples:
            pad = self.n_samples - len(wav)
            wav = np.pad(wav, (0, pad), mode="constant")

        # Trim if too long
        wav = wav[:self.n_samples]

        # Peak normalise to [-1, 1] — prevents volume differences
        # from confusing the model
        peak = np.max(np.abs(wav))
        if peak > 0:
            wav = wav / peak

        return torch.from_numpy(wav).unsqueeze(0)   # (1, n_samples)

    def _compute_mel_db(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Waveform (1, n_samples) → mel spectrogram in dB (1, n_mels, time).

        The output time dimension depends on n_samples, hop_length, n_fft.
        With our defaults: 20480 samples / 160 hop = 128 frames.
        So output is (1, 128, 128) — square, perfect for CNN input.
        """
        mel = self.mel_transform(waveform)      # (1, 128, time)
        mel_db = self.amplitude_to_db(mel)      # convert to dB scale
        return mel_db

    def _normalise(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Normalise each channel independently to zero mean, unit variance.
        This is instance normalisation — done per-sample, not across dataset.
        Keeps the model stable regardless of absolute volume levels.
        """
        for c in range(spec.shape[0]):
            mean = spec[c].mean()
            std = spec[c].std()
            if std > 0:
                spec[c] = (spec[c] - mean) / std
        return spec

    def _estimate_snr(self, waveform: np.ndarray) -> float:
        """
        Simple SNR estimator.
        Assumes the quietest 20% of frames are noise, rest is signal.
        Returns estimated SNR in dB.
        """
        # Frame the waveform into 20ms chunks
        frame_size = int(0.02 * self.sample_rate)  # 320 samples
        frames = [
            waveform[i: i + frame_size]
            for i in range(0, len(waveform) - frame_size, frame_size)
        ]
        if not frames:
            return 0.0

        frame_energies = [np.mean(f ** 2) for f in frames]
        frame_energies.sort()

        # Lowest 20% = noise floor estimate
        noise_end = max(1, len(frame_energies) // 5)
        noise_energy = np.mean(frame_energies[:noise_end]) + 1e-10
        signal_energy = np.mean(frame_energies) + 1e-10

        snr_db = 10 * np.log10(signal_energy / noise_energy)
        return float(np.clip(snr_db, -10, 40))