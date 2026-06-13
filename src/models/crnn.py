"""
dataset.py
─────────────────────────────────────────────────────────────────────────────
PyTorch Dataset and DataLoader builders for AVDCS.

The Dataset class reads from a CSV manifest file that lists:
  - file_path: absolute path to a .wav audio segment
  - class_id: integer 0–7
  - split: "train" | "val" | "test"
  - session_id: recording session (used for session-disjoint splitting)
  - snr_db: estimated SNR in dB

The manifest is built by src/data/preprocess.py (Phase 3).
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torchaudio
from omegaconf import DictConfig
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.data.augment import build_train_augmentation, build_spec_augment
from src.data.features import MelSpectrogramExtractor
from src.data.contracts import CLASS_LABELS, N_CLASSES


class VehicleAcousticDataset(Dataset):
    """
    PyTorch Dataset for the AVDCS project.

    Each item returned is a dict:
    {
        "spectrogram": torch.Tensor  # shape (3, 128, 128)
        "label":       int           # class id 0–7
        "snr_db":      float         # estimated SNR
        "file_path":   str           # source audio file path
    }

    Usage:
        train_ds = VehicleAcousticDataset(cfg, split="train", augment=True)
        val_ds   = VehicleAcousticDataset(cfg, split="val",   augment=False)
        test_ds  = VehicleAcousticDataset(cfg, split="test",  augment=False)
    """

    def __init__(
        self,
        cfg: DictConfig,
        split: str,
        augment: bool = False,
    ) -> None:
        """
        Args:
            cfg: OmegaConf config from configs/crnn_v1.yaml
            split: "train" | "val" | "test"
            augment: whether to apply audio + spectrogram augmentation
                     MUST be False for val and test splits
        """
        assert split in ("train", "val", "test"), \
            f"split must be train/val/test, got: {split}"

        if split in ("val", "test") and augment:
            raise ValueError(
                "augment=True on val/test would contaminate evaluation. "
                "This is a bug — set augment=False for non-training splits."
            )

        self.cfg = cfg
        self.split = split
        self.augment = augment

        # Load and filter manifest
        manifest_path = cfg.data.manifest_path
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"Manifest not found at {manifest_path}. "
                "Run src/data/preprocess.py first."
            )

        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(
                f"No samples found for split='{split}' in {manifest_path}. "
                "Check the manifest file."
            )

        print(f"[Dataset] {split}: {len(self.df)} samples across {N_CLASSES} classes")
        self._print_class_distribution()

        # Build feature extractor
        self.extractor = MelSpectrogramExtractor(cfg)

        # Build augmentation pipelines (train only)
        self.audio_augment = None
        self.spec_augment = None
        if augment:
            noise_dir = os.path.join(cfg.data.raw_dir, "background_noise")
            noise_dir = noise_dir if os.path.exists(noise_dir) else None
            self.audio_augment = build_train_augmentation(noise_dir)
            self.spec_augment = build_spec_augment()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        """
        Load one audio segment, extract features, optionally augment.

        Returns:
            dict with keys: spectrogram, label, snr_db, file_path
        """
        row = self.df.iloc[idx]
        file_path = row["file_path"]
        class_id = int(row["class_id"])

        # Load audio
        waveform, sr = torchaudio.load(file_path)
        waveform = waveform.squeeze(0).numpy()  # (samples,) as numpy

        # Resample if needed (should already be 16kHz, but just in case)
        if sr != self.cfg.data.sample_rate:
            waveform = self._resample(waveform, sr, self.cfg.data.sample_rate)

        # Apply audio augmentation (train only)
        if self.augment and self.audio_augment is not None:
            try:
                waveform = self.audio_augment(
                    waveform.astype(np.float32),
                    sample_rate=self.cfg.data.sample_rate,
                )
            except Exception as e:
                # Never crash during augmentation — just use original
                pass

        # Extract mel spectrogram → shape (3, 128, 128)
        feature = self.extractor.extract_from_numpy(waveform)
        spec = torch.from_numpy(feature.mel_spec)   # (3, 128, 128)

        # Apply SpecAugment (train only)
        if self.augment and self.spec_augment is not None:
            spec = self.spec_augment(spec)

        return {
            "spectrogram": spec.float(),
            "label": class_id,
            "snr_db": float(row.get("snr_db", 0.0)),
            "file_path": file_path,
        }

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute per-sample weights for WeightedRandomSampler.
        Rare classes (tracked vehicle) get higher weights → sampled more often.

        Returns:
            Tensor of shape (len(dataset),)
        """
        class_counts = self.df["class_id"].value_counts().to_dict()
        total = len(self.df)

        # Weight = total / (n_classes * count_of_that_class)
        # This makes rare classes appear as frequently as common ones
        weights = []
        for _, row in self.df.iterrows():
            cid = int(row["class_id"])
            count = class_counts.get(cid, 1)
            w = total / (N_CLASSES * count)
            weights.append(w)

        return torch.tensor(weights, dtype=torch.float32)

    def _resample(
        self,
        waveform: np.ndarray,
        orig_sr: int,
        target_sr: int,
    ) -> np.ndarray:
        """Resample waveform from orig_sr to target_sr using torchaudio."""
        tensor = torch.from_numpy(waveform).unsqueeze(0)
        resampled = torchaudio.functional.resample(tensor, orig_sr, target_sr)
        return resampled.squeeze(0).numpy()

    def _print_class_distribution(self) -> None:
        """Print how many samples per class — useful for spotting imbalance."""
        counts = self.df["class_id"].value_counts().sort_index()
        for cid, count in counts.items():
            label = CLASS_LABELS[cid] if cid < len(CLASS_LABELS) else f"class_{cid}"
            bar = "█" * (count // max(1, len(self.df) // 50))
            print(f"  [{cid}] {label:<22} {count:>5}  {bar}")


# ─── DataLoader builders ──────────────────────────────────────────────────────

def build_dataloaders(cfg: DictConfig) -> tuple:
    """
    Build train, val, and test DataLoaders.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_ds = VehicleAcousticDataset(cfg, split="train", augment=True)
    val_ds   = VehicleAcousticDataset(cfg, split="val",   augment=False)
    test_ds  = VehicleAcousticDataset(cfg, split="test",  augment=False)

    # Weighted sampler for training — oversample rare classes
    sample_weights = train_ds.get_class_weights()
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        sampler=sampler,           # replaces shuffle=True
        num_workers=cfg.training.num_workers,
        pin_memory=True,           # faster GPU transfer
        drop_last=True,            # avoid partial batches in LSTM
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader