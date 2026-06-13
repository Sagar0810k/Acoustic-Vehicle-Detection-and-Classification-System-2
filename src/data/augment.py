"""
augment.py
─────────────────────────────────────────────────────────────────────────────
Audio augmentation pipeline using audiomentations.

Why augment?
  Our dataset is small (especially for tracked vehicles).
  Augmentation artificially creates new training examples by:
  - Adding realistic background noise (wind, rain, crowd)
  - Shifting pitch slightly (simulates Doppler from moving vehicles)
  - Stretching time (simulates different speeds)
  - Simulating different rooms/terrains via room impulse response

IMPORTANT: Augmentation is ONLY applied during training.
           Validation and test sets are NEVER augmented.
           This would be cheating — the model must work on real unseen audio.

SpecAugment is applied separately in the dataset __getitem__ on the tensor.
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import torch
import torchaudio.transforms as T

try:
    import audiomentations as A
    AUDIOMENTATIONS_AVAILABLE = True
except ImportError:
    AUDIOMENTATIONS_AVAILABLE = False
    print("WARNING: audiomentations not installed. Run: pip install audiomentations")


def build_train_augmentation(background_noise_dir: str = None):
    """
    Build the training augmentation pipeline.

    Augmentations are applied in sequence, each with a probability.
    Not all augmentations fire every time — this creates variety.

    Args:
        background_noise_dir: path to folder of background noise .wav files.
                              If None, background noise mixing is skipped.

    Returns:
        Callable that takes (waveform: np.ndarray, sample_rate: int) → np.ndarray
    """
    if not AUDIOMENTATIONS_AVAILABLE:
        # Return identity function if library not available
        return lambda w, sr: w

    transforms = [
        # Add Gaussian noise — simulates electronic noise in mic preamp
        A.AddGaussianNoise(
            min_amplitude=0.001,
            max_amplitude=0.015,
            p=0.5,
        ),
        # Pitch shift — simulates Doppler effect of moving vehicle
        # ±2 semitones = realistic speed variation
        A.PitchShift(
            min_semitones=-2.0,
            max_semitones=2.0,
            p=0.4,
        ),
        # Time stretch — vehicle moving at different speeds
        # 0.85–1.15x = ±15% speed variation
        A.TimeStretch(
            min_rate=0.85,
            max_rate=1.15,
            p=0.3,
        ),
        # Gain variation — mic at different distances from vehicle
        A.Gain(
            min_gain_db=-6.0,
            max_gain_db=6.0,
            p=0.5,
        ),
        # Low-pass filter — simulates recording through walls/vegetation
        A.LowPassFilter(
            min_cutoff_freq=500.0,
            max_cutoff_freq=7500.0,
            p=0.2,
        ),
    ]

    # Add background noise mixing only if we have noise files
    if background_noise_dir is not None:
        transforms.insert(1, A.AddBackgroundNoise(
            sounds_path=background_noise_dir,
            min_snr_db=-5.0,        # very noisy — challenging
            max_snr_db=20.0,        # relatively clean
            noise_transform=A.PolarityInversion(p=0.5),
            p=0.6,
        ))

    return A.Compose(transforms)


def build_spec_augment(
    time_mask_param: int = 30,
    freq_mask_param: int = 20,
    n_time_masks: int = 2,
    n_freq_masks: int = 2,
) -> T.SpecAugment:
    """
    Build SpecAugment transform for mel spectrogram tensors.

    SpecAugment randomly masks:
    - time_mask: vertical stripes (blocks of time frames)
    - freq_mask: horizontal stripes (blocks of frequency bins)

    This forces the model to NOT rely on any single frequency band
    or time window — making it more robust.

    Args:
        time_mask_param: max width of time mask in frames
        freq_mask_param: max height of frequency mask in bins
        n_time_masks: number of time masks to apply
        n_freq_masks: number of frequency masks to apply

    Returns:
        torchaudio SpecAugment transform
    """
    return T.SpecAugment(
        time_mask_param=time_mask_param,
        freq_mask_param=freq_mask_param,
        n_time_masks=n_time_masks,
        n_freq_masks=n_freq_masks,
    )


def mixup_batch(
    specs: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.4,
) -> tuple:
    """
    Apply Mixup augmentation to a batch of spectrograms.

    Mixup creates a synthetic sample by linearly interpolating between
    two random training examples. This forces the model to produce
    proportional outputs — "this is 60% car, 40% truck" — which
    prevents overconfident wrong predictions.

    Args:
        specs: tensor of shape (B, 3, 128, 128)
        labels: tensor of shape (B,) — class indices
        alpha: Beta distribution parameter — higher = more mixing

    Returns:
        (mixed_specs, labels_a, labels_b, lambda)
        Loss = lambda * loss(pred, labels_a) + (1-lambda) * loss(pred, labels_b)
    """
    batch_size = specs.size(0)

    # Sample mixing coefficient from Beta distribution
    # lambda close to 1 = mostly sample A
    # lambda close to 0 = mostly sample B
    lam = float(np.random.beta(alpha, alpha))

    # Random permutation — pairs each sample with a random other sample
    indices = torch.randperm(batch_size)

    mixed_specs = lam * specs + (1 - lam) * specs[indices]
    labels_a = labels
    labels_b = labels[indices]

    return mixed_specs, labels_a, labels_b, lam


# ─── Augmentation statistics helper ──────────────────────────────────────────

def verify_augmentation(augment_fn, sample_waveform: np.ndarray,
                         sample_rate: int = 16000, n_trials: int = 5) -> None:
    """
    Quick sanity check — run augmentation N times and print stats.
    Call this once after setup to confirm the pipeline works.

    Args:
        augment_fn: the augmentation callable from build_train_augmentation
        sample_waveform: a test waveform numpy array
        sample_rate: sample rate in Hz
        n_trials: how many augmented samples to generate
    """
    print(f"Running augmentation verification ({n_trials} trials)...")
    for i in range(n_trials):
        aug = augment_fn(sample_waveform.copy(), sample_rate)
        rms_orig = np.sqrt(np.mean(sample_waveform ** 2))
        rms_aug = np.sqrt(np.mean(aug ** 2))
        print(f"  Trial {i+1}: orig_rms={rms_orig:.4f}, aug_rms={rms_aug:.4f}, "
              f"len_orig={len(sample_waveform)}, len_aug={len(aug)}")
    print("Augmentation verification complete.\n")