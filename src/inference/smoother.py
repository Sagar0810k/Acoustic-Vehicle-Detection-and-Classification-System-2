"""
smoother.py
─────────────────────────────────────────────────────────────────────────────
Temporal smoother for inference output.

Why do we need smoothing?
  The model classifies 1.28s windows every 500ms.
  Without smoothing, the displayed class can flicker rapidly:
    frame 1: car (92%)
    frame 2: truck (55%)   ← actually just a noisy window
    frame 3: car (88%)

  Smoothing averages the last N probability vectors.
  This stabilises the output and reduces false alarm flicker.

Strategy: Sliding window average over the last `window_size` frames.
  smoothed_probs = mean(probs[t-W:t], axis=0)
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

from collections import deque

import numpy as np


class TemporalSmoother:
    """
    Sliding window probability smoother.

    Maintains a deque of the last `window_size` probability arrays.
    Returns the element-wise mean as the smoothed output.

    Usage:
        smoother = TemporalSmoother(window_size=5, n_classes=8)
        smoothed = smoother.update(raw_probs)   # call each inference step
    """

    def __init__(self, window_size: int = 5, n_classes: int = 8) -> None:
        """
        Args:
            window_size: number of frames to average over
            n_classes: number of output classes
        """
        self.window_size = window_size
        self.n_classes = n_classes
        self._buffer: deque = deque(maxlen=window_size)

    def update(self, probs: np.ndarray) -> np.ndarray:
        """
        Add new probability vector and return smoothed output.

        Args:
            probs: (n_classes,) float array of softmax probabilities

        Returns:
            smoothed_probs: (n_classes,) float array, sums to ~1.0
        """
        assert len(probs) == self.n_classes, \
            f"Expected {self.n_classes} probs, got {len(probs)}"

        self._buffer.append(probs.copy())

        # Average all buffered frames
        smoothed = np.mean(np.stack(list(self._buffer), axis=0), axis=0)

        # Re-normalise to ensure sum = 1.0 (numerical safety)
        total = smoothed.sum()
        if total > 0:
            smoothed = smoothed / total

        return smoothed

    def reset(self) -> None:
        """Clear the buffer — call when starting a new file or session."""
        self._buffer.clear()

    @property
    def is_warm(self) -> bool:
        """Returns True when buffer has at least window_size frames."""
        return len(self._buffer) >= self.window_size