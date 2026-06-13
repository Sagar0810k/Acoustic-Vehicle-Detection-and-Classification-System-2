"""
contracts.py
─────────────────────────────────────────────────────────────────────────────
Shared data structures used across all modules.
Defined ONCE here. Every other file imports from here.
This is frozen after Phase 2 sign-off — never change field names or types
without a formal change request and re-testing all downstream modules.
─────────────────────────────────────────────────────────────────────────────
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


# ─── Class Taxonomy ───────────────────────────────────────────────────────────

CLASS_LABELS: List[str] = [
    "background",           # 0
    "car_light_wheeled",    # 1
    "heavy_truck",          # 2
    "armoured_wheeled",     # 3
    "tracked_vehicle",      # 4
    "motorcycle_atv",       # 5
    "helicopter",           # 6
    "uas_drone",            # 7
]

CLASS_DISPLAY_NAMES: List[str] = [
    "Background",
    "Car / Light Wheeled",
    "Heavy Truck",
    "Armoured Wheeled (APC)",
    "Tracked Vehicle (Tank/IFV)",
    "Motorcycle / ATV",
    "Helicopter",
    "UAS / Drone",
]

N_CLASSES: int = len(CLASS_LABELS)

ALERT_LEVEL_MAP: dict = {
    "background":        "NONE",
    "car_light_wheeled": "LOW",
    "heavy_truck":       "LOW",
    "armoured_wheeled":  "HIGH",
    "tracked_vehicle":   "CRITICAL",
    "motorcycle_atv":    "LOW",
    "helicopter":        "HIGH",
    "uas_drone":         "HIGH",
}

ALERT_COLORS: dict = {
    "NONE":     "#6B7280",   # gray
    "LOW":      "#3B82F6",   # blue
    "HIGH":     "#F59E0B",   # amber
    "CRITICAL": "#EF4444",   # red
}


# ─── Data Contracts ───────────────────────────────────────────────────────────

@dataclass
class AudioSegment:
    """
    Raw audio segment straight out of the capture or file loader.
    Always 16kHz, float32, normalised to [-1, 1].
    """
    waveform: np.ndarray        # shape: (samples,) — always float32
    sample_rate: int            # always 16000
    timestamp_ms: float         # unix milliseconds at segment start
    channel: int = 0            # microphone channel index (0 for mono)
    source: str = "live"        # "live" | "file"

    def duration_seconds(self) -> float:
        """How long is this segment in seconds."""
        return len(self.waveform) / self.sample_rate

    def rms_energy(self) -> float:
        """Root mean square energy — used for VAD gating."""
        return float(np.sqrt(np.mean(self.waveform ** 2)))


@dataclass
class SpectrogramFeature:
    """
    Mel spectrogram feature extracted from one AudioSegment.
    Shape is always (3, 128, 128): static + delta + delta-delta.
    """
    mel_spec: np.ndarray        # shape: (3, 128, 128), float32
    timestamp_ms: float         # carried through from AudioSegment
    snr_estimate_db: float      # estimated SNR in dB
    source: str = "live"        # "live" | "file"


@dataclass
class DetectionEvent:
    """
    Final output of the full pipeline.
    One event per 1.28-second inference window.
    Stored in SQLite, displayed on dashboard, logged to CSV.
    """
    timestamp_ms: float                         # unix ms
    predicted_class_id: int                     # 0–7
    predicted_class_label: str                  # e.g. "tracked_vehicle"
    predicted_class_display: str                # e.g. "Tracked Vehicle (Tank/IFV)"
    confidence: float                           # 0.0–1.0 softmax probability
    all_probabilities: List[float]              # list of 8 softmax values
    alert_level: str                            # "NONE"|"LOW"|"HIGH"|"CRITICAL"
    alert_color: str                            # hex color for UI
    snr_estimate_db: float                      # estimated SNR
    smoothed: bool = False                      # True if temporal smoother applied
    source: str = "live"                        # "live" | "file"

    @staticmethod
    def from_probabilities(
        probs: np.ndarray,
        timestamp_ms: float,
        snr_db: float = 0.0,
        smoothed: bool = False,
        source: str = "live",
    ) -> "DetectionEvent":
        """
        Build a DetectionEvent from a raw softmax probability array.

        Args:
            probs: numpy array of shape (8,), softmax probabilities
            timestamp_ms: unix timestamp in milliseconds
            snr_db: estimated signal-to-noise ratio
            smoothed: whether temporal smoother was applied
            source: "live" or "file"

        Returns:
            Populated DetectionEvent
        """
        class_id = int(np.argmax(probs))
        label = CLASS_LABELS[class_id]
        alert = ALERT_LEVEL_MAP[label]

        return DetectionEvent(
            timestamp_ms=timestamp_ms,
            predicted_class_id=class_id,
            predicted_class_label=label,
            predicted_class_display=CLASS_DISPLAY_NAMES[class_id],
            confidence=float(probs[class_id]),
            all_probabilities=probs.tolist(),
            alert_level=alert,
            alert_color=ALERT_COLORS[alert],
            snr_estimate_db=snr_db,
            smoothed=smoothed,
            source=source,
        )

    def to_dict(self) -> dict:
        """Serialise to a flat dict — used for SQLite and CSV export."""
        return {
            "timestamp_ms": self.timestamp_ms,
            "class_id": self.predicted_class_id,
            "class_label": self.predicted_class_label,
            "class_display": self.predicted_class_display,
            "confidence": round(self.confidence, 4),
            "alert_level": self.alert_level,
            "snr_db": round(self.snr_estimate_db, 2),
            "smoothed": self.smoothed,
            "source": self.source,
            **{f"prob_{CLASS_LABELS[i]}": round(self.all_probabilities[i], 4)
               for i in range(N_CLASSES)},
        }