"""
Small formatting / display helpers shared across pages.
"""

from __future__ import annotations

CLASS_EMOJI = {
    "Airplane": "\U0001F6E9\uFE0F",
    "Bicycle": "\U0001F6B2",
    "Bus": "\U0001F68C",
    "Car": "\U0001F697",
    "Helicopter": "\U0001F681",
    "Motorcycle": "\U0001F3CD\uFE0F",
    "Train": "\U0001F686",
    "Truck": "\U0001F69B",
}


def class_icon(class_name: str) -> str:
    return CLASS_EMOJI.get(class_name, "\U0001F50A")


def confidence_label(prob: float) -> str:
    """Qualitative label for a 0-1 confidence score."""
    if prob >= 0.90:
        return "Very high"
    if prob >= 0.70:
        return "High"
    if prob >= 0.50:
        return "Moderate"
    return "Low"


def format_pct(prob: float) -> str:
    return f"{prob * 100:.1f}%"


def format_seconds(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
