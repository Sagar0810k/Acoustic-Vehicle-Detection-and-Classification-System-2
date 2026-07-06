"""
High-level inference: audio file -> ranked class predictions.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import preprocessing
from .model_loader import get_config, get_model


def predict_file(filepath: str) -> dict[str, Any]:
    """
    Run the full pipeline on a single audio file and return a
    JSON-serializable result: predicted class, confidence, and the
    full ranked probability distribution over all classes.
    """
    config = get_config()
    model = get_model()

    start = time.time()
    log_mel = preprocessing.preprocess_file(filepath, config)
    x = preprocessing.to_model_input(log_mel)

    probs = model.predict(x, verbose=0)[0]  # shape (num_classes,)
    elapsed_ms = (time.time() - start) * 1000

    idx_to_display = config["idx_to_display"]
    ranked = sorted(
        (
            {
                "class": idx_to_display[str(i)],
                "probability": float(p),
            }
            for i, p in enumerate(probs)
        ),
        key=lambda r: r["probability"],
        reverse=True,
    )

    top = ranked[0]

    return {
        "predicted_class": top["class"],
        "confidence": top["probability"],
        "probabilities": ranked,
        "inference_time_ms": round(elapsed_ms, 2),
        "spectrogram_shape": list(log_mel.shape),
    }


def get_spectrogram_for_visualization(filepath: str) -> np.ndarray:
    """Return the (pre-normalization-friendly) log-mel spectrogram for plotting."""
    config = get_config()
    return preprocessing.preprocess_file(filepath, config)
