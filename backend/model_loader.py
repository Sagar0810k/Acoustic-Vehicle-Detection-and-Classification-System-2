"""
Loads the trained CRNN model and its config once, and keeps them
available as a module-level singleton so the API doesn't reload the
model on every request.
"""

from __future__ import annotations

import json
import os
import threading

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")

_model = None
_config = None
_lock = threading.Lock()


def get_config() -> dict:
    global _config
    if _config is None:
        config_path = os.path.join(ARTIFACTS_DIR, "config.json")
        with open(config_path, "r") as f:
            _config = json.load(f)
    return _config


def get_model():
    """Lazily load and cache the Keras model (thread-safe)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                # Imported here so the rest of the backend can be imported
                # (e.g. for testing preprocessing) without requiring
                # TensorFlow to be installed.
                from tensorflow import keras

                config = get_config()
                primary_path = os.path.join(ARTIFACTS_DIR, config["model_filename"])
                fallback_path = os.path.join(
                    ARTIFACTS_DIR, config["model_filename_h5"]
                )

                try:
                    _model = keras.models.load_model(primary_path)
                except Exception:
                    _model = keras.models.load_model(fallback_path)
    return _model


def get_evaluation_results() -> dict | None:
    path = os.path.join(ARTIFACTS_DIR, "evaluation_results.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def get_training_log_path() -> str:
    return os.path.join(ARTIFACTS_DIR, "training_log.csv")
