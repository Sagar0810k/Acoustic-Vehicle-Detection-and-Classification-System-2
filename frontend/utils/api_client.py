"""
Thin wrapper around the AVDCS backend API. Centralizing requests here
means the Streamlit pages never talk HTTP directly and error handling
is consistent.
"""

from __future__ import annotations

import os
from typing import Any

import requests

BACKEND_URL = os.environ.get("AVDCS_BACKEND_URL", "http://localhost:8000")
TIMEOUT_SECONDS = 30
PREDICT_TIMEOUT_SECONDS = 60


class APIError(Exception):
    pass


def _get(path: str) -> dict[str, Any]:
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError as exc:
        raise APIError(
            f"Could not reach the backend at {BACKEND_URL}. "
            "Is it running? (see run.py)"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        raise APIError(f"Backend returned an error: {exc}") from exc


def health_check() -> bool:
    try:
        data = _get("/health")
        return data.get("status") == "ok"
    except APIError:
        return False


def get_model_info() -> dict[str, Any]:
    return _get("/model/info")


def get_model_metrics() -> dict[str, Any]:
    return _get("/model/metrics")


def get_model_history() -> dict[str, Any]:
    return _get("/model/history")


def get_classes() -> dict[str, Any]:
    return _get("/classes")


def predict(file_bytes: bytes, filename: str) -> dict[str, Any]:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/predict",
            files={"file": (filename, file_bytes)},
            timeout=PREDICT_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError as exc:
        raise APIError(
            f"Could not reach the backend at {BACKEND_URL}. "
            "Is it running? (see run.py)"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except Exception:
            pass
        raise APIError(f"Prediction failed: {detail or exc}") from exc
