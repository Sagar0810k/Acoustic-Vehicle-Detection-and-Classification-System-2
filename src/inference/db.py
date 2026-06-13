"""
db.py
─────────────────────────────────────────────────────────────────────────────
SQLite database for persisting detection events.
Used by the Streamlit app to store and query detection history.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime
from typing import List, Optional

import pandas as pd

from src.data.contracts import DetectionEvent, CLASS_LABELS, N_CLASSES

DB_PATH = "data/detections.db"


class DetectionDB:
    """
    Thread-safe SQLite wrapper for detection event storage.

    Schema:
        detections table — one row per DetectionEvent
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ms    REAL    NOT NULL,
                    datetime_str    TEXT    NOT NULL,
                    class_id        INTEGER NOT NULL,
                    class_label     TEXT    NOT NULL,
                    class_display   TEXT    NOT NULL,
                    confidence      REAL    NOT NULL,
                    alert_level     TEXT    NOT NULL,
                    snr_db          REAL,
                    smoothed        INTEGER,
                    source          TEXT,
                    prob_background          REAL,
                    prob_car_light_wheeled   REAL,
                    prob_heavy_truck         REAL,
                    prob_armoured_wheeled    REAL,
                    prob_tracked_vehicle     REAL,
                    prob_motorcycle_atv      REAL,
                    prob_helicopter          REAL,
                    prob_uas_drone           REAL
                )
            """)
            conn.commit()

    def log_event(self, event: DetectionEvent) -> None:
        """Insert one detection event into the database."""
        ts_ms = event.timestamp_ms
        dt_str = datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
        probs = event.all_probabilities

        with self._lock:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO detections (
                        timestamp_ms, datetime_str, class_id, class_label,
                        class_display, confidence, alert_level, snr_db,
                        smoothed, source,
                        prob_background, prob_car_light_wheeled,
                        prob_heavy_truck, prob_armoured_wheeled,
                        prob_tracked_vehicle, prob_motorcycle_atv,
                        prob_helicopter, prob_uas_drone
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    ts_ms, dt_str,
                    event.predicted_class_id,
                    event.predicted_class_label,
                    event.predicted_class_display,
                    event.confidence,
                    event.alert_level,
                    event.snr_db if hasattr(event, "snr_db") else event.snr_estimate_db,
                    int(event.smoothed),
                    event.source,
                    probs[0], probs[1], probs[2], probs[3],
                    probs[4], probs[5], probs[6], probs[7],
                ))
                conn.commit()

    def get_recent(self, n: int = 100) -> pd.DataFrame:
        """Return the n most recent detections as a DataFrame."""
        with self._connect() as conn:
            df = pd.read_sql(
                f"SELECT * FROM detections ORDER BY timestamp_ms DESC LIMIT {n}",
                conn,
            )
        return df

    def get_all(self) -> pd.DataFrame:
        """Return all detections as a DataFrame."""
        with self._connect() as conn:
            df = pd.read_sql(
                "SELECT * FROM detections ORDER BY timestamp_ms DESC", conn
            )
        return df

    def get_filtered(
        self,
        class_label: Optional[str] = None,
        alert_level: Optional[str] = None,
        min_confidence: float = 0.0,
        start_dt: Optional[str] = None,
        end_dt: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return detections filtered by class, alert, confidence, date range."""
        query = "SELECT * FROM detections WHERE 1=1"
        params = []

        if class_label and class_label != "All":
            query += " AND class_label = ?"
            params.append(class_label)

        if alert_level and alert_level != "All":
            query += " AND alert_level = ?"
            params.append(alert_level)

        if min_confidence > 0:
            query += " AND confidence >= ?"
            params.append(min_confidence)

        if start_dt:
            query += " AND datetime_str >= ?"
            params.append(start_dt)

        if end_dt:
            query += " AND datetime_str <= ?"
            params.append(end_dt)

        query += " ORDER BY timestamp_ms DESC"

        with self._connect() as conn:
            df = pd.read_sql(query, conn, params=params)
        return df

    def get_count(self) -> int:
        """Return total number of stored events."""
        with self._connect() as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM detections")
            return cursor.fetchone()[0]

    def clear(self) -> None:
        """Delete all records. Used for testing."""
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM detections")
                conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)