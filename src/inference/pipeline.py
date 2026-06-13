"""
pipeline.py
─────────────────────────────────────────────────────────────────────────────
Real-time acoustic detection pipeline.

Runs as a background thread so it doesn't block the Streamlit UI.
Architecture:
  Thread 1: _capture_loop — reads mic → fills ring buffer
  Thread 2: _inference_loop — pulls from ring buffer → runs model → pushes events

The Streamlit main thread simply reads from the output queue.

Usage:
    q = queue.Queue(maxsize=100)
    pipeline = AcousticDetectionPipeline("checkpoints/best_crnn.pt", q, cfg)
    pipeline.start()

    # In Streamlit:
    while not q.empty():
        event = q.get_nowait()
        display(event)
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("WARNING: pyaudio not installed. Live mic capture unavailable.")

from omegaconf import DictConfig, OmegaConf
from src.data.contracts import DetectionEvent
from src.data.features import MelSpectrogramExtractor
from src.models.crnn import AcousticCRNN, build_model
from src.inference.smoother import TemporalSmoother


# ─── Ring Buffer ──────────────────────────────────────────────────────────────

class RingBuffer:
    """
    Thread-safe circular audio buffer.
    Mic capture writes small chunks; inference reads larger windows.

    Args:
        capacity_seconds: total buffer size in seconds
        sample_rate: audio sample rate
    """

    def __init__(self, capacity_seconds: float = 3.0, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        capacity = int(capacity_seconds * sample_rate)
        self._buffer = np.zeros(capacity, dtype=np.float32)
        self._lock = threading.Lock()
        self._write_pos = 0
        self._samples_written = 0

    def write(self, chunk: np.ndarray) -> None:
        """Write audio chunk to buffer (thread-safe)."""
        chunk = chunk.astype(np.float32)
        n = len(chunk)
        with self._lock:
            end = self._write_pos + n
            if end <= len(self._buffer):
                self._buffer[self._write_pos:end] = chunk
            else:
                first = len(self._buffer) - self._write_pos
                self._buffer[self._write_pos:] = chunk[:first]
                self._buffer[:n - first] = chunk[first:]
            self._write_pos = end % len(self._buffer)
            self._samples_written += n

    def read_latest(self, n_samples: int) -> Optional[np.ndarray]:
        """Read the most recent n_samples from buffer (thread-safe)."""
        with self._lock:
            if self._samples_written < n_samples:
                return None  # Not enough data yet
            # Read backwards from write position
            end = self._write_pos
            start = end - n_samples
            if start >= 0:
                return self._buffer[start:end].copy()
            else:
                part1 = self._buffer[start:]
                part2 = self._buffer[:end]
                return np.concatenate([part1, part2]).copy()


# ─── Main Pipeline ────────────────────────────────────────────────────────────

class AcousticDetectionPipeline:
    """
    Background real-time detection pipeline.
    Runs two threads: audio capture + inference.
    """

    def __init__(
        self,
        checkpoint_path: str,
        output_queue: queue.Queue,
        cfg: DictConfig,
    ) -> None:
        self.cfg = cfg
        self.output_queue = output_queue
        self._running = False

        # Sample counts
        self.sample_rate = cfg.data.sample_rate
        self.segment_samples = int(cfg.data.segment_length * self.sample_rate)

        # Ring buffer: 3 seconds of audio
        self.ring_buffer = RingBuffer(
            capacity_seconds=3.0,
            sample_rate=self.sample_rate,
        )

        # Feature extractor
        self.extractor = MelSpectrogramExtractor(cfg)

        # Temporal smoother
        self.smoother = TemporalSmoother(
            window_size=cfg.inference.smoothing_window,
            n_classes=cfg.data.n_classes,
        )

        # Load model
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = self._load_model(checkpoint_path)

        # Latest spectrogram for display
        self.latest_spec: Optional[np.ndarray] = None
        self._spec_lock = threading.Lock()

        # Latency tracking
        self.latest_latency_ms: float = 0.0

    def _load_model(self, checkpoint_path: str) -> AcousticCRNN:
        """Load model from checkpoint."""
        model = build_model(self.cfg).to(self.device)
        model.eval()

        if checkpoint_path and __import__("os").path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[Pipeline] Model loaded from {checkpoint_path}")
        else:
            print("[Pipeline] WARNING: No checkpoint found. Using random weights.")

        return model

    def start(self) -> None:
        """Start background capture and inference threads."""
        self._running = True
        threading.Thread(target=self._capture_loop, daemon=True,
                         name="audio-capture").start()
        threading.Thread(target=self._inference_loop, daemon=True,
                         name="inference").start()
        print("[Pipeline] Started: capture + inference threads running")

    def stop(self) -> None:
        """Stop both threads gracefully."""
        self._running = False
        print("[Pipeline] Stopped")

    def get_latest_spectrogram(self) -> Optional[np.ndarray]:
        """Get the most recently computed mel spectrogram (thread-safe)."""
        with self._spec_lock:
            return self.latest_spec.copy() if self.latest_spec is not None else None

    # ── Capture thread ─────────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """
        Continuously read from microphone into ring buffer.
        Runs in its own thread so it never blocks inference.
        """
        if not PYAUDIO_AVAILABLE:
            print("[Capture] pyaudio not available — live capture disabled")
            return

        CHUNK = int(0.1 * self.sample_rate)  # 100ms chunks
        p = pyaudio.PyAudio()

        try:
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=CHUNK,
            )
            print(f"[Capture] Microphone stream opened at {self.sample_rate}Hz")

            while self._running:
                try:
                    raw = stream.read(CHUNK, exception_on_overflow=False)
                    chunk = np.frombuffer(raw, dtype=np.float32)
                    self.ring_buffer.write(chunk)
                except Exception as e:
                    print(f"[Capture] Read error: {e}")
                    time.sleep(0.01)

        except Exception as e:
            print(f"[Capture] Failed to open mic: {e}")
        finally:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
            p.terminate()

    # ── Inference thread ───────────────────────────────────────────────────

    def _inference_loop(self) -> None:
        """
        Every 500ms, pull latest 1.28s from buffer, run model, push event.
        """
        cadence = self.cfg.inference.inference_cadence_ms / 1000.0
        vad_threshold = self.cfg.inference.vad_energy_threshold

        print("[Inference] Loop started")

        while self._running:
            loop_start = time.time()

            segment = self.ring_buffer.read_latest(self.segment_samples)

            if segment is None:
                time.sleep(cadence)
                continue

            # VAD gate — skip if silence
            rms = float(np.sqrt(np.mean(segment ** 2)))
            if rms < vad_threshold:
                time.sleep(cadence)
                continue

            try:
                event = self._run_inference(segment)
                if event is not None:
                    # Non-blocking put — drop if queue is full
                    try:
                        self.output_queue.put_nowait(event)
                    except queue.Full:
                        pass
            except Exception as e:
                print(f"[Inference] Error: {e}")

            # Record latency
            self.latest_latency_ms = (time.time() - loop_start) * 1000

            # Sleep remaining time
            elapsed = time.time() - loop_start
            sleep_time = max(0, cadence - elapsed)
            time.sleep(sleep_time)

    def _run_inference(self, waveform: np.ndarray) -> Optional[DetectionEvent]:
        """
        waveform → DetectionEvent

        Args:
            waveform: float32 numpy array of shape (n_samples,)

        Returns:
            DetectionEvent or None
        """
        t0 = time.time()

        # Extract features
        feature = self.extractor.extract_from_numpy(waveform)
        spec = torch.from_numpy(feature.mel_spec).float().unsqueeze(0)

        # Store for display
        with self._spec_lock:
            self.latest_spec = feature.mel_spec.copy()

        spec = spec.to(self.device)

        # Model inference
        with torch.no_grad():
            logits = self.model(spec)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        # Temporal smoothing
        smoothed_probs = self.smoother.update(probs)

        # Build event
        event = DetectionEvent.from_probabilities(
            probs=smoothed_probs,
            timestamp_ms=time.time() * 1000,
            snr_db=feature.snr_estimate_db,
            smoothed=True,
            source="live",
        )

        return event


# ─── File-based inference (for File Analyser page) ───────────────────────────

class FileInferencePipeline:
    """
    Classify a full audio file by sliding window.
    Returns a list of DetectionEvents — one per 1.28s segment.
    Used by the Streamlit File Analyser page.
    """

    def __init__(self, checkpoint_path: str, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.extractor = MelSpectrogramExtractor(cfg)
        self.smoother = TemporalSmoother(
            window_size=cfg.inference.smoothing_window,
            n_classes=cfg.data.n_classes,
        )

        # Load model
        model = build_model(cfg).to(self.device)
        model.eval()
        if __import__("os").path.exists(checkpoint_path):
            ck = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(ck["model_state_dict"])
        self.model = model

    def classify_file(self, file_path: str) -> list:
        """
        Classify an audio file in sliding windows.

        Args:
            file_path: path to .wav/.mp3/.flac file

        Returns:
            list of DetectionEvent, one per segment
        """
        import torchaudio

        waveform, sr = torchaudio.load(file_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.cfg.data.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, sr, self.cfg.data.sample_rate
            )
        wav = waveform.squeeze(0).numpy()

        n_seg = int(self.cfg.data.segment_length * self.cfg.data.sample_rate)
        hop = int(n_seg * (1 - self.cfg.data.overlap))

        events = []
        self.smoother.reset()

        for start in range(0, len(wav) - n_seg + 1, hop):
            segment = wav[start: start + n_seg]
            ts_ms = (start / self.cfg.data.sample_rate) * 1000

            feature = self.extractor.extract_from_numpy(segment, ts_ms)
            spec = torch.from_numpy(feature.mel_spec).float().unsqueeze(0).to(
                self.device
            )

            with torch.no_grad():
                logits = self.model(spec)
                probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

            smoothed = self.smoother.update(probs)
            event = DetectionEvent.from_probabilities(
                probs=smoothed,
                timestamp_ms=ts_ms,
                snr_db=feature.snr_estimate_db,
                smoothed=True,
                source="file",
            )
            events.append(event)

        return events