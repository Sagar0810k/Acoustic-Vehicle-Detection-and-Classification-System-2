"""
Single entry point for AVDCS.

Starts the FastAPI backend (uvicorn) and the Streamlit frontend as two
subprocesses, waits for the backend to become healthy, then opens the
frontend. Ctrl+C stops both cleanly.

Usage:
    python run.py
    python run.py --backend-port 8000 --frontend-port 8501
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))


def wait_for_backend(url: str, timeout: float = 30.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main():
    parser = argparse.ArgumentParser(description="Run AVDCS backend + frontend")
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument("--frontend-port", type=int, default=8501)
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="Bind address. Use 127.0.0.1 for local-only access (default), "
             "or 0.0.0.0 to allow access from other devices on your network.",
    )
    args = parser.parse_args()

    backend_url = f"http://localhost:{args.backend_port}"

    print(f"Starting backend on {backend_url} ...")
    backend_proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "backend.main:app",
            "--host", args.host, "--port", str(args.backend_port),
        ],
        cwd=ROOT,
    )

    frontend_proc = None
    try:
        if not wait_for_backend(f"{backend_url}/health", timeout=120.0):
            print("Warning: backend did not report healthy within timeout; "
                  "starting frontend anyway.")
        else:
            print("Backend is healthy.")

        frontend_url = f"http://localhost:{args.frontend_port}"
        print(f"Starting frontend at {frontend_url} ...")
        print(f"Once it's up, open this in your browser: {frontend_url}")
        frontend_env_url = backend_url
        frontend_proc = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "frontend/app.py",
                "--server.port", str(args.frontend_port),
                "--server.address", args.host,
            ],
            cwd=ROOT,
            env={"AVDCS_BACKEND_URL": frontend_env_url, **_current_env()},
        )

        # Wait on either process; if one dies, tear down the other.
        while True:
            if backend_proc.poll() is not None:
                print("Backend process exited.")
                break
            if frontend_proc.poll() is not None:
                print("Frontend process exited.")
                break
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        for proc in (frontend_proc, backend_proc):
            if proc:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def _current_env():
    return dict(os.environ)


if __name__ == "__main__":
    main()
