"""
AVDCS — Single entry point
Run: python run.py
Starts FastAPI backend on port 8000, then Streamlit frontend on port 8501
Kill with Ctrl+C — both processes stop cleanly
"""

import sys
import time
import signal
import threading
import subprocess
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent
BACKEND   = ROOT / "backend" / "main.py"
FRONTEND  = ROOT / "frontend" / "app.py"
ARTIFACTS = ROOT / "artifacts"

BACKEND_PORT  = 8000
FRONTEND_PORT = 8501

# ── Color codes ───────────────────────────────────────────────────────────────
BLUE   = "\033[94m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def banner():
    print(f"""
{CYAN}{BOLD}
╔══════════════════════════════════════════════════════════════╗
║     AVDCS — Acoustic Vehicle Detection & Classification      ║
║              DEAL · DRDO · Dehradun                          ║
╚══════════════════════════════════════════════════════════════╝
{RESET}""")

def check_artifacts():
    """Verify required artifact files exist"""
    required = ["config.json", "evaluation_results.json", "training_log.csv"]
    model_files = ["vehicle_crnn.keras", "vehicle_crnn.h5"]

    print(f"{BLUE}[CHECK]{RESET} Verifying artifacts...")

    missing = []
    for f in required:
        path = ARTIFACTS / f
        if not path.exists():
            missing.append(str(f))
        else:
            print(f"  {GREEN}✓{RESET} {f}")

    model_found = any((ARTIFACTS / m).exists() for m in model_files)
    if model_found:
        for m in model_files:
            if (ARTIFACTS / m).exists():
                print(f"  {GREEN}✓{RESET} {m} (model)")
                break
    else:
        print(f"  {YELLOW}⚠{RESET}  No model file found — running in demo mode")
        print(f"      Place vehicle_crnn.keras or vehicle_crnn.h5 in artifacts/")

    if missing:
        print(f"\n  {RED}✗  Missing required files: {missing}{RESET}")
        print(f"  Place them in: {ARTIFACTS}/")
        sys.exit(1)

    print(f"  {GREEN}All checks passed{RESET}\n")

def wait_for_backend(timeout=30):
    """Poll until backend is ready"""
    import urllib.request
    import urllib.error

    url = f"http://localhost:{BACKEND_PORT}/health"
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(0.5)
    return False

def run_backend():
    """Start FastAPI backend via uvicorn"""
    cmd = [
        sys.executable, "-m", "uvicorn",
        "backend.main:app",
        "--host", "0.0.0.0",
        "--port", str(BACKEND_PORT),
        "--log-level", "warning"
    ]
    return subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

def run_frontend():
    """Start Streamlit frontend"""
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(FRONTEND),
        "--server.port", str(FRONTEND_PORT),
        "--server.address", "0.0.0.0",
        "--server.headless", "true",
        "--theme.base", "dark",
        "--theme.backgroundColor", "#0A0E1A",
        "--theme.primaryColor", "#00D4FF",
        "--theme.secondaryBackgroundColor", "#0F1629",
        "--theme.textColor", "#E2E8F0",
        "--browser.gatherUsageStats", "false",
    ]
    return subprocess.Popen(
        cmd,
        cwd=ROOT,
        text=True,
        bufsize=1
    )

def log_backend(proc):
    """Stream backend logs to console with prefix"""
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            print(f"  {BLUE}[API]{RESET} {line}")

def main():
    banner()
    check_artifacts()

    processes = []

    def cleanup(sig=None, frame=None):
        print(f"\n{YELLOW}[STOP]{RESET} Shutting down...")
        for p in processes:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()
        print(f"{GREEN}[DONE]{RESET} All processes stopped. Goodbye.\n")
        sys.exit(0)

    signal.signal(signal.SIGINT,  cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    # ── Start backend ──────────────────────────────────────────────
    print(f"{BLUE}[START]{RESET} Starting FastAPI backend on port {BACKEND_PORT}...")
    backend_proc = run_backend()
    processes.append(backend_proc)

    # Stream backend logs in background thread
    log_thread = threading.Thread(target=log_backend, args=(backend_proc,), daemon=True)
    log_thread.start()

    # Wait for backend to be healthy
    print(f"{BLUE}[WAIT]{RESET}  Waiting for backend to be ready...", end="", flush=True)
    if wait_for_backend(timeout=45):
        print(f"  {GREEN}ready{RESET}")
    else:
        print(f"  {YELLOW}timeout (continuing anyway){RESET}")

    # ── Start frontend ─────────────────────────────────────────────
    print(f"{BLUE}[START]{RESET} Starting Streamlit frontend on port {FRONTEND_PORT}...")
    frontend_proc = run_frontend()
    processes.append(frontend_proc)

    # ── Ready ──────────────────────────────────────────────────────
    time.sleep(2)
    print(f"""
{GREEN}{BOLD}╔══════════════════════════════════════════════════╗
║              AVDCS is running                    ║
╠══════════════════════════════════════════════════╣
║  Dashboard  →  http://localhost:{FRONTEND_PORT}        ║
║  API        →  http://localhost:{BACKEND_PORT}          ║
║  API Docs   →  http://localhost:{BACKEND_PORT}/docs     ║
╠══════════════════════════════════════════════════╣
║  Press Ctrl+C to stop                            ║
╚══════════════════════════════════════════════════╝
{RESET}""")

    # ── Keep alive — watch both processes ─────────────────────────
    try:
        while True:
            if backend_proc.poll() is not None:
                print(f"{RED}[ERROR]{RESET} Backend exited unexpectedly")
                cleanup()
            if frontend_proc.poll() is not None:
                print(f"{RED}[ERROR]{RESET} Frontend exited unexpectedly")
                cleanup()
            time.sleep(2)
    except KeyboardInterrupt:
        cleanup()

if __name__ == "__main__":
    main()