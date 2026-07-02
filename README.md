# AVDCS - Acoustic Vehicle Detection and Classification System

FastAPI backend + Streamlit frontend serving the CRNN model trained at DEAL, DRDO.

## Setup
```bash
pip install -r requirements.txt
```
This pins `tensorflow==2.18.0` and `keras==3.15.0`. The `keras` pin matters:
since TensorFlow 2.16+, `tensorflow` depends on a *separate* `keras` package
rather than bundling its own, and this model's saved files require Keras
**3.13+** to deserialize correctly (see Troubleshooting below). If you already
have an older `keras` installed, `pip install -r requirements.txt` may not
upgrade it on its own — see the troubleshooting note.

## Run
```bash
python run.py
```
This starts the backend (FastAPI/uvicorn, default port 8000), waits for it to
finish loading the model, then starts the frontend (Streamlit, default port
8501).

**First startup is slow** — expect 30-90 seconds. TensorFlow + the model are
loaded once, at backend startup, so the *first* prediction you make is fast.
Wait for `Model loaded and ready.` in the terminal before opening the app.
Once you see it, open **http://localhost:8501** in your browser (it does not
always open automatically).

By default both servers bind to `127.0.0.1` (localhost-only). To allow access
from other devices on your network:
```bash
python run.py --host 0.0.0.0
```

Custom ports:
```bash
python run.py --backend-port 8000 --frontend-port 8501
```

## Run components separately (e.g. for development)
```bash
uvicorn backend.main:app --reload --port 8000
AVDCS_BACKEND_URL=http://localhost:8000 streamlit run frontend/app.py
```

## API
- `GET  /health` - liveness check (only responds once the model has finished loading)
- `GET  /model/info` - config + headline metrics
- `GET  /model/metrics` - full per-class evaluation report
- `GET  /model/history` - training log (loss/accuracy per epoch)
- `GET  /classes` - supported vehicle classes
- `POST /predict` - multipart file upload -> classification result

## Project layout
```
avdcs/
├── artifacts/       model weights, config, metrics, training log
├── backend/         FastAPI inference API
├── frontend/
│   ├── app.py        entry point, sidebar navigation
│   ├── app_pages/     Home / Detect / Model / Dataset / About
│   │                  (named app_pages, not pages, so Streamlit doesn't
│   │                  auto-generate its own duplicate navigation)
│   └── utils/         API client, charts, formatting helpers
└── run.py           launches backend + frontend together
```

## Notes
- Preprocessing (`backend/preprocessing.py`) exactly mirrors the training
  notebook's pipeline: 16kHz mono -> RMS normalize -> pad/trim to 5s ->
  64-bin log-mel spectrogram -> z-score normalize using the saved
  norm_mean/norm_std from `artifacts/config.json`.
- Model: 96.83% test accuracy, 0.969 weighted F1 (see `artifacts/evaluation_results.json`).
- Per-epoch class sampling caps used in training: Bus capped at 1,500,
  Train capped at 1,000 (see the Dataset page in the app for the full
  imbalance-handling explanation).

## Troubleshooting

**`TypeError: ... Unrecognized keyword arguments passed to Dense: {'quantization_config': None}`**
The model was exported with a newer Keras than what's installed. Since
TensorFlow 2.16+, `pip install tensorflow` only guarantees a *minimum*
`keras` version as a dependency — if a compatible-but-older `keras` is
already installed, pip won't upgrade it automatically. Fix:
```bash
pip install --upgrade keras==3.15.0
python -c "import keras; print(keras.__version__)"   # confirm it prints 3.15.0
```
Then restart `python run.py`.

**`ReadTimeout` / prediction hangs on first upload**
The backend loads TensorFlow + the model once at startup (see "Run" above).
If you see this, the backend probably wasn't finished starting yet - wait for
`Model loaded and ready.` in its terminal before uploading audio.

**`NotADirectoryError: [WinError 267]` when running `run.py` on Windows**
Already fixed in this version (`run.py` resolves its own directory with
`os.path`, not by splitting on `/`). If you still see this, you're on an
older copy of the script - re-download.

**Duplicate sidebar navigation in the browser**
Fixed by naming the Streamlit pages folder `app_pages` instead of `pages`
(the latter is a reserved name that triggers Streamlit's own auto-generated
navigation on top of this app's custom one).
