# AVDCS — Study Notes

**AVDCS** = Acoustic Vehicle Detection and Classification System.
B.Tech internship project at **DEAL, DRDO, Dehradun**. Classifies the type of vehicle
present in a short audio clip into one of 8 categories.

---

## 1. Project at a glance

| Item | Value |
|---|---|
| Input | Audio clip (wav/mp3/flac/ogg/m4a), ~5 seconds |
| Output | One of 8 classes + confidence + full probability ranking |
| Classes | Airplane, Bicycle, Bus, Car, Helicopter, Motorcycle, Train, Truck |
| Model | CRNN = 3× Conv2D blocks + 2× BiLSTM + Dense head, 8-way softmax |
| Input to model | `(64, 157, 1)` log-mel spectrogram (mel bins × time frames × channel) |
| Test accuracy | **96.83%** (0.9683), weighted F1 **0.969**, macro F1 **0.935** |
| Test set | 1,418 clips |
| Stack | Training: Colab/TensorFlow 2.20/Keras. Serving: FastAPI + TensorFlow 2.18/Keras 3.15 + Streamlit + Plotly + librosa |
| Entrypoint | `python run.py` → backend on `:8000`, frontend on `:8501` |

**System flow:**

```
Colab notebook (training)
   dataset → audit → split → preprocess/augment → CRNN training → evaluation
                                      ↓
                              artifacts/ (model, config, metrics, log)
                                      ↓
FastAPI backend (loads model once at startup)
   /predict → temp file → preprocess → model.predict → ranked probabilities
                                      ↓
Streamlit frontend (HTTP client) → Detect / Model / Dataset / Home / About
```

There are **two distinct worlds** in this repo: the notebook is how the model was
*created*, and `backend/` + `frontend/` are how it is *served*. The dataset is not
in the repo — only the exported artifacts are.

---

## 2. Concepts notes

### Audio / signal processing

- **Sample rate (16 kHz):** number of waveform samples per second. Everything is
  resampled to 16 kHz so all clips share a common time scale; 5 s → 80,000 samples.
- **Mono:** collapse stereo to one channel; the model expects a single channel.
- **RMS normalization:** scale the waveform so its root-mean-square amplitude is
  0.1 (`y *= 0.1/rms`). Makes loudness consistent so the model doesn't key on
  volume. Guarded with `rms > 1e-8` to avoid division by zero on silence.
- **Pad / trim:** shorter clips get zero-padded at the end, longer clips are
  truncated to exactly 80,000 samples. Fixed length is required for a fixed-size
  model input.
- **STFT / mel spectrogram:** `librosa.feature.melspectrogram` with `n_fft=1024`
  (window size), `hop_length=512` (step between windows), `n_mels=64` (compressed
  frequency bands on the perceptual mel scale). Result: 64 × 157 for a 5 s clip.
- **Log-mel:** `power_to_db(mel, ref=np.max)` converts power to decibels, mimicking
  human loudness perception and compressing the dynamic range. This 2D array is
  treated as an "image" the CNN can read.
- **Z-score normalization:** `(log_mel - norm_mean) / (norm_std + 1e-8)`, with
  `norm_mean = -34.43`, `norm_std = 14.29`, computed **once from the training set
  only**. Applying it at both training and inference keeps the input distribution
  identical. Computing it from all data would leak test information.
- **Channel/batch dims:** `(64,157)` → `[..., None]` → `(64,157,1)` →
  `x[None, ...]` → `(1,64,157,1)` for `model.predict`.

### Machine learning / deep learning

- **CRNN (Convolutional Recurrent Neural Network):** CNN blocks extract local
  time-frequency patterns (engine timbre, rotor harmonics), BiLSTM layers model
  how those patterns evolve over time. Best of both worlds for audio.
- **Conv block:** `Conv2D(3×3) → BatchNormalization → ReLU → MaxPool(2×2) → Dropout(0.3)`.
  Filters: 32 → 64 → 128. L2 regularization `1e-4` on kernels.
- **Permute + Reshape:** after the conv blocks the tensor is
  `(freq, time, channels)`. `Permute((2,1,3))` makes it `(time, freq, channels)`,
  then `Reshape((time, freq*channels))` collapses frequency and channels into
  features so each time frame is one RNN step.
- **BiLSTM:** 2 stacked layers, 128 units each, dropout 0.4. Bidirectional reads
  the sequence forwards and backwards, capturing past and future context.
- **Head:** Dense(64) + BatchNorm + ReLU + Dropout(0.5) → Dense(8, softmax).
- **Loss:** `sparse_categorical_crossentropy` because labels are integer indices
  (0–7), not one-hot vectors.
- **Optimizer / schedule:** Adam at `1e-3`; LR halved by `ReduceLROnPlateau`
  (patience 4 on val_loss, min 1e-6); final LR `1.56e-05`.
- **Overfitting controls:** dropout at three levels, BatchNorm, L2, early stopping
  (patience 8 on val_accuracy), best-checkpoint saving, augmentation.
- **Class imbalance:** raw data is dominated by Bus (4,221) and Train (2,552),
  while Car (230) and Truck (265) are rare. Handled with:
  1. Stratified 70/15/15 split (keeps class proportions in each split).
  2. `sklearn.compute_class_weight('balanced')` — rarer classes get larger loss weight.
  3. Per-epoch subsampling caps: Bus ≤ 1,500, Train ≤ 1,000, randomly redrawn each
     epoch (so no data is permanently discarded).
  4. Heavier augmentation for smaller classes.
- **Augmentation:**
  - `audiomentations`: PitchShift, TimeStretch, AddGaussianNoise, Shift.
  - Tiers: light (Bus, Train), medium (Airplane, Bicycle, Motorcycle, Helicopter),
    heavy (Car, Truck).
  - **SpecAugment:** randomly masks small frequency (≤4 bins) and time (≤10 frames)
    blocks with the spectrogram mean, with probability `p=0.5`.
  - Applied only during training; validation/test are clean.
- **Metrics:**
  - Accuracy = correct/total. Misleading here because Bus+Train dominate the test set.
  - Precision = of predicted positives, how many were right (low Truck precision →
    false positives).
  - Recall = of actual positives, how many were found.
  - F1 = harmonic mean of precision and recall.
  - **Macro avg** = average over classes equally (0.935) — better indicator of
    performance on rare classes.
  - **Weighted avg** = average weighted by support (0.969) — dominated by big classes.
  - Confusion matrix shows exactly which classes get confused (Truck ↔ Bus/Car).

### Serving / software concepts

- **FastAPI:** Python web framework; automatic validation, OpenAPI docs, async support.
- **Uvicorn:** ASGI server that runs the FastAPI app.
- **Startup event:** loads TensorFlow + model once when the server boots (30–90 s
  cold start) so the first user prediction is fast and doesn't hit a 60 s timeout.
- **Singleton + threading lock:** module-level `_model` cached; double-checked
  locking prevents two threads loading the model simultaneously.
- **CORS middleware:** allows the Streamlit app on a different port to call the API.
- **Multipart upload:** `POST /predict` receives file bytes; extension allowlist +
  25 MB size cap; bytes written to a `NamedTemporaryFile`, then deleted in `finally`.
- **Streamlit:** reruns the script on every interaction; sidebar radio implements
  navigation. Folder is named `app_pages` (not `pages`) so Streamlit does not also
  auto-generate a second navigation menu.
- **Plotly:** interactive charts (probability bars, training/loss curves, F1 bars).
- **`run.py` orchestration:** starts both processes with `subprocess.Popen`, polls
  `/health` (up to 120 s), starts frontend with `AVDCS_BACKEND_URL` env var, monitors
  both, and terminates/kills them on exit or Ctrl+C.
- **Keras formats:** `.keras` is the modern zip-based format (needs Keras 3.13+ to
  load this model); `.h5` is the legacy fallback.

---

## 3. File-by-file notes

### Root

| File | Role |
|---|---|
| `README.md` | Setup, run, API list, project layout, Keras-version troubleshooting, headline results. |
| `requirements.txt` | Pinned deps: fastapi 0.115.0, uvicorn 0.30.6, python-multipart 0.0.9, tensorflow 2.18.0, librosa 0.10.2.post1, numpy 1.26.4, streamlit 1.38.0, plotly 5.24.0, requests 2.32.3. |
| `run.py` | Launcher. Argparse: `--backend-port` 8000, `--frontend-port` 8501, `--host` 127.0.0.1. `wait_for_backend()` polls `/health`. Starts uvicorn + streamlit, cleans up with SIGTERM then kill. |
| `.python-version` | Declares Python 3.11.9 (training notebook actually ran on 3.12.13). |
| `end to end work .ipynb` | 76-cell Colab notebook: setup → Drive/Kaggle download → dataset audit (9,448 files) → config → split → preprocessing → norm stats → visualization → augmentation → dataset pipeline → CRNN → training loop → evaluation → 8 plots → export zip. |

### `artifacts/`

| File | Role |
|---|---|
| `config.json` | All constants + class mappings + norm stats + input shape + export date + test accuracy. Single source of truth shared by training and serving. |
| `evaluation_results.json` | Overall accuracy, full sklearn classification report, checkpoint path, test set size (1,418). |
| `training_log.csv` | 36 epochs: `epoch, train_loss, train_acc, val_loss, val_acc, lr, elapsed_s, is_best`. Best val_acc 0.9718 (epochs 28/31/35). |
| `test_predictions.npz` | Raw `y_true`, `y_pred`, `y_pred_probs` for inspecting individual failures. |
| `vehicle_crnn.keras`, `vehicle_crnn.h5` | Trained model in two formats. |

### `backend/`

| File | Key contents |
|---|---|
| `__init__.py` | Empty. |
| `model_loader.py` | `ARTIFACTS_DIR`; module-level `_model`, `_config`, `_lock`; `get_config()` (lazy JSON load), `get_model()` (double-locked lazy load, `.keras` then `.h5` fallback, TensorFlow imported lazily), `get_evaluation_results()`, `get_training_log_path()`. |
| `preprocessing.py` | `load_audio`, `resample_audio`, `rms_normalize`, `pad_or_trim`, `compute_log_mel`, `preprocess_file` (full pipeline + norm stats + defensive time-frame pad/trim to 157), `to_model_input` (adds channel + batch dims, float32). Explicitly mirrors the notebook. |
| `inference.py` | `predict_file()` → preprocess → `model.predict` → ranked list of `{"class", "probability"}` → dict with `predicted_class`, `confidence`, `probabilities`, `inference_time_ms`, `spectrogram_shape`. Also `get_spectrogram_for_visualization()` (unused by API). |
| `main.py` | FastAPI app, CORS `*`, startup model load. Routes: `GET /health`, `/classes`, `/model/info`, `/model/metrics`, `/model/history` (CSV→JSON with numeric casting), `POST /predict` (extension/size validation, temp file, cleanup, 500 on failure). |

### `frontend/`

| File | Key contents |
|---|---|
| `app.py` | `st.set_page_config`, sidebar radio over `PAGES` dict, calls `PAGES[choice].render()`. |
| `app_pages/home.py` | Health check, backend status, test accuracy, class count, "what this does", class grid, getting-started links. |
| `app_pages/detect.py` | Upload widget (5 formats), audio player, Classify button, `api_client.predict`, success banner, class icon, probability bar chart, raw JSON expander. |
| `app_pages/model.py` | Overview metrics, training/accuracy curves, loss curves, best-epoch caption, per-class F1 chart, metrics table, weighted-average caption. |
| `app_pages/dataset.py` | Test-set distribution bar chart, class-imbalance explanation (caps + class weights), 5-step preprocessing description. |
| `app_pages/about.py` | Static project description, architecture, classes, result, stack, structure. |
| `utils/api_client.py` | `BACKEND_URL` from `AVDCS_BACKEND_URL` (default `http://localhost:8000`), timeouts 30/60 s, `APIError`, `_get()`, `health_check()`, getters for info/metrics/history/classes, `predict()` multipart POST. |
| `utils/charts.py` | `probability_bar_chart`, `training_curves_chart`, `loss_curves_chart`, `per_class_f1_chart`, `spectrogram_heatmap` (last one unused). |
| `utils/helpers.py` | Emoji map per class, `class_icon`, `confidence_label` (≥0.90 very high, ≥0.70 high, ≥0.50 moderate, else low), `format_pct`, `format_seconds`. |
| `.streamlit/config.toml` | Minimal toolbar, usage stats off. |

---

## 4. Numbers worth memorizing

- 8 classes; index order: Airplane 0, Bicycle 1, Bus 2, Car 3, Helicopter 4,
  Motorcycle 5, Train 6, Truck 7 (folders: `Bics`, `bus`, `Cars`, `Motocycles`).
- Dataset: 9,448 WAV files → 70% train / 15% val / 15% test (test = 1,418).
- Per-class counts: Airplane 673, Bicycle 617, Bus 4,221, Car 230, Helicopter 353,
  Motorcycle 537, Train 2,552, Truck 265.
- Audio: 16 kHz, 5.0 s, 80,000 samples; mel 64 bins, n_fft 1024, hop 512 → 157 frames.
- Norm stats: mean −34.43, std 14.29.
- Model: conv 32/64/128, 2 BiLSTM × 128 units, Dense 64, dropouts 0.3/0.4/0.5,
  L2 1e-4, Adam 1e-3, batch 32, max 50 epochs, stopped at 36, best val_acc 0.9718.
- Results: accuracy 0.9683, macro F1 0.935, weighted F1 0.969.
- Worst classes: Truck F1 0.809 (precision 0.720), Helicopter F1 0.895, Motorcycle 0.908.
  Best: Bus F1 0.995, Bicycle 0.989, Car 0.971 (but only 34 test samples).

---

## 5. Viva / interview Q&A

**Q1. What is AVDCS and what problem does it solve?**
A: A deep-learning system that identifies vehicle type from audio alone, built at
DEAL, DRDO. It turns a short audio clip into a class label among 8 categories,
useful for traffic monitoring and acoustic surveillance.

**Q2. Which classes, and why are they ordered that way?**
A: Airplane, Bicycle, Bus, Car, Helicopter, Motorcycle, Train, Truck. The raw
folder names (`Bics`, `bus`, `Cars`, `Motocycles`) are messy, so the notebook sorts
classes alphabetically by *display name* to get a deterministic class index order,
stored in `config.json`.

**Q3. Why a log-mel spectrogram instead of raw waveform?**
A: Raw waveform is a high-dimensional 1D signal with no explicit time-frequency
structure. A log-mel spectrogram is a 2D time-frequency representation on a
perceptual scale, which convolutional layers can read like an image, and the log
compression matches how humans perceive loudness.

**Q4. Explain the preprocessing pipeline in order.**
A: Load mono with native rate → resample to 16 kHz → RMS-normalize to 0.1 →
pad/trim to 80,000 samples (5 s) → 64-bin log-mel with n_fft 1024/hop 512 →
z-score with saved mean/std → defensively pad/trim time axis to 157 frames →
add channel and batch dims. `backend/preprocessing.py` must match the notebook
exactly or accuracy silently degrades.

**Q5. What is RMS normalization and why is it needed?**
A: It scales the waveform so its root-mean-square level is a fixed target (0.1).
It prevents the model from using recording loudness as a shortcut. A guard avoids
division by zero for silent clips.

**Q6. What if an uploaded clip is shorter or longer than 5 seconds?**
A: Shorter clips are zero-padded at the end; longer clips are truncated to the
first 80,000 samples. The STFT can also produce an off-by-one frame count, so
`preprocess_file` pads/trims the time axis to exactly 157 frames.

**Q7. How are normalization statistics computed, and why only from training data?**
A: They are the mean and standard deviation of all training-set spectrograms
(−34.43 and 14.29). Using validation/test data would leak information from the
evaluation set into training and inflate reported accuracy.

**Q8. How did you handle class imbalance?**
A: Four measures: stratified splits; `compute_class_weight('balanced')` so rare
classes contribute more to the loss; per-epoch caps of 1,500 for Bus and 1,000 for
Train, resampled each epoch; and stronger augmentation for smaller classes.

**Q9. Why resample majority classes every epoch instead of dropping them once?**
A: Capping once would permanently throw away data. Randomly drawing a different
subset each epoch exposes the model to the full majority-class pool over training
while keeping each epoch balanced.

**Q10. What augmentations were used?**
A: Waveform-level `audiomentations` (pitch shift, time stretch, Gaussian noise,
time shift) with light/medium/heavy intensity by class size, plus probabilistic
SpecAugment masking on the spectrogram. Validation and test clips are unaugmented.

**Q11. What is a CRNN and why is it suitable here?**
A: Convolutional Recurrent Neural Network. CNNs learn local time-frequency
patterns (e.g., harmonic structure of an engine); BiLSTMs then model temporal
evolution of those patterns. Audio classification benefits from both.

**Q12. What does the Permute + Reshape step do?**
A: Conv outputs are `(freq, time, channels)`. We permute to `(time, freq, channels)`
and reshape to `(time, freq×channels)` so the RNN iterates over time steps with
the remaining dimensions as features.

**Q13. What are the model's key hyperparameters?**
A: Conv filters 32/64/128 with 3×3 kernels, 2×2 max pooling, dropout 0.3; two
BiLSTM layers of 128 units with dropout 0.4; Dense 64 with dropout 0.5; L2 1e-4;
Adam 1e-3; sparse categorical crossentropy; batch 32; softmax output of 8.

**Q14. Why `sparse_categorical_crossentropy`?**
A: Labels are stored as integer class indices (0–7), not one-hot vectors, so the
sparse variant avoids manual one-hot encoding while computing the same loss.

**Q15. How was overfitting controlled?**
A: BatchNorm, dropout at three stages, L2 regularization, augmentation, early
stopping (patience 8 on val accuracy), learning-rate reduction on plateau, and
saving only the best checkpoint.

**Q16. How was the data split?**
A: Stratified `train_test_split`: first 70/30 train vs temp, then temp split 50/50
into validation and test, so final proportions are 70/15/15 with balanced classes.

**Q17. What results did you get?**
A: 96.83% accuracy on 1,418 test clips, weighted F1 0.969, macro F1 0.935. Best
validation accuracy 0.9718 around epoch 28–35 of 36 epochs.

**Q18. Why report macro F1 when accuracy is already 96.8%?**
A: The test set is imbalanced (634 Bus, 383 Train vs 34 Car, 39 Truck). Accuracy is
dominated by large classes; macro F1 weights every class equally and reveals weak
performance on rare classes.

**Q19. Which class was hardest and why?**
A: Truck — F1 0.809 with precision 0.720, meaning many false positives. Likely
causes: only 265 training samples and acoustic similarity to Bus/Car. Helicopter
and Motorcycle also have low precision (0.836/0.849).

**Q20. How does the backend serve the model efficiently?**
A: A module-level singleton loads the model once in FastAPI's startup event.
`get_model()` uses a double-checked threading lock. Requests reuse the loaded
model, so inference is fast and the frontend's 60-second timeout is safe.

**Q21. List the API endpoints.**
A: `GET /health`, `/classes`, `/model/info`, `/model/metrics`, `/model/history`,
and `POST /predict` (multipart file upload).

**Q22. What happens in `POST /predict`?**
A: Validate extension (wav/mp3/flac/ogg/m4a) and size (≤25 MB), write bytes to a
temporary file with the original suffix, call `inference.predict_file`, attach the
filename to the response, and delete the temp file in `finally`. Failures become
HTTP 500; bad input becomes 400.

**Q23. Why both `.keras` and `.h5` model files?**
A: `.keras` is the modern Keras 3 format and is loaded first; `.h5` is a legacy
fallback if the primary load fails. The saved model requires Keras 3.13+ to
deserialize.

**Q24. How do frontend and backend communicate?**
A: `utils/api_client.py` wraps `requests` calls to `AVDCS_BACKEND_URL` (default
`http://localhost:8000`, set by `run.py`). Pages never call HTTP directly and
translate connection errors into a uniform `APIError`.

**Q25. Why is the folder called `app_pages` instead of `pages`?**
A: Streamlit auto-discovers a `pages/` folder and would build a duplicate
navigation menu. A differently named folder is imported manually from `app.py`,
giving full control over navigation.

**Q26. What does `run.py` do?**
A: Starts uvicorn and Streamlit as subprocesses, waits for `/health` (up to 120 s),
launches the frontend with the backend URL in its environment, monitors both
processes, and terminates them on exit or Ctrl+C.

**Q27. What would you improve next?**
A: Colab-free training script, dataset checksums/dedup check across splits, expose
the spectrogram visualization endpoint in the UI, add authentication/rate limiting,
batch prediction, and fix the missing Keras pin in `requirements.txt`.

---

## 6. Issues, gaps and caveats

1. **Dataset is not in the repo.** Retraining requires the external Kaggle dataset
   (`janboubiabderrahim/vehicle-sounds-dataset`, ~7 GB), Kaggle credentials, and
   Google Drive/Colab. Notebook paths are hardcoded to
   `/content/drive/MyDrive/vehicle_project` and `/content/vehicle_sounds`.

2. **`requirements.txt` does not actually pin Keras**, despite the README claiming
   it pins `keras==3.15.0`. TensorFlow 2.18 pulls its own Keras version, which may
   be older than 3.13 and fail to load `vehicle_crnn.keras`. Adding `keras==3.15.0`
   to requirements would make setup match the documentation.

3. **Training environment ≠ serving environment.** The notebook ran Python 3.12.13,
   TensorFlow 2.20.0, NumPy 2.0.2, librosa 0.11.0; serving pins Python 3.11.9,
   TensorFlow 2.18.0, NumPy 1.26.4, librosa 0.10.2. Retraining would need care to
   keep preprocessing identical.

4. **Notebook is not a clean reproducible script.** It uses `!pip install`, Google
   Drive mounts, `files.download()`, and reconstructs `training_log.csv` from
   printed output by hand. Several artifacts (`audit.csv`, `manifest.csv`, split
   CSVs, plots) live only on Drive, not in this repo.

5. **Defined-but-unused callbacks:** `ModelCheckpoint`, `EarlyStopping` and
   `ReduceLROnPlateau` are created, but the manual epoch loop implements stopping,
   LR reduction and checkpointing itself with plain Python. The `BUS_CAP_PER_EPOCH`
   constant is also unused.

6. **Broad exception fallback in `get_model()`:** `except Exception` around the
   `.keras` load will silently swallow any error (including a genuinely corrupt
   model) and try `.h5`; a bad `.h5` then produces a confusing failure.

7. **Permissive CORS and no auth/rate limiting** (`allow_origins=["*"]`). Fine for a
   localhost demo, not for a public deployment. `/predict` is unauthenticated and
   processes one file at a time.

8. **Dead / unexposed features:** `get_spectrogram_for_visualization()` in
   `inference.py` and `spectrogram_heatmap()` in `charts.py` exist but no API route
   or page uses them. `helpers.format_seconds()` and `api_client.get_classes()` are
   also unused; `/classes` is never called by the UI (Home uses `/model/info`).

9. **Repeated health checks:** every Streamlit page calls `/health` on each rerun,
   adding HTTP round-trips to every interaction.

10. **Evaluation caveat:** the small test supports for Car (34) and Truck (39) make
    their metrics noisy; a single misclassification swings F1 noticeably. Also,
    duplicate/near-duplicate clips across splits were never explicitly checked.

11. **Terminology nit:** the system is described as a *vehicle* detector but
    includes aircraft classes, so "transport/sound-source classification" would be
    more precise.

---

## 7. Quick command reference

```bash
pip install -r requirements.txt      # add keras==3.15.0 if loading fails
python run.py                        # both servers, localhost
python run.py --host 0.0.0.0          # allow other devices on the network
python run.py --backend-port 8000 --frontend-port 8501

# Development, separately:
uvicorn backend.main:app --reload --port 8000
AVDCS_BACKEND_URL=http://localhost:8000 streamlit run frontend/app.py
```

Wait for `Model loaded and ready.` in the terminal, then open
`http://localhost:8501` (the browser tab does not always open automatically).
