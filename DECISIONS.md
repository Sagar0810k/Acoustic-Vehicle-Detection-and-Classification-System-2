# AVDCS — Why Each Step Was Taken

**Companion to `AVDCS_Notes.pdf`.** This document explains the reasoning behind the
design choices in the project: what problem each step solved, what other approaches
were available, and why the chosen approach was preferable for this project.

> **Note:** The notebook does not contain a formal decision log. The rationale below
> is reconstructed from the code, the artifacts, and standard ML/software practice.
> Treat the "alternatives" as options that existed at the time, not as experiments
> the author necessarily ran.

---

## 1. Dataset and data preparation

### 1.1 Choosing the dataset

**Context:** The model needs examples of vehicle sounds across all 8 target classes.

**Decision:** Use the Kaggle *vehicle-sounds-dataset* (~7 GB, 9,448 WAV files),
downloaded once to Google Drive and extracted to the fast local `/content` disk for training.

**Other approaches available:**
- Record sounds manually with a phone or USB microphone.
- Use a general audio event dataset such as AudioSet or ESC-50 and filter to vehicle tags.
- Use synthesized/simulated vehicle sounds.

**Why this was better:** The Kaggle dataset already contains all 8 required classes
with real recordings and consistent folder-based labels, so it removes months of
manual collection and gives enough samples per class to train from scratch. Saving
the zip on Drive avoids re-downloading 7 GB in every Colab session, while extracting
to `/content` gives fast I/O during training. The trade-off is dependence on an
external dataset and hardcoded Colab/Drive paths — the dataset is not in the repo.

---

### 1.2 Keeping all 8 classes and cleaning the names

**Context:** Raw folder names are inconsistent: `bus`, `Bics`, `Cars`, `Motocycles`.

**Decision:** Keep all 8 classes, map them to clean display names, and sort
alphabetically by *display name* to produce a stable class-index order stored in `config.json`.

**Other approaches available:**
- Use the raw folder names directly as labels.
- Drop the rare classes (Car, Truck) to simplify the problem.
- Assign indices in folder-listing order.

**Why this was better:** Clean names make the UI and reports readable, and sorting by
display name makes the index mapping deterministic and identical between the
notebook and the backend. Dropping rare classes would raise headline accuracy but
defeat the purpose of a general vehicle classifier. Folder-listing order is not
guaranteed across systems, which would silently scramble predictions at inference.

---

### 1.3 Resampling to 16 kHz, mono

**Context:** Source files have different native sample rates; some may be stereo.

**Decision:** Resample every clip to 16 kHz and force mono with `librosa.load(..., mono=True)`.

**Other approaches available:**
- Keep native sample rates and let the model handle variable-length inputs.
- Resample to a higher rate such as 44.1 kHz or 48 kHz.
- Keep stereo as two channels.

**Why this was better:** A fixed sample rate makes time frames comparable across all
clips and keeps the spectrogram size fixed. 16 kHz captures everything needed here —
vehicle sounds are dominated by low/mid frequencies below 8 kHz — while halving data
volume versus 44.1 kHz, which speeds up training and inference. Mono removes
redundant channels because the classification signal is spectral content, not spatial
position. The cost is loss of high-frequency detail, which is irrelevant for these classes.

---

### 1.4 RMS loudness normalization

**Context:** Recordings were made with different microphones and distances, so their
volume levels vary wildly.

**Decision:** Scale each waveform to a target RMS of 0.1 before computing features.

**Other approaches available:**
- No loudness normalization.
- Peak normalization (scale so max amplitude = 1).
- Per-specimen normalization after the spectrogram (e.g., divide each spectrogram by its own max).

**Why this was better:** Without normalization, the model can learn "loud = Truck"
instead of the actual sound signature, which fails on new recordings. Peak
normalization is fragile because one click or transient spike can dominate the
scale; RMS uses the whole clip and is more robust. Normalizing the waveform *before*
the log-mel keeps the dB scale consistent with the saved global mean/std. A guard
(`rms > 1e-8`) prevents division by zero on silent files.

---

### 1.5 Fixed 5-second pad/trim

**Context:** Clips have wildly different durations (the audit showed this explicitly).

**Decision:** Pad short clips with zeros and truncate long clips to exactly 80,000 samples.

**Other approaches available:**
- Use variable-length inputs with padding masks and dynamic RNN lengths.
- Take several random 5-second crops per clip at training time.
- Keep only clips that are already close to 5 seconds.

**Why this was better:** A fixed shape gives a fixed model input `(64, 157, 1)`,
simple batching, and a reproducible preprocessing contract shared by training and
serving. Random cropping would add variety but changes the inference contract and
can cut off the informative part of a short clip. Discarding off-duration clips
would waste data. The trade-off is that very long clips lose information after 5 s
and very short clips contain zeros — acceptable because vehicle sounds are usually
recognizable within a few seconds. A defensive time-axis pad/trim to 157 frames
handles STFT off-by-one cases.

---

### 1.6 Log-mel spectrogram as the model input

**Context:** Raw audio is a 1D waveform; the model needs a representation that exposes
time and frequency structure.

**Decision:** Convert to a 64-bin log-mel spectrogram and treat it as an image-like
2D input.

**Other approaches available:**
- Feed raw waveform samples directly to a 1D CNN.
- Use an ordinary linear STFT spectrogram.
- Use MFCCs (classic speech features).
- Use a learnable frontend trained end-to-end.

**Why this was better:** A log-mel spectrogram matches human hearing (mel scale) and
compresses large dynamic ranges with the log transform, making engine and rotor
harmonics easy for convolutions to see. Compared with a linear STFT, mel binning
reduces dimensionality from 512 frequency bins to 64 while keeping perceptually
important bands. MFCCs discard absolute energy information that helps distinguish
loud vehicles, and a learned frontend needs far more data. Raw-waveform 1D CNNs can
work but usually need much larger networks. The trade-off is that STFT parameters
become a fixed part of the pipeline that must match exactly at inference.

---

### 1.7 Spectrogram parameters (64 mel, n_fft 1024, hop 512)

**Context:** The STFT resolution controls the trade-off between time and frequency detail.

**Decision:** 64 mel bins, `n_fft=1024`, `hop_length=512`, giving 157 time frames for 5 s at 16 kHz.

**Other approaches available:**
- Larger FFT (2048/4096) for finer frequency resolution.
- Smaller hop (256) for finer time resolution.
- More mel bins (128).

**Why this was better:** 1024 samples at 16 kHz is a 64 ms window — enough to
resolve the low-frequency harmonics of engines and rotors — while 512 hop gives a
32 ms step, enough to follow changes over time. This yields a compact 64×157 map
that trains quickly on a T4. Larger FFT/hop settings produce bigger tensors and more
computation without adding class-discriminative information for these sounds.
The settings are saved in `config.json` so serving cannot drift from training.

---

### 1.8 Z-score normalization using training-set statistics

**Context:** Raw dB spectrograms have a large mean offset and variable spread.

**Decision:** Compute `norm_mean` and `norm_std` from the training split only and apply
the same transform everywhere.

**Other approaches available:**
- No normalization.
- Normalize each clip independently (per-sample mean/std).
- Min-max scaling to [0, 1].
- Compute statistics over the entire dataset.

**Why this was better:** Centering and scaling speeds up convergence and stabilizes
BatchNorm/dropout training. Using *training-only* statistics avoids leaking
information from validation/test into training. Applying the same fixed statistics
at inference reproduces exactly what the model saw during training — per-sample
normalization would erase absolute loudness cues and create a train/serve mismatch.
Min-max is sensitive to outliers; z-score is not. Saved values (−34.43, 14.29) live in
`config.json` and are used by `backend/preprocessing.py`.

---

## 2. Splitting and handling class imbalance

### 2.1 Stratified 70/15/15 split

**Context:** Class counts range from 230 (Car) to 4,221 (Bus).

**Decision:** Two stratified splits: 70% train, then the remaining 30% halved into
15% validation and 15% test, with `random_state=42`.

**Other approaches available:**
- Plain random split without stratification.
- Cross-validation.
- Time-based or recording-session-based split.

**Why this was better:** Stratification keeps rare classes represented in every
split, so validation/test metrics are meaningful. A plain random split could leave
only a handful of Car/Truck examples in the test set and make results noisy.
Cross-validation would give a better estimate but multiplies training time by 5–10×
with ~250 s per epoch. A session-based split would be ideal for checking recording
bias but the dataset metadata does not support it. A fixed seed makes the split
reproducible.

---

### 2.2 Balanced class weights

**Context:** Majority classes would otherwise dominate the loss.

**Decision:** Use `sklearn.utils.class_weight.compute_class_weight('balanced')` to give
rare classes a larger loss contribution.

**Other approaches available:**
- No weighting (plain crossentropy).
- Focal loss.
- Oversampling rare classes.
- Undersampling majority classes.

**Why this was better:** It is a one-line, well-understood fix that makes the model
care about mistakes on rare classes without duplicating or deleting data. Focal loss
could focus hard examples more aggressively but adds a hyperparameter and was not
needed to reach 96.8% accuracy. Plain oversampling would repeatedly show the same
Car/Truck files and encourage memorization. The weights are applied per epoch in
`model.fit(..., class_weight=CLASS_WEIGHTS)`.

---

### 2.3 Per-epoch subsampling caps (Bus 1,500 / Train 1,000)

**Context:** Even with class weights, each epoch would contain thousands of Bus and
Train clips, slowing training and skewing gradient updates.

**Decision:** Rebuild the training dataframe every epoch, randomly sampling at most
1,500 Bus and 1,000 Train clips, then shuffling.

**Other approaches available:**
- One-time undersampling of majority classes.
- Full oversampling of minority classes to match the largest class.
- Keep all data every epoch and rely only on class weights.

**Why this was better:** One-time undersampling permanently discards most majority
data; per-epoch resampling eventually exposes the model to the whole pool. Full
oversampling would create ~4,000 copies of Car/Truck audio, increasing overfitting
and epoch time. Combining caps with class weights balances both *sample count* and
*loss contribution*. It also cuts epoch size (and time) substantially while keeping
all rare classes in full.

---

### 2.4 Tiered audio augmentation

**Context:** Rare classes have too few examples; heavy augmentation on already large
classes wastes time and can distort realistic sounds.

**Decision:** Light augmentation for Bus/Train, medium for mid-size classes, heavy for
Car/Truck, using pitch shift, time stretch, Gaussian noise and shift.

**Other approaches available:**
- No augmentation.
- The same heavy augmentation for every class.
- Only spectrogram-level augmentation.
- Generative models (GANs/diffusion) to synthesize new vehicle sounds.

**Why this was better:** Augmentation intensity is matched to data scarcity: the
classes that need variety get it, while large classes keep their natural acoustic
character. Pitch shift simulates different engine speeds; time stretch changes
duration; noise simulates recording conditions; shift simulates timing offsets.
Applying augmentation at the waveform stage keeps the real spectrogram pipeline
unchanged. Generative approaches would require extra training and risk unrealistic
samples. The trade-off is that overly heavy augmentation can distort a sound into a
different class — hence the deliberately conservative ranges.

---

### 2.5 SpecAugment on the spectrogram

**Context:** Some time/frequency regions can be uninformative or noisy (wind, hum).

**Decision:** Randomly mask small frequency bands (≤4) and time blocks (≤10) with the
spectrogram mean, with probability 0.5.

**Other approaches available:**
- No masking.
- Larger masks.
- Dropout on the flattened features instead.

**Why this was better:** Masking forces the network to rely on multiple parts of the
spectrum/time axis instead of a single telltale band, improving robustness. Keeping
masks small and probabilistic avoids erasing the very harmonics that define a class.
Feature dropout would achieve a similar effect but after the CNN, too late to
regularize low-level feature learning.

---

## 3. Model and training

### 3.1 CRNN (CNN + BiLSTM) architecture

**Context:** Audio spectrograms have both local time-frequency patterns and temporal
evolution.

**Decision:** Three 2D convolution blocks for local features, followed by two stacked
BiLSTM layers over time, then a dense classifier.

**Other approaches available:**
- CNN only (e.g., VGG-style on spectrograms).
- RNN only on raw frames or MFCCs.
- Transformer / audio transformer.
- Pretrained audio models (PANNs, YAMNet, wav2vec 2.0).

**Why this was better:** The CNN extracts robust local patterns such as harmonic
stripes; the BiLSTM adds context across frames, which matters for sounds whose
identity is in how they change over time (a passing train vs an idling engine).
This is smaller and faster than a transformer and can be trained from scratch on
~6,600 training clips. A CNN alone would ignore long-range temporal order; an RNN
alone would struggle with 2D spectral structure. Pretrained models would likely be
stronger with less data but are much heavier and less transparent for an internship
demo. The trade-off is a more complex training loop and slower inference than a pure CNN.

---

### 3.2 Conv blocks with BatchNorm, pooling and dropout

**Context:** Stacking convolutions naively can cause unstable training and overfitting.

**Decision:** Each block is `Conv2D → BatchNormalization → ReLU → MaxPool(2×2) → Dropout(0.3)`, with L2 regularization on kernels.

**Other approaches available:**
- Plain Conv → ReLU → Pool without normalization or dropout.
- Global average pooling instead of repeated MaxPool.
- Very deep networks (e.g., ResNet-style).

**Why this was better:** BatchNorm stabilizes gradients and allows a healthy learning
rate; MaxPool halves spatial size and gives some translation tolerance; dropout and
L2 reduce overfitting on a small dataset. Three blocks are enough to reduce the
64×157 map to a compact sequence without losing class information. Very deep
architectures would overfit and train much slower with no accuracy gain here.

---

### 3.3 Permute + Reshape before the RNN

**Context:** Conv output has shape `(freq, time, channels)`, but an RNN iterates over time.

**Decision:** Permute to `(time, freq, channels)` then reshape to `(time, freq×channels)`.

**Other approaches available:**
- Flatten the whole conv output and use dense layers only.
- Global average pooling over time before classification.
- Use `Conv2D` with time-axis stride reduction and feed frequency as features directly.

**Why this was better:** Permuting puts time first so each RNN step receives one
time frame with all remaining dimensions as its feature vector — a standard and
explicit mapping from 2D features to a sequence. Flattening would discard temporal
order; global pooling would throw away time evolution entirely. The trade-off is a
slightly obscure reshape that must be kept consistent with the saved model.

---

### 3.4 Sparse categorical crossentropy

**Context:** Labels are stored as integer class indices.

**Decision:** Use `sparse_categorical_crossentropy` with a softmax output of 8 units.

**Other approaches available:**
- One-hot encode labels and use `categorical_crossentropy`.
- Binary crossentropy with 8 independent sigmoid outputs (multi-label).
- Mean squared error on class probabilities.

**Why this was better:** Sparse crossentropy works directly with integer labels,
saving a one-hot encoding step and memory. Classes are mutually exclusive, so a
softmax + crossentropy combination is the correct probabilistic formulation.
Sigmoid outputs would allow contradictory multi-label predictions; MSE is a poorer
fit for classification gradients.

---

### 3.5 Adam optimizer with LR reduction

**Context:** Training a moderately deep network on limited data needs stable, adaptive updates.

**Decision:** Adam at `1e-3`, with `ReduceLROnPlateau` (halve LR after 4 stagnant epochs, min 1e-6).

**Other approaches available:**
- Plain SGD with momentum.
- RMSprop.
- A fixed learning rate or a cosine schedule.

**Why this was better:** Adam converges quickly without manual LR tuning and works
well with the batch-normalized architecture. Plateaus are common with early
stopping; halving the LR lets the model settle into a better minimum before giving
up, which is why best validation accuracy appears late (epochs 28–35). Plain SGD
would need more careful initialization and tuning; a fixed LR would waste the late
epochs. The trade-off is that Adam can generalize slightly worse than tuned SGD —
mitigated here by dropout and early stopping.

---

### 3.6 Manual per-epoch training loop

**Context:** The training set composition changes every epoch because of the caps.

**Decision:** Write an explicit loop that rebuilds `tf.data.Dataset` each epoch, calls
`model.fit(..., epochs=1)`, and tracks history manually.

**Other approaches available:**
- A single `model.fit()` over a static dataset with a custom generator.
- `tf.data.Dataset` resampling inside the pipeline.
- Keras callbacks that reshuffle per epoch.

**Why this was better:** Rebuilding the dataframe each epoch is the simplest way to
guarantee a fresh random subset of Bus/Train with a different seed. A static dataset
would keep the same capped subset forever. Implementing resampling inside `tf.data`
is possible but more complex and harder to debug. The cost is that Keras callbacks
(`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`) are defined but not used —
the loop reimplements their logic manually, which is more code and a source of
potential inconsistency.

---

### 3.7 Early stopping and best-checkpoint saving

**Context:** More epochs eventually overfit; training is expensive (~250 s/epoch).

**Decision:** Stop after 8 epochs without validation-accuracy improvement, restore
best weights, and save the model whenever validation accuracy improves.

**Other approaches available:**
- Train a fixed 50 epochs and take the final weights.
- Stop on validation loss instead of accuracy.
- Cross-validated epoch selection.

**Why this was better:** It prevents wasting ~2 hours on epochs that do not help and
ensures the exported model is the best one seen, not merely the last one. Accuracy
is the deployment metric, so monitoring it is natural; validation loss can keep
improving while accuracy plateaus. The saved checkpoint is what gets evaluated on
the untouched test set and exported. The trade-off is that monitoring accuracy can
be noisy on small validation sets.

---

## 4. Evaluation

### 4.1 Accuracy plus per-class precision/recall/F1

**Context:** The test set is imbalanced (634 Bus vs 39 Truck).

**Decision:** Report overall accuracy, a full per-class classification report, macro
F1 and weighted F1, plus a confusion matrix and misclassified examples.

**Other approaches available:**
- Accuracy alone.
- Only a confusion matrix.
- ROC-AUC / PR curves per class.

**Why this was better:** Accuracy alone (96.8%) hides that Truck F1 is only 0.809.
Per-class F1 exposes weak classes; macro F1 treats all classes equally and weighted
F1 reflects real-world sample proportions. The confusion matrix shows *which*
classes are confused, and inspecting misclassified files turns numbers into
actionable insight. ROC-AUC would require one-vs-rest curves that are less intuitive
for an 8-class demo. The trade-off is a larger report that must be read carefully.

---

### 4.2 Keeping the test set untouched until the end

**Context:** Hyperparameters and augmentation were tuned using validation performance.

**Decision:** Build the test dataset once, with no augmentation, and only evaluate after
training is finished and the best checkpoint is loaded.

**Other approaches available:**
- Use the test set for model selection.
- Re-evaluate after each change to preprocessing.

**Why this was better:** It preserves an honest estimate of generalization. Using
the test set to pick checkpoints or preprocessing would inflate the reported number
and make the 96.8% claim unreliable. The trade-off is less feedback during development.

---

## 5. Export and serving

### 5.1 Exporting both `.keras` and `.h5`

**Context:** Keras has two on-disk model formats with different compatibility.

**Decision:** Save the best model in both modern `.keras` and legacy `.h5` formats; the
backend tries `.keras` first and falls back to `.h5`.

**Other approaches available:**
- Only `.keras`.
- Only `.h5`.
- TensorFlow SavedModel directory.
- ONNX for cross-platform inference.

**Why this was better:** The `.keras` format is the current standard and preserves
custom objects/config better; `.h5` is a safety net if a deployment environment
cannot load the newer format. Exporting both costs a few extra MB but avoids a
version-related outage at startup. SavedModel would be more portable for TF Serving
but bulkier; ONNX would need a separate runtime. The reason for the Keras ≥3.13 pin
in the README is exactly this format compatibility.

---

### 5.2 A single artifact bundle

**Context:** Training produces model weights, config, metrics, logs, plots and raw predictions.

**Decision:** Package everything into one zipped `AVDCS_export_*.zip` with a fixed structure.

**Other approaches available:**
- Copy only the model file to the app.
- Store artifacts in a database or cloud bucket.
- Keep training outputs in the notebook/Drive only.

**Why this was better:** The app needs the config (class mappings, normalization
stats, input shape) and the dashboard needs metrics and training history. Bundling
them guarantees version consistency — a model file without its matching config would
produce silently wrong predictions. A zip is easy to move between Colab and the
local app. A database/cloud store would be better for a production team but adds
infrastructure for a single-project deployment.

---

### 5.3 FastAPI backend instead of calling the model from Streamlit

**Context:** The UI needs predictions and model metadata; the model lives in Python/TensorFlow.

**Decision:** Expose a separate FastAPI service with REST endpoints; Streamlit only
talks to it over HTTP.

**Other approaches available:**
- Run inference directly inside the Streamlit script (no API).
- Use Flask instead of FastAPI.
- Use Gradio for both UI and inference.

**Why this was better:** Separation lets the model load once in a long-lived process
and serve any client, not just the dashboard; it also makes the system testable via
`curl` and keeps TensorFlow out of the UI process. FastAPI gives automatic request
validation, OpenAPI docs and native async support with little boilerplate; Flask
would need manual validation and is less suited to async uploads. Gradio is quick to
demo but gives less control over a multi-page dashboard. The trade-off is two
processes, CORS configuration and network latency.

---

### 5.4 Load the model once at startup with a singleton

**Context:** Loading TensorFlow plus the model takes 30–90 seconds.

**Decision:** Load in FastAPI's startup event and cache in a module-level variable
guarded by a thread lock; fall back to `.h5` if `.keras` fails.

**Other approaches available:**
- Load the model inside each `/predict` request.
- Lazy load on the first request.
- Keep a pool of loaded models.

**Why this was better:** Per-request loading would add tens of seconds to every
prediction and blow past the frontend's 60-second timeout. Lazy loading makes the
first user pay the cold-start cost; startup loading makes the backend report healthy
only when it is truly ready. The lock avoids duplicate loads if two threads call
`get_model()` at the same time. A model pool is unnecessary because inference is
fast and the app is single-user. The trade-off is a slow startup, which the README
documents.

---

### 5.5 Mirroring preprocessing in the backend

**Context:** The notebook and the backend are separate codebases.

**Decision:** Implement the same load → resample → RMS → pad/trim → log-mel → z-score
pipeline in `backend/preprocessing.py`, reading all constants from `config.json`.

**Other approaches available:**
- Reuse the notebook code at runtime.
- Preprocess in the browser/frontend.
- Store a serialized preprocessing pipeline alongside the model.

**Why this was better:** Notebooks are not importable production modules, and
client-side preprocessing would create a drift risk if the browser librosa equivalent
differed. Keeping a small, explicit Python implementation with constants from the
same config file makes train/serve consistency easy to review — the file even says
so in its docstring. A serialized pipeline would be elegant but Keras does not
package librosa transforms into the model graph. The trade-off is duplicated code
that must be kept in sync manually.

---

### 5.6 Temp-file upload handling

**Context:** `/predict` receives arbitrary audio bytes via multipart form data.

**Decision:** Validate extension and size, write to a temporary file with the original
suffix, run inference, then delete it in a `finally` block.

**Other approaches available:**
- Decode bytes in memory with `soundfile`/`librosa` directly.
- Save uploads permanently to disk.
- Stream the file to the model in chunks.

**Why this was better:** `librosa.load()` expects a path (or file-like object with
format hints), and a temp file with the correct extension lets it detect the codec
reliably for mp3/flac/ogg/m4a. Cleanup in `finally` prevents disk leaks even on
failure. Validation caps abuse (25 MB) and avoids trying to decode unsupported
formats. In-memory decoding would avoid disk I/O but is less robust with varied
codecs. Permanent storage would raise privacy and cleanup concerns.

---

### 5.7 Streamlit dashboard with `app_pages`

**Context:** The results and model behavior need to be explorable by non-programmers.

**Decision:** Build five Streamlit pages (Home, Detect, Model, Dataset, About) and keep
them in a folder named `app_pages` imported manually from `app.py`.

**Other approaches available:**
- A single long Streamlit script with tabs.
- Use Streamlit's `pages/` auto-navigation.
- A React/Vue frontend with a REST client.

**Why this was better:** Separate page modules keep each view small and focused;
`app_pages` avoids Streamlit generating a duplicate auto-navigation menu alongside
the custom sidebar radio. Streamlit requires no frontend build step, which suits an
internship project. A React app would look more polished but needs JavaScript tooling
and more development time. The trade-off is Streamlit's script-rerun model, which
causes repeated health checks on every interaction.

---

### 5.8 `run.py` process orchestration

**Context:** Users need to start two servers and know when the backend is ready.

**Decision:** Launch uvicorn and Streamlit as subprocesses, poll `/health` up to 120 s,
inject `AVDCS_BACKEND_URL`, then monitor and cleanly terminate both.

**Other approaches available:**
- Ask users to run two terminals manually.
- Docker Compose.
- A single process embedding both servers.

**Why this was better:** One command gives a reliable setup for a non-expert user,
and the health poll prevents the frontend from starting before the model is ready.
The env var lets the frontend find the backend without hardcoding a URL. Docker
Compose would be cleaner for deployment but adds a Docker dependency; manual
terminals are error-prone. The trade-off is simplistic signal handling tied to one OS.

---

### 5.9 Pinned dependencies

**Context:** TensorFlow/Keras version mismatches can break model loading.

**Decision:** Pin exact versions in `requirements.txt` (TensorFlow 2.18.0, Keras noted
in README, NumPy 1.26.4, librosa 0.10.2, etc.).

**Other approaches available:**
- No version pins (latest packages).
- A lock file with hashes.
- Docker image with a fixed environment.

**Why this was better:** The saved model requires Keras 3.13+, and newer NumPy/TF
combinations can change preprocessing behavior. Pinning makes the serving environment
reproducible and prevents a fresh install from silently breaking inference. A lock
file or Docker image would be stronger still but heavier for this project. Note the
gap: the README claims `keras==3.15.0` is pinned, but the line is missing from
`requirements.txt` — adding it would complete this decision.

---

## 6. Summary table

| Step | Chosen approach | Main alternative | Why chosen |
|---|---|---|---|
| Dataset | Kaggle 8-class WAV set | Manual recording / AudioSet | All classes ready, no collection time |
| Audio | 16 kHz mono | Native rate / stereo | Fixed shape, smaller data |
| Loudness | RMS to 0.1 | Peak norm / none | Robust to transients |
| Length | Pad/trim to 5 s | Variable-length RNN | Simple fixed model input |
| Features | 64-bin log-mel | Raw waveform / MFCC | Compact, perceptually meaningful |
| Norm stats | Train-only z-score | Per-sample / none | No leakage, train/serve match |
| Split | Stratified 70/15/15 | Random / CV | Rare classes represented, fast |
| Imbalance | Weights + epoch caps | Oversampling / focal loss | Balanced without duplicating data |
| Augmentation | Tiered + SpecAugment | Uniform / none | Matched to class scarcity |
| Model | CNN + BiLSTM CRNN | CNN only / pretrained | Local + temporal patterns, lightweight |
| Loss | Sparse crossentropy | One-hot CE / focal | Works with integer labels |
| Training | Manual epoch loop | Single `model.fit` | Fresh capped subset each epoch |
| Stopping | Early stop + best checkpoint | Fixed 50 epochs | Avoid overfitting and wasted time |
| Metrics | Accuracy + F1 + confusion matrix | Accuracy alone | Reveals weak classes |
| Export | `.keras` + `.h5` bundle | Single format | Compatibility safety net |
| API | FastAPI separate service | Direct Streamlit inference | Reusable, testable, one model load |
| UI | Streamlit `app_pages` | React / `pages/` | No build step, custom navigation |
| Launch | `run.py` orchestrator | Docker Compose / manual | One command, health-gated |
