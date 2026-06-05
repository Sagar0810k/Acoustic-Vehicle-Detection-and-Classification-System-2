# 🚀 Acoustic Vehicle Detection & Classification System (AVDCS)

> Real-Time AI-Powered Vehicle Detection, Classification, and Monitoring using Acoustic Signatures

![Banner](docs/images/banner.png)

![GitHub stars](https://img.shields.io/github/stars/yoo030626-cloud/Acoustic-Vehicle-Detection-and-Classification-System?style=for-the-badge)

![GitHub forks](https://img.shields.io/github/forks/yoo030626-cloud/Acoustic-Vehicle-Detection-and-Classification-System?style=for-the-badge)

![GitHub issues](https://img.shields.io/github/issues/yoo030626-cloud/Acoustic-Vehicle-Detection-and-Classification-System?style=for-the-badge)

![GitHub last commit](https://img.shields.io/github/last-commit/yoo030626-cloud/Acoustic-Vehicle-Detection-and-Classification-System?style=for-the-badge)

![GitHub repo size](https://img.shields.io/github/repo-size/yoo030626-cloud/Acoustic-Vehicle-Detection-and-Classification-System?style=for-the-badge)

![GitHub language count](https://img.shields.io/github/languages/count/yoo030626-cloud/Acoustic-Vehicle-Detection-and-Classification-System?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge)

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?style=for-the-badge)

![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge)

![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=yoo030626-cloud.Acoustic-Vehicle-Detection-and-Classification-System)

![Repo Stats](https://github-readme-stats.vercel.app/api/pin/?username=yoo030626-cloud&repo=Acoustic-Vehicle-Detection-and-Classification-System)

![Top Language](https://github-readme-stats.vercel.app/api/top-langs/?username=yoo030626-cloud&layout=compact)

![GitHub Stats](https://github-readme-stats.vercel.app/api?username=yoo030626-cloud&show_icons=true)
---

# 📖 Overview

The Acoustic Vehicle Detection & Classification System (AVDCS) is an end-to-end deep learning solution that detects and classifies vehicles using acoustic signatures in real time.

The system captures audio from microphones, transforms the signal into Mel Spectrograms, and performs classification using a CRNN (CNN + BiLSTM + Attention) architecture.

---

# ✨ Features

- 🎙 Real-time microphone audio acquisition
- 🚗 Multi-class vehicle classification
- 🧠 CRNN Deep Learning Architecture
- 📊 Live Streamlit dashboard
- 📂 Offline audio file analysis
- 📈 Model performance visualization
- 🗄 SQLite event logging
- 📡 MQTT integration support
- 🐳 Docker deployment
- ⚡ Jetson Orin compatible

---

# 🖼️ Project Preview

## System Architecture

![System Architecture](docs/images/system_architecture.png)

---

## Data Pipeline

![Data Pipeline](docs/images/data_pipeline.png)

---

## Model Architecture

![Model Architecture](docs/images/model_architecture.png)

---

## Streamlit Dashboard

![Dashboard](docs/images/dashboard.png)

---

# 🎯 Objectives

- Detect vehicles within 500ms of sound onset
- Classify vehicles into 8 categories
- Provide confidence scores
- Display detections in real time
- Support offline audio analysis
- Deploy on GPU and CPU hardware

---

# 🚗 Vehicle Classes

| ID | Class |
|----|--------|
| 0 | Background / Silence |
| 1 | Car / Light Wheeled |
| 2 | Heavy Truck / Lorry |
| 3 | Armoured Wheeled Vehicle |
| 4 | Tracked Vehicle |
| 5 | Motorcycle / ATV |
| 6 | Helicopter |
| 7 | Drone / UAS |

---

# 🏗️ System Architecture

```text
Microphone
    │
    ▼
Audio Capture
    │
    ▼
Preprocessing
    │
    ▼
Mel Spectrogram
    │
    ▼
CRNN Model
(CNN + BiLSTM + Attention)
    │
    ▼
Classification
    │
    ▼
Detection Event
    │
    ├── Streamlit Dashboard
    ├── SQLite Database
    └── MQTT Publisher
```

---

# 📂 Data Pipeline

```text
IDMT Traffic
FSD50K
DCASE
    │
    ▼
Audio Validation
    │
    ▼
Resampling (16kHz)
    │
    ▼
Normalization
    │
    ▼
Silence Removal
    │
    ▼
Segmentation
    │
    ▼
Label Mapping
    │
    ▼
Feature Extraction
    │
    ▼
Train / Validation / Test Split
```

---

# 🧠 Model Architecture

```text
Input Spectrogram
        │
        ▼
CNN Encoder
        │
        ▼
BiLSTM Layers
        │
        ▼
Attention Layer
        │
        ▼
Fully Connected Layer
        │
        ▼
8-Class Prediction
```

---

# 📊 Dashboard Pages

## 📡 Live Monitor

- Real-time Mel Spectrogram
- Waveform Visualization
- Detection Alerts
- Probability Distribution Charts

## 📋 Detection Log

- Event History
- Confidence Filtering
- CSV Export
- Timeline Visualization

## 📁 File Analyser

- Upload WAV / MP3 / FLAC
- Sliding Window Classification
- Spectrogram Visualization

## 📊 Model Performance

- Confusion Matrix
- Precision / Recall / F1 Scores
- SNR Performance Curves
- Model Metadata

---

# 🛠️ Technology Stack

| Component | Technology |
|------------|------------|
| Programming Language | Python 3.10+ |
| Deep Learning | PyTorch |
| Audio Processing | torchaudio |
| Dashboard | Streamlit |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Database | SQLite |
| Deployment | Docker |
| Messaging | MQTT |

---

# 📁 Project Structure

```text
AVDCS
│
├── app/
│   ├── main.py
│   └── pages/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── inference/
│
├── configs/
├── data/
├── docs/
│   └── images/
│
├── reports/
├── tests/
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/USERNAME/AVDCS.git
cd AVDCS
```


## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Running the Application

```bash
streamlit run app/main.py
```

Open:

```text
http://localhost:8501
```

---

# 🧪 Model Training

```bash
python src/training/train.py \
--config configs/crnn_best.yaml
```

---

# 🐳 Docker Deployment

## Build

```bash
docker build -t avdcs:v1.0 .
```

## Run

```bash
docker run -d \
--gpus all \
-p 8501:8501 \
-v $(pwd)/data:/avdcs/data \
--device /dev/snd \
avdcs:v1.0
```

---

# 📈 Performance Targets

| Metric | Target |
|----------|---------|
| Macro F1 | ≥ 85% |
| Tracked Vehicle Recall | ≥ 65% |
| Detection Latency | ≤ 500ms |
| Model Size | ≤ 50MB |
| Dashboard Load Time | < 3 Seconds |

---

# 📚 Documentation

| Document | Description |
|-----------|-------------|
| docs/SRS.md | Software Requirements Specification |
| docs/SAD.md | Software Architecture Document |
| docs/DATA_REPORT.md | Dataset Statistics |
| docs/TRAINING_REPORT.md | Training & HPO Results |
| docs/TEST_REPORT.md | Validation Results |
| docs/OPERATIONS.md | Deployment & Maintenance Guide |

---

# 🗺️ Development Roadmap

- [x] Requirements Engineering
- [x] System Design
- [x] Data Engineering
- [x] Model Development
- [x] Dashboard Development
- [x] Testing & Validation
- [x] Docker Deployment
- [ ] Edge Deployment Optimization
- [ ] Multi-Microphone Support
- [ ] Beamforming Support

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a Pull Request

---
