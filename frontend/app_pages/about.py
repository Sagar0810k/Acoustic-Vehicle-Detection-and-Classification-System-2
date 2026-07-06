import streamlit as st


def render():
    st.title("\u2139\uFE0F About")

    st.markdown(
        """
### Acoustic Vehicle Detection and Classification System (AVDCS)

A deep learning system that classifies vehicle type from short audio
clips, built as a B.Tech internship project at **DEAL, DRDO**,
Dehradun.

**Architecture:** CNN + Bidirectional LSTM (CRNN) operating on
log-mel spectrograms. Three convolutional blocks extract local
time-frequency patterns, which are then fed to stacked BiLSTM layers
to model temporal structure, followed by dense classification layers.

**Classes:** Airplane, Bicycle, Bus, Car, Helicopter, Motorcycle,
Train, Truck.

**Result:** 96.83% test accuracy, 0.969 weighted F1, with Truck as
the hardest class to classify due to limited samples and acoustic
overlap with Bus and Car.

---

**Stack**
- Backend: FastAPI + TensorFlow/Keras
- Frontend: Streamlit + Plotly
- Audio processing: librosa

**Project structure**
```
avdcs/
├── artifacts/     model weights, config, metrics, training log
├── backend/       FastAPI inference API
├── frontend/      Streamlit dashboard
└── run.py         launches both together
```
        """
    )
