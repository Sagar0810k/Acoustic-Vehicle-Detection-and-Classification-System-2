import streamlit as st

from utils import api_client


def render():
    st.title("\U0001F50A Acoustic Vehicle Detection & Classification")
    st.caption(
        "A CRNN-based system that identifies vehicle type from audio alone — "
        "trained at DEAL, DRDO."
    )

    backend_up = api_client.health_check()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Backend status", "Online" if backend_up else "Offline")

    if not backend_up:
        st.warning(
            "The backend API isn't reachable. Start it with `python run.py` "
            "(or `uvicorn backend.main:app`) before using Detect / Model pages."
        )
        return

    info = api_client.get_model_info()
    with col2:
        st.metric("Test accuracy", f"{info['test_accuracy'] * 100:.2f}%")
    with col3:
        st.metric("Classes", info["num_classes"])

    st.divider()

    st.subheader("What this does")
    st.markdown(
        "Upload an audio clip (or record one) of a vehicle, and the model "
        "classifies it into one of **8 categories** using a log-mel "
        "spectrogram fed through a CNN + BiLSTM (CRNN) architecture."
    )

    st.subheader("Supported classes")
    classes = info["classes"]
    cols = st.columns(4)
    for i, cls in enumerate(classes):
        cols[i % 4].markdown(f"**{cls}**")

    st.divider()
    st.subheader("Get started")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**\U0001F3A7 Detect**  \nUpload an audio clip and get a live prediction.")
    with c2:
        st.markdown("**\U0001F4CA Model**  \nExplore training curves and per-class performance.")
