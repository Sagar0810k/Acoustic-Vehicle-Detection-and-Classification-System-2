import plotly.graph_objects as go
import streamlit as st

from utils import api_client


def render():
    st.title("\U0001F5C3\uFE0F Dataset")
    st.caption("Class balance and sampling strategy used for training.")

    if not api_client.health_check():
        st.error("Backend is offline. Start it with `python run.py`.")
        return

    try:
        metrics = api_client.get_model_metrics()
    except api_client.APIError as exc:
        st.warning(f"Could not load dataset info: {exc}")
        return

    report = metrics["classification_report"]
    skip = {"accuracy", "macro avg", "weighted avg"}
    labels = [k for k in report if k not in skip]
    supports = [int(report[k]["support"]) for k in labels]

    st.subheader("Test set class distribution")
    order = sorted(range(len(labels)), key=lambda i: supports[i], reverse=True)
    labels_sorted = [labels[i] for i in order]
    supports_sorted = [supports[i] for i in order]

    fig = go.Figure(
        go.Bar(x=labels_sorted, y=supports_sorted, marker_color="#4C78A8")
    )
    fig.update_layout(
        yaxis_title="Test samples",
        margin=dict(l=10, r=10, t=10, b=10),
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Total test samples: {metrics['test_set_size']}")

    st.divider()

    st.subheader("Handling class imbalance")
    st.markdown(
        "The raw dataset is heavily skewed toward **Bus** and **Train** "
        "clips relative to rarer classes like Truck, Helicopter, and Car. "
        "Two techniques were used together to counter this during training:"
    )
    st.markdown(
        "- **Balanced class weights** (`sklearn.compute_class_weight`), "
        "so the loss penalizes mistakes on rare classes more heavily.\n"
        "- **Per-epoch subsampling caps** on the majority classes — each "
        "training epoch draws at most **1,500 Bus** clips and **1,000 "
        "Train** clips (randomly resampled every epoch), while all other "
        "classes are used in full. This keeps majority classes from "
        "dominating gradient updates without discarding any data "
        "permanently."
    )

    st.subheader("Preprocessing pipeline")
    st.markdown(
        "1. Load audio, convert to mono, resample to 16 kHz\n"
        "2. RMS-normalize loudness to a fixed target level\n"
        "3. Pad or trim to exactly 5.0 seconds (80,000 samples)\n"
        "4. Compute a 64-bin log-mel spectrogram (n_fft=1024, hop=512)\n"
        "5. Z-score normalize using the training set's mean/std"
    )
