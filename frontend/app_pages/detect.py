import streamlit as st

from utils import api_client, charts, helpers


def render():
    st.title("\U0001F3A7 Detect")
    st.caption("Upload a vehicle audio clip to classify it.")

    if not api_client.health_check():
        st.error(
            "Backend is offline. Start it with `python run.py` before "
            "running a detection."
        )
        return

    uploaded = st.file_uploader(
        "Upload an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help="5-second clips work best - shorter clips are zero-padded, "
             "longer ones are trimmed.",
    )

    if uploaded is None:
        st.info("Upload a .wav, .mp3, .flac, .ogg, or .m4a file to get started.")
        return

    st.audio(uploaded)

    if st.button("Classify", type="primary"):
        with st.spinner("Running inference..."):
            try:
                file_bytes = uploaded.getvalue()
                result = api_client.predict(file_bytes, uploaded.name)
            except api_client.APIError as exc:
                st.error(str(exc))
                return

        st.success(
            f"Prediction: **{result['predicted_class']}** "
            f"({helpers.format_pct(result['confidence'])} confidence, "
            f"{helpers.confidence_label(result['confidence'])})"
        )

        top_col, meta_col = st.columns([1, 1])
        with top_col:
            icon = helpers.class_icon(result["predicted_class"])
            st.markdown(f"## {icon} {result['predicted_class']}")
        with meta_col:
            st.metric("Confidence", helpers.format_pct(result["confidence"]))
            st.metric("Inference time", f"{result['inference_time_ms']} ms")

        st.subheader("Full probability breakdown")
        fig = charts.probability_bar_chart(result["probabilities"])
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw response"):
            st.json(result)
