import streamlit as st

from utils import api_client, charts


def render():
    st.title("\U0001F4CA Model")
    st.caption("Architecture, training history, and evaluation metrics.")

    if not api_client.health_check():
        st.error("Backend is offline. Start it with `python run.py`.")
        return

    info = api_client.get_model_info()

    st.subheader("Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{info['test_accuracy'] * 100:.2f}%")
    c2.metric("Input shape", "x".join(str(d) for d in info["input_shape"]))
    c3.metric("Sample rate", f"{info['sample_rate']} Hz")
    c4.metric("Clip duration", f"{info['clip_duration']}s")

    st.divider()

    st.subheader("Training history")
    try:
        history = api_client.get_model_history()["epochs"]
    except api_client.APIError as exc:
        st.warning(f"Could not load training history: {exc}")
        history = []

    if history:
        tcol, lcol = st.columns(2)
        with tcol:
            st.plotly_chart(charts.training_curves_chart(history), use_container_width=True)
        with lcol:
            st.plotly_chart(charts.loss_curves_chart(history), use_container_width=True)

        best_epoch = max(history, key=lambda r: r["val_acc"])
        st.caption(
            f"Best epoch: {best_epoch['epoch']} "
            f"(val_acc: {best_epoch['val_acc']:.4f}), "
            f"{len(history)} epochs total."
        )

    st.divider()

    st.subheader("Per-class performance")
    try:
        metrics = api_client.get_model_metrics()
    except api_client.APIError as exc:
        st.warning(f"Could not load evaluation metrics: {exc}")
        return

    report = metrics["classification_report"]
    st.plotly_chart(charts.per_class_f1_chart(report), use_container_width=True)

    skip = {"accuracy", "macro avg", "weighted avg"}
    rows = [
        {
            "Class": k,
            "Precision": f"{v['precision']:.3f}",
            "Recall": f"{v['recall']:.3f}",
            "F1-score": f"{v['f1-score']:.3f}",
            "Support": int(v["support"]),
        }
        for k, v in report.items()
        if k not in skip
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    weighted = report["weighted avg"]
    st.caption(
        f"Weighted avg — precision: {weighted['precision']:.3f}, "
        f"recall: {weighted['recall']:.3f}, F1: {weighted['f1-score']:.3f} "
        f"(test set size: {metrics['test_set_size']})"
    )
