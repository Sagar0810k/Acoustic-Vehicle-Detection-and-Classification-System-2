"""
Reusable Plotly chart builders for the AVDCS dashboard pages.
"""

from __future__ import annotations

import plotly.graph_objects as go


def probability_bar_chart(probabilities: list[dict]) -> go.Figure:
    """Horizontal bar chart of predicted class probabilities, sorted descending."""
    classes = [p["class"] for p in probabilities]
    probs = [p["probability"] * 100 for p in probabilities]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=classes,
            orientation="h",
            marker=dict(
                color=probs,
                colorscale="Blues",
                line=dict(color="rgba(0,0,0,0.1)", width=1),
            ),
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis_title="Confidence (%)",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=380,
        xaxis_range=[0, 105],
    )
    return fig


def training_curves_chart(history_rows: list[dict]) -> go.Figure:
    """Train/val accuracy and loss over epochs."""
    epochs = [r["epoch"] for r in history_rows]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=[r["train_acc"] for r in history_rows],
                              name="Train Accuracy", mode="lines"))
    fig.add_trace(go.Scatter(x=epochs, y=[r["val_acc"] for r in history_rows],
                              name="Val Accuracy", mode="lines"))
    fig.update_layout(
        xaxis_title="Epoch",
        yaxis_title="Accuracy",
        margin=dict(l=10, r=10, t=30, b=10),
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def loss_curves_chart(history_rows: list[dict]) -> go.Figure:
    epochs = [r["epoch"] for r in history_rows]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=[r["train_loss"] for r in history_rows],
                              name="Train Loss", mode="lines"))
    fig.add_trace(go.Scatter(x=epochs, y=[r["val_loss"] for r in history_rows],
                              name="Val Loss", mode="lines"))
    fig.update_layout(
        xaxis_title="Epoch",
        yaxis_title="Loss",
        margin=dict(l=10, r=10, t=30, b=10),
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def per_class_f1_chart(classification_report: dict) -> go.Figure:
    """Bar chart of per-class F1 score, excluding aggregate rows."""
    skip = {"accuracy", "macro avg", "weighted avg"}
    items = [(k, v["f1-score"]) for k, v in classification_report.items() if k not in skip]
    items.sort(key=lambda kv: kv[1])

    labels = [k for k, _ in items]
    scores = [v * 100 for _, v in items]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=scores, colorscale="RdYlGn", cmin=0, cmax=100),
            text=[f"{s:.1f}" for s in scores],
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis_title="F1 score (%)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=380,
        xaxis_range=[0, 110],
    )
    return fig


def spectrogram_heatmap(log_mel, title: str = "Log-Mel Spectrogram") -> go.Figure:
    fig = go.Figure(
        go.Heatmap(z=log_mel, colorscale="Magma", showscale=True)
    )
    fig.update_layout(
        title=title,
        xaxis_title="Time frame",
        yaxis_title="Mel bin",
        margin=dict(l=10, r=10, t=40, b=10),
        height=360,
    )
    return fig
