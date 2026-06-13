"""
evaluate.py
─────────────────────────────────────────────────────────────────────────────
Evaluation functions for AVDCS.

Produces:
  - Per-class precision, recall, F1
  - Macro-averaged F1 (the primary metric)
  - Confusion matrix saved as PNG
  - Per-SNR performance curve saved as PNG
  - Full metrics dict for MLflow logging
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tqdm import tqdm

from src.data.contracts import CLASS_LABELS, CLASS_DISPLAY_NAMES, N_CLASSES


# ─── Core Evaluation Function ─────────────────────────────────────────────────

@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    cfg,
    split: str = "val",
) -> Dict[str, float]:
    """
    Evaluate model on a DataLoader. Returns metrics dict.

    Args:
        model: trained AcousticCRNN
        loader: PyTorch DataLoader
        device: cpu or cuda
        cfg: OmegaConf config
        split: "val" or "test" — used in print messages

    Returns:
        dict of metric_name → float value
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_snrs = []

    for batch in tqdm(loader, desc=f"  Evaluating [{split}]", leave=False):
        specs = batch["spectrogram"].to(device)
        labels = batch["label"]
        snrs = batch["snr_db"]

        logits = model(specs)
        preds = logits.argmax(dim=-1).cpu()

        all_preds.extend(preds.numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        all_snrs.extend(snrs.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_snrs = np.array(all_snrs)

    # ── Per-class metrics ─────────────────────────────────────────────────
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds,
        labels=list(range(N_CLASSES)),
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(all_labels, all_preds, average="macro",
                        zero_division=0)
    accuracy = float(np.mean(all_preds == all_labels))

    # Build metrics dict
    metrics = {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
    }

    for i in range(N_CLASSES):
        label = CLASS_LABELS[i]
        metrics[f"precision_class_{i}"] = float(precision[i])
        metrics[f"recall_class_{i}"]    = float(recall[i])
        metrics[f"f1_class_{i}"]        = float(f1[i])
        metrics[f"support_class_{i}"]   = int(support[i])

    return metrics


# ─── Final Test Evaluation ────────────────────────────────────────────────────

def run_final_test_evaluation(
    model: nn.Module,
    test_loader,
    device: torch.device,
    cfg,
) -> Dict[str, float]:
    """
    Run full evaluation on the test set.
    Produces confusion matrix, per-SNR curves, and classification report.

    Call this ONCE at the end of training with the best checkpoint.
    Never call during training — the test set must remain unseen.

    Returns:
        dict of all metrics
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_snrs = []

    print("[Test Eval] Running inference on test set...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="  Test inference"):
            specs = batch["spectrogram"].to(device)
            labels = batch["label"]
            snrs = batch["snr_db"]

            logits = model(specs)
            preds = logits.argmax(dim=-1).cpu()

            all_preds.extend(preds.numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_snrs.extend(snrs.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_snrs = np.array(all_snrs)

    # ── Classification report ─────────────────────────────────────────────
    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_DISPLAY_NAMES,
        zero_division=0,
    )
    print("\n[Test Eval] Classification Report:")
    print(report)

    # Save report to file
    os.makedirs("reports", exist_ok=True)
    with open("reports/test_classification_report.txt", "w") as f:
        f.write(report)

    # ── Confusion matrix ──────────────────────────────────────────────────
    save_confusion_matrix(all_labels, all_preds)

    # ── Per-SNR curves ────────────────────────────────────────────────────
    snr_metrics = compute_per_snr_metrics(all_labels, all_preds, all_snrs, cfg)
    save_snr_curves(snr_metrics)

    # ── Save predictions to CSV ───────────────────────────────────────────
    pred_df = pd.DataFrame({
        "true_class_id": all_labels,
        "true_class_label": [CLASS_LABELS[i] for i in all_labels],
        "pred_class_id": all_preds,
        "pred_class_label": [CLASS_LABELS[i] for i in all_preds],
        "snr_db": all_snrs,
        "correct": all_labels == all_preds,
    })
    pred_df.to_csv("reports/test_predictions.csv", index=False)
    print("[Test Eval] Predictions saved to reports/test_predictions.csv")

    # ── Build final metrics dict ──────────────────────────────────────────
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds,
        labels=list(range(N_CLASSES)),
        average=None,
        zero_division=0,
    )

    metrics = {
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro",
                                   zero_division=0)),
        "accuracy": float(np.mean(all_preds == all_labels)),
    }
    for i in range(N_CLASSES):
        metrics[f"precision_class_{i}"] = float(precision[i])
        metrics[f"recall_class_{i}"]    = float(recall[i])
        metrics[f"f1_class_{i}"]        = float(f1[i])

    # Also add SNR metrics
    for snr_bin, bin_metrics in snr_metrics.items():
        metrics[f"snr_{snr_bin}dB_macro_f1"] = bin_metrics.get("macro_f1", 0.0)

    print(f"\n[Test Eval] Final macro-F1: {metrics['macro_f1']:.4f}")
    print(f"[Test Eval] Tracked vehicle recall: {metrics['recall_class_4']:.4f}")

    return metrics


# ─── Confusion Matrix ─────────────────────────────────────────────────────────

def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str = "reports/confusion_matrix.png",
) -> None:
    """
    Save a normalised confusion matrix heatmap as PNG.

    Normalised = each row sums to 1 (shows recall per class, not raw counts).
    The diagonal = correct predictions. Off-diagonal = where it gets confused.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))

    # Normalise by row (true class totals)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_DISPLAY_NAMES,
        yticklabels=CLASS_DISPLAY_NAMES,
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_xlabel("Predicted class", fontsize=12)
    ax.set_ylabel("True class", fontsize=12)
    ax.set_title("Confusion matrix (normalised by true class)", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Test Eval] Confusion matrix saved to {output_path}")


# ─── Per-SNR Performance Curves ───────────────────────────────────────────────

def compute_per_snr_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snrs: np.ndarray,
    cfg,
) -> Dict[str, Dict]:
    """
    Compute macro-F1 separately for each SNR bin.
    Shows how performance degrades as noise increases.

    Returns:
        dict mapping snr_bin_label → metrics dict
    """
    snr_bins = cfg.evaluation.snr_bins   # e.g. [-5, 0, 5, 10, 15, 20, 30]
    results = {}

    for i in range(len(snr_bins) - 1):
        low = snr_bins[i]
        high = snr_bins[i + 1]
        mask = (snrs >= low) & (snrs < high)

        if mask.sum() < 5:  # Skip bins with too few samples
            continue

        bin_f1 = f1_score(
            y_true[mask], y_pred[mask],
            average="macro", zero_division=0,
        )
        key = f"{low}to{high}"
        results[key] = {
            "snr_low": low,
            "snr_high": high,
            "macro_f1": float(bin_f1),
            "n_samples": int(mask.sum()),
        }

    return results


def save_snr_curves(
    snr_metrics: Dict[str, Dict],
    output_path: str = "reports/snr_performance_curve.png",
) -> None:
    """Save per-SNR macro-F1 curve as PNG."""
    if not snr_metrics:
        return

    bins = sorted(snr_metrics.values(), key=lambda x: x["snr_low"])
    snr_labels = [f"{b['snr_low']}–{b['snr_high']}" for b in bins]
    f1_values = [b["macro_f1"] for b in bins]
    n_samples = [b["n_samples"] for b in bins]

    fig, ax1 = plt.subplots(figsize=(10, 5))

    color_line = "#1D9E75"
    ax1.plot(snr_labels, f1_values, "o-", color=color_line,
             linewidth=2, markersize=8, label="Macro-F1")
    ax1.set_xlabel("SNR bin (dB)", fontsize=12)
    ax1.set_ylabel("Macro-F1", fontsize=12, color=color_line)
    ax1.set_ylim(0, 1.0)
    ax1.axhline(0.80, color="gray", linestyle="--", alpha=0.5,
                label="Target (0.80)")
    ax1.tick_params(axis="y", labelcolor=color_line)
    ax1.legend(loc="lower right")

    # Overlay sample count bars on second axis
    ax2 = ax1.twinx()
    ax2.bar(snr_labels, n_samples, alpha=0.15, color="#378ADD", label="n samples")
    ax2.set_ylabel("Number of samples", fontsize=10, color="#378ADD")
    ax2.tick_params(axis="y", labelcolor="#378ADD")

    ax1.set_title("Model performance vs SNR", fontsize=14)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Test Eval] SNR curve saved to {output_path}")