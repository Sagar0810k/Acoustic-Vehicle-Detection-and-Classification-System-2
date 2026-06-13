"""
train.py
─────────────────────────────────────────────────────────────────────────────
Main training script for AVDCS.

HOW TO RUN:
  python -m src.training.train --config configs/crnn_v1.yaml

What this script does:
  1. Loads config from YAML
  2. Builds dataset, model, optimizer, scheduler, loss
  3. Trains for up to 100 epochs with early stopping
  4. Logs everything to MLflow
  5. Saves the best checkpoint to checkpoints/best_crnn.pt
  6. Runs final evaluation on the TEST SET (only once, at the very end)
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os
import time
from typing import dict

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from tqdm import tqdm

from src.data.augment import mixup_batch
from src.data.dataset import build_dataloaders
from src.models.crnn import build_model
from src.models.losses import FocalLoss, MixupLoss, build_loss
from src.training.evaluate import evaluate_loader, run_final_test_evaluation


# ─── Early Stopping ───────────────────────────────────────────────────────────

class EarlyStopper:
    """
    Stops training when the validation metric stops improving.

    Patience: how many epochs to wait before stopping.
    If val F1 doesn't improve for `patience` epochs → stop.
    """

    def __init__(self, patience: int = 15, min_delta: float = 0.001) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.counter = 0

    def should_stop(self, current_score: float) -> bool:
        if current_score > self.best_score + self.min_delta:
            self.best_score = current_score
            self.counter = 0
            return False
        self.counter += 1
        print(f"[EarlyStopper] No improvement for {self.counter}/{self.patience} epochs")
        return self.counter >= self.patience


# ─── One Training Epoch ───────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: FocalLoss,
    mixup_criterion: MixupLoss,
    device: torch.device,
    cfg,
    epoch: int,
) -> dict:
    """
    Train the model for one epoch.

    Returns:
        dict with train_loss and train_acc
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)

    for batch in pbar:
        specs = batch["spectrogram"].to(device)    # (B, 3, 128, 128)
        labels = batch["label"].to(device)         # (B,)

        # ── Mixup augmentation ────────────────────────────────────────────
        # Apply mixup with probability mixup_prob
        use_mixup = (torch.rand(1).item() < cfg.training.mixup_prob)

        if use_mixup:
            specs, labels_a, labels_b, lam = mixup_batch(
                specs, labels, alpha=cfg.training.mixup_alpha
            )

        # ── Forward pass ──────────────────────────────────────────────────
        logits = model(specs)               # (B, 8)

        # ── Loss computation ──────────────────────────────────────────────
        if use_mixup:
            loss = mixup_criterion(logits, labels_a, labels_b, lam)
        else:
            loss = criterion(logits, labels)

        # ── Backward pass ─────────────────────────────────────────────────
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping — prevents exploding gradients in LSTM
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=cfg.training.grad_clip,
        )

        optimizer.step()

        # ── Track metrics ─────────────────────────────────────────────────
        total_loss += loss.item() * specs.size(0)

        # For accuracy tracking, use non-mixed labels
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)

    return {"train_loss": avg_loss, "train_acc": accuracy}


# ─── Main Training Function ───────────────────────────────────────────────────

def train(config_path: str) -> None:
    """
    Full training pipeline.

    Args:
        config_path: path to YAML config file
    """
    # ── Load config ───────────────────────────────────────────────────────
    cfg = OmegaConf.load(config_path)
    print("\n" + "=" * 60)
    print("AVDCS Training")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg))

    # ── Device setup ──────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[Device] CPU (training will be slow — consider Colab GPU)")

    # ── Reproducibility ───────────────────────────────────────────────────
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    # ── Create output directories ─────────────────────────────────────────
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # ── Build components ──────────────────────────────────────────────────
    print("\n[Setup] Building data loaders...")
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    print("\n[Setup] Building model...")
    model = build_model(cfg).to(device)

    print("\n[Setup] Building optimiser and scheduler...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    # Cosine annealing with warm restarts
    # LR starts high, decreases to near-zero, then resets every T_0 epochs
    # This helps escape local minima
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg.training.scheduler_T0,
        T_mult=1,
    )

    print("\n[Setup] Building loss functions...")
    criterion = build_loss(cfg).to(device)
    mixup_criterion = MixupLoss(criterion)

    early_stopper = EarlyStopper(patience=cfg.training.early_stop_patience)

    # ── MLflow experiment tracking ────────────────────────────────────────
    mlflow.set_experiment("AVDCS_Training")

    with mlflow.start_run(run_name=cfg.version):
        # Log all hyperparameters
        mlflow.log_params({
            "model_version": cfg.version,
            "epochs": cfg.training.epochs,
            "batch_size": cfg.training.batch_size,
            "learning_rate": cfg.training.learning_rate,
            "weight_decay": cfg.training.weight_decay,
            "focal_gamma": cfg.training.focal_gamma,
            "label_smoothing": cfg.training.label_smoothing,
            "mixup_alpha": cfg.training.mixup_alpha,
            "lstm_hidden": cfg.model.lstm_hidden,
            "lstm_layers": cfg.model.lstm_layers,
            "dropout": cfg.model.dropout,
            "n_classes": cfg.data.n_classes,
            "segment_length": cfg.data.segment_length,
        })

        best_val_f1 = 0.0
        best_epoch = 0

        # ── Training loop ─────────────────────────────────────────────────
        print(f"\n[Training] Starting for up to {cfg.training.epochs} epochs...")
        print(f"[Training] Early stopping patience: {cfg.training.early_stop_patience}")

        for epoch in range(1, cfg.training.epochs + 1):
            epoch_start = time.time()

            # Train one epoch
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, criterion,
                mixup_criterion, device, cfg, epoch,
            )

            # Validate
            val_metrics = evaluate_loader(model, val_loader, device, cfg,
                                          split="val")

            # Step scheduler
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

            epoch_time = time.time() - epoch_start

            # Log to MLflow
            log_dict = {
                **{f"train/{k}": v for k, v in train_metrics.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()},
                "learning_rate": current_lr,
                "epoch_time_sec": epoch_time,
            }
            mlflow.log_metrics(log_dict, step=epoch)

            # Print progress
            val_f1 = val_metrics.get("macro_f1", 0.0)
            tracked_recall = val_metrics.get("recall_class_4", 0.0)
            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['train_loss']:.4f} | "
                f"val_f1={val_f1:.4f} | "
                f"tracked_recall={tracked_recall:.4f} | "
                f"lr={current_lr:.6f} | "
                f"time={epoch_time:.1f}s"
            )

            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                checkpoint_path = "checkpoints/best_crnn.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": val_f1,
                    "config": OmegaConf.to_container(cfg),
                }, checkpoint_path)
                print(f"  ✓ New best model saved (val_f1={val_f1:.4f})")

            # Early stopping
            if early_stopper.should_stop(val_f1):
                print(f"\n[Training] Early stop at epoch {epoch}")
                break

        # ── Final test evaluation (run ONCE only) ─────────────────────────
        print(f"\n[Evaluation] Best model was at epoch {best_epoch} "
              f"with val_f1={best_val_f1:.4f}")
        print("[Evaluation] Loading best checkpoint for test evaluation...")

        checkpoint = torch.load("checkpoints/best_crnn.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        print("[Evaluation] Running on TEST SET (this happens only once)...")
        test_metrics = run_final_test_evaluation(
            model, test_loader, device, cfg
        )

        # Log test metrics
        mlflow.log_metrics(
            {f"test/{k}": v for k, v in test_metrics.items()},
            step=best_epoch,
        )

        # Log model artifact
        mlflow.pytorch.log_model(model, "model")

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Best val macro-F1:     {best_val_f1:.4f}")
        print(f"Final test macro-F1:   {test_metrics.get('macro_f1', 0):.4f}")
        print(f"Tracked vehicle recall:{test_metrics.get('recall_class_4', 0):.4f}")
        print(f"Checkpoint:            checkpoints/best_crnn.pt")
        print(f"Reports:               reports/")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AVDCS CRNN model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/crnn_v1.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    train(args.config)