"""
losses.py
─────────────────────────────────────────────────────────────────────────────
Custom loss functions for AVDCS training.

Why not just use CrossEntropyLoss?
  Standard CrossEntropyLoss treats all mistakes equally.
  Our problem has two issues that require special handling:

  1. CLASS IMBALANCE: We have 5× more "car" samples than "tracked vehicle".
     Without correction, the model learns to always predict "car" and still
     gets a decent loss — but misses tanks entirely.

  2. HARD EXAMPLES: Some samples are genuinely ambiguous (a bus sounds like
     a truck at long range). Standard loss keeps trying to fix these and
     ignores the easier-to-learn patterns.

FocalLoss solves both by:
  - Adding a (1-pt)^gamma factor that downweights easy examples
  - The model focuses on hard examples naturally
  - Per-class alpha weights handle the imbalance
─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification.

    Formula: FL(pt) = -alpha_t * (1 - pt)^gamma * log(pt)

    Where:
      pt    = softmax probability of the correct class
      alpha = per-class weight (higher for rare classes)
      gamma = focusing parameter (typically 2.0)
              gamma=0 → standard cross entropy
              gamma=2 → well-trained examples barely contribute to loss

    Args:
        alpha: list of per-class weights, length = n_classes
               e.g. [0.5, 1.0, 1.0, 2.0, 4.0, 1.5, 1.5, 2.0]
        gamma: focusing parameter (default 2.0)
        label_smoothing: avoid overconfident predictions (default 0.1)
                         Replaces one-hot [0,0,1,0] with [0.012,0.012,0.9,0.012]
    """

    def __init__(
        self,
        alpha: List[float],
        gamma: float = 2.0,
        label_smoothing: float = 0.1,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: (B, C) — raw model output (before softmax)
            targets: (B,) — integer class indices

        Returns:
            Scalar loss value
        """
        n_classes = logits.size(-1)

        # Label smoothing: convert integer targets to soft labels
        # Hard: [0, 0, 1, 0, 0, 0, 0, 0]
        # Soft: [0.014, 0.014, 0.9, 0.014, 0.014, 0.014, 0.014, 0.014]
        with torch.no_grad():
            smooth_val = self.label_smoothing / n_classes
            soft_targets = torch.full_like(logits, smooth_val)
            soft_targets.scatter_(1, targets.unsqueeze(1),
                                  1.0 - self.label_smoothing + smooth_val)

        # Cross entropy with soft labels
        log_probs = F.log_softmax(logits, dim=-1)           # (B, C)
        probs = torch.exp(log_probs)                         # (B, C)

        # pt = probability of the CORRECT class
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)

        # Alpha weight for each sample's true class
        alpha_t = self.alpha.to(logits.device)[targets]      # (B,)

        # Standard CE loss (with label smoothing)
        ce_loss = -(soft_targets * log_probs).sum(dim=-1)    # (B,)

        # Apply focal modulation: downweight easy examples
        focal_weight = (1.0 - pt) ** self.gamma              # (B,)

        loss = alpha_t * focal_weight * ce_loss               # (B,)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class MixupLoss(nn.Module):
    """
    Wrapper that applies Mixup blending to any base loss function.

    When Mixup is used, each sample is a blend of two originals:
      mixed_x = lambda * x_a + (1 - lambda) * x_b

    The loss must also blend:
      loss = lambda * base_loss(pred, label_a) + (1-lambda) * base_loss(pred, label_b)

    Usage:
        mixup_loss = MixupLoss(base_loss)
        loss = mixup_loss(logits, labels_a, labels_b, lam)
    """

    def __init__(self, base_loss: nn.Module) -> None:
        super().__init__()
        self.base_loss = base_loss

    def forward(
        self,
        logits: torch.Tensor,
        labels_a: torch.Tensor,
        labels_b: torch.Tensor,
        lam: float,
    ) -> torch.Tensor:
        loss_a = self.base_loss(logits, labels_a)
        loss_b = self.base_loss(logits, labels_b)
        return lam * loss_a + (1.0 - lam) * loss_b


def build_loss(cfg) -> FocalLoss:
    """
    Build the focal loss from config.

    Args:
        cfg: OmegaConf config

    Returns:
        FocalLoss instance
    """
    return FocalLoss(
        alpha=list(cfg.training.class_weights),
        gamma=cfg.training.focal_gamma,
        label_smoothing=cfg.training.label_smoothing,
    )