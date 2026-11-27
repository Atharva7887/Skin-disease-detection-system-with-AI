"""Training losses. All accept per-class weights so the class-imbalance handling stays comparable."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): down-weights easy, well-classified examples by (1 - p_t)^gamma.

    ``weight`` plays the role of the per-class alpha. gamma = 0 gives (weighted) cross-entropy.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target[:, None])[:, 0]
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            w = self.weight[target]
            return (loss * w).sum() / w.sum()
        return loss.mean()


class WeightedSoftTargetCE(nn.Module):
    """Cross-entropy against soft targets (MixUp / CutMix), with per-class weights.

    Each sample is weighted by the class weights mixed in the same proportion as its target.
    """

    def __init__(self, weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, soft_target: torch.Tensor) -> torch.Tensor:
        loss = -(soft_target * F.log_softmax(logits.float(), dim=1)).sum(1)
        if self.weight is not None:
            w = soft_target @ self.weight
            return (loss * w).sum() / w.sum()
        return loss.mean()
