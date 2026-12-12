"""损失函数：BCE / Focal Loss（正负样本不平衡时）。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Focal Loss：降低易分样本权重，聚焦困难样本。

    alpha 为正类权重（本项目正样本占比低，默认 0.75 相当于上调正类权重）；
    gamma 越大，对易分样本的压制越强。
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt = prob * targets + (1 - prob) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - pt).pow(self.gamma) * bce
        return loss.mean()


def build_loss(name: str = "focal", gamma: float = 2.0, alpha: float = 0.75) -> nn.Module:
    name = name.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "focal":
        return FocalLoss(alpha=alpha, gamma=gamma)
    raise ValueError(f"未知损失函数：{name}")
