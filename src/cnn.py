"""轻量端到端时序模型（CPU 可训练，不依赖 torchvision）。

与 src/model.py 的 TriggerNet（ResNet-50 + LSTM）结构同构，但帧编码器改为
4 层卷积的轻量 CNN：本机为 Windows ARM64 + 无 torchvision/GPU，ResNet-50 无法加载，
因此用同构小模型完成「手工特征 vs 端到端」「单帧 vs 多帧」「时序聚合方式」
「多模态融合」四组对照实验。报告中如实说明骨干差异。
"""

from __future__ import annotations

import torch
from torch import nn


class FrameEncoder(nn.Module):
    """单帧热成像 (1, H, W) → D 维嵌入（步长卷积，CPU 友好）。"""

    def __init__(self, out_dim: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, out_dim, 3, padding=1), nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (N, 1, H, W)
        f = self.net(x)
        # 小目标热源只占少数像素：平均池化会稀释峰值，故与最大池化拼接
        return torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)


class AttentionPool(nn.Module):
    """加性注意力池化。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class CNNTriggerNet(nn.Module):
    """轻量 CNN + 时序聚合 +（可选）遥测融合。"""

    def __init__(
        self,
        temporal: str = "lstm",
        feat_dim: int = 48,
        hidden: int = 48,
        dropout: float = 0.3,
        use_telemetry: bool = True,
        telemetry_dim: int = 4,
    ) -> None:
        super().__init__()
        if temporal not in {"lstm", "attention", "mean"}:
            raise ValueError(f"未知 temporal：{temporal}")
        self.encoder = FrameEncoder(feat_dim)
        self.temporal_type = temporal
        self.use_telemetry = use_telemetry
        enc_dim = feat_dim * 2  # 平均 + 最大池化拼接

        if temporal in {"lstm", "attention"}:
            self.rnn = nn.LSTM(enc_dim, hidden, batch_first=True)
            self.attn = AttentionPool(hidden) if temporal == "attention" else None
            video_dim = hidden
        else:
            video_dim = enc_dim

        if use_telemetry:
            self.tele = nn.Sequential(
                nn.Linear(telemetry_dim, 32), nn.GELU(), nn.Linear(32, 32)
            )
            fusion_dim = video_dim + 32
        else:
            self.tele = None
            fusion_dim = video_dim

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, frames: torch.Tensor, telemetry: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        feats = self.encoder(frames.reshape(b * t, c, h, w)).reshape(b, t, -1)

        if self.temporal_type == "mean":
            video = feats.mean(dim=1)
        else:
            out, _ = self.rnn(feats)
            video = self.attn(out) if self.temporal_type == "attention" else out[:, -1]

        if self.use_telemetry and self.tele is not None:
            video = torch.cat([video, self.tele(telemetry)], dim=1)
        return self.head(video).squeeze(-1)
