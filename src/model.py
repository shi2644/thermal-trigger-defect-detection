"""PyTorch 主模型：ResNet-50 帧级特征 + LSTM / Attention 时序聚合 + 遥测融合。

项目背景描述：
    「基于 PyTorch 构建视频时序模型（ResNet 帧级特征 + LSTM 时序聚合），
      从连续录像中判定应当触发的时间点」

消融开关：
- temporal: lstm | attention | mean
- use_telemetry: true | false
- 单帧 vs 多帧：把 data.window_s 改为 0.5s（T=1）即可对比
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class AttentionPool(nn.Module):
    """对 T 个时序特征做加性注意力加权求和。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, max(dim // 4, 32)),
            nn.Tanh(),
            nn.Linear(max(dim // 4, 32), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        weights = torch.softmax(self.score(x).squeeze(-1), dim=1)  # (B, T)
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class TriggerNet(nn.Module):
    def __init__(
        self,
        telemetry_dim: int = 4,
        pretrained: bool = True,
        temporal: str = "lstm",
        lstm_hidden: int = 256,
        dropout: float = 0.3,
        use_telemetry: bool = True,
    ) -> None:
        super().__init__()
        if temporal not in {"lstm", "attention", "mean"}:
            raise ValueError(f"未知 temporal 类型：{temporal}")

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)
        feature_dim = backbone.fc.in_features  # 2048
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.temporal_type = temporal
        self.use_telemetry = use_telemetry

        if temporal in {"lstm", "attention"}:
            self.temporal = nn.LSTM(
                feature_dim, lstm_hidden, batch_first=True, num_layers=1
            )
            self.attention = AttentionPool(lstm_hidden) if temporal == "attention" else None
            temporal_dim = lstm_hidden
        else:
            temporal_dim = feature_dim

        if use_telemetry:
            self.telemetry = nn.Sequential(
                nn.Linear(telemetry_dim, 32),
                nn.GELU(),
                nn.Linear(32, 32),
            )
            fusion_dim = temporal_dim + 32
        else:
            self.telemetry = None
            fusion_dim = temporal_dim

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = trainable

    def forward(self, frames: torch.Tensor, telemetry: torch.Tensor) -> torch.Tensor:
        # frames: (B, T, 3, H, W)
        b, t, c, h, w = frames.shape
        features = self.backbone(frames.reshape(b * t, c, h, w))
        features = features.reshape(b, t, -1)  # (B, T, 2048)

        if self.temporal_type == "mean":
            video_feat = features.mean(dim=1)
        else:
            outputs, _ = self.temporal(features)
            if self.temporal_type == "attention":
                video_feat = self.attention(outputs)
            else:
                video_feat = outputs[:, -1]

        if self.use_telemetry and self.telemetry is not None:
            video_feat = torch.cat([video_feat, self.telemetry(telemetry)], dim=1)

        return self.head(video_feat).squeeze(-1)
