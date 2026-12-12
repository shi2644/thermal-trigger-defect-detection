"""CPU 友好的滑窗数据集：预解码到内存张量，单通道输入，避免逐样本重复插值。

与 src/dataset.py 的区别：
- 以「设备」为单位一次性把 uint8 帧解码为 float32 张量并缓存（每台约 15 MB）；
- 滑窗只做切片 + 线性缩放，不再逐样本 repeat 成 3 通道或做 ImageNet 标准化；
- 标签与遥测在初始化时向量化计算，__getitem__ 只剩切片与可选增强。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .synthetic import load_frames, load_labels, load_telemetry


class FastWindowDataset(Dataset):
    def __init__(
        self,
        cfg: dict,
        device_ids: list[str],
        augment: bool = False,
        image_size: int = 64,
        input_norm: str = "device",
    ) -> None:
        self.cfg = cfg
        self.device_ids = list(device_ids)
        self.augment = augment
        self.image_size = int(image_size)
        self.input_norm = input_norm

        data = cfg["data"]
        self.fps = int(data["fps"])
        self.window_s = float(data["window_s"])
        self.win_frames = max(1, round(self.window_s * self.fps))
        self.duration = int(data["duration_s"])
        self.positive_ratio = float(data["positive_frame_ratio"])
        self.temp_min = float(data["temp_min"])
        self.temp_max = float(data["temp_max"])

        self.frames: list[torch.Tensor] = []
        self.labels: list[np.ndarray] = []
        self.telemetry: list[torch.Tensor] = []
        self.scale: list[tuple[float, float]] = []
        for device_id in self.device_ids:
            raw = np.asarray(load_frames(cfg, device_id))
            temp = self.temp_min + raw.astype(np.float32) / 255.0 * (
                self.temp_max - self.temp_min
            )
            med = float(np.median(temp))
            q1, q3 = np.percentile(temp, [25, 75])
            iqr = float(max(q3 - q1, 1e-3))
            self.scale.append((med, iqr))
            self.frames.append(torch.from_numpy(temp))  # (N, H, W) float32
            visible = load_labels(cfg, device_id)["frame_visible"]
            self.labels.append(visible)
            self.telemetry.append(self._telemetry_tensor(cfg, device_id))

        self.index: list[tuple[int, int]] = []
        for di in range(len(self.device_ids)):
            for s in range(self.duration - int(np.ceil(self.window_s)) + 1):
                self.index.append((di, s))

    @staticmethod
    def _telemetry_tensor(cfg: dict, device_id: str) -> torch.Tensor:
        tele = load_telemetry(cfg, device_id)
        duration = int(cfg["data"]["duration_s"])
        sensor = tele["sensor_temp"].to_numpy(dtype=np.float32)[:duration]
        ambient = tele["ambient_temp"].to_numpy(dtype=np.float32)[:duration]
        battery = tele["battery"].to_numpy(dtype=np.float32)[:duration]
        prev = np.roll(sensor, 10)
        prev[:10] = sensor[:10]
        feat = np.stack(
            [sensor / 50.0, ambient / 50.0, battery / 100.0, (sensor - prev) / 5.0],
            axis=1,
        )
        return torch.from_numpy(feat)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        di, s = self.index[idx]
        start = s * self.fps
        x = self.frames[di][start : start + self.win_frames]  # (T, H, W) 视图

        if self.input_norm == "device":
            # 逐设备中位数 / IQR 校准：把绝对温度变成「相对本场景」的量，
            # 与手工特征链路的逐设备标准化保持一致（离线分析下无标签可用）
            med, iqr = self.scale[di]
            x = (x - med) / iqr
        else:
            x = (x - self.temp_min) / (self.temp_max - self.temp_min)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[-1])
            x = x + torch.randn(1).item() * 0.05       # 整体温度漂移
            x = x + torch.randn_like(x) * 0.02         # 传感器噪声

        if self.image_size != x.shape[-1]:
            x = torch.nn.functional.interpolate(
                x.unsqueeze(1), size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            ).squeeze(1)

        visible = self.labels[di][start : start + self.win_frames]
        label = float(np.mean(visible) >= self.positive_ratio)
        return {
            "frames": x.unsqueeze(1),                 # (T, 1, H, W)
            "telemetry": self.telemetry[di][min(s, self.duration - 1)],
            "label": torch.tensor(label, dtype=torch.float32),
            "device_idx": torch.tensor(di, dtype=torch.long),
            "anchor_s": torch.tensor(s, dtype=torch.long),
        }
