"""PyTorch 滑窗数据集：连续热成像录像 → (T 帧, 遥测向量, 标签)。

仅在安装 torch 的环境（Kaggle / WSL / Linux GPU）导入本模块。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .features import decode_frames
from .synthetic import load_frames, load_labels, load_meta, load_telemetry

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class TriggerWindowDataset(Dataset):
    def __init__(
        self,
        cfg: dict,
        device_ids: list[str],
        augment: bool = False,
        image_size: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device_ids = list(device_ids)
        self.augment = augment
        data_cfg = cfg["data"]
        self.fps = data_cfg["fps"]
        self.window_s = float(data_cfg["window_s"])
        self.win_frames = max(1, round(self.window_s * self.fps))
        self.duration = data_cfg["duration_s"]
        self.positive_ratio = float(data_cfg["positive_frame_ratio"])
        self.image_size = int(image_size or cfg["model"]["image_size"])
        self.use_telemetry = bool(cfg["model"].get("use_telemetry", True))

        # 全部窗口索引（设备 × 锚点）
        self.index: list[tuple[int, int]] = []
        max_anchor = round(self.duration - self.window_s)
        for di in range(len(self.device_ids)):
            for s in range(max_anchor + 1):
                self.index.append((di, s))

        self._frame_cache: dict[int, np.ndarray] = {}
        self._label_cache: dict[int, np.ndarray] = {}
        self._telemetry_cache: dict[int, pd.DataFrame] = {}
        self.temp_min = float(data_cfg["temp_min"])
        self.temp_max = float(data_cfg["temp_max"])

    def __len__(self) -> int:
        return len(self.index)

    def _frames(self, di: int) -> np.ndarray:
        if di not in self._frame_cache:
            self._frame_cache[di] = np.asarray(load_frames(self.cfg, self.device_ids[di]))
        return self._frame_cache[di]

    def _visible(self, di: int) -> np.ndarray:
        if di not in self._label_cache:
            self._label_cache[di] = load_labels(
                self.cfg, self.device_ids[di]
            )["frame_visible"]
        return self._label_cache[di]

    def _telemetry(self, di: int) -> pd.DataFrame:
        if di not in self._telemetry_cache:
            self._telemetry_cache[di] = load_telemetry(self.cfg, self.device_ids[di])
        return self._telemetry_cache[di]

    def __getitem__(self, idx: int) -> dict:
        di, s = self.index[idx]
        start = s * self.fps
        end = start + self.win_frames
        frames_u8 = self._frames(di)[start:end]  # (T, H, W) uint8
        temp = decode_frames(frames_u8, self.temp_min, self.temp_max)  # ℃
        # 归一化到 [-1, 1] 附近，再按 ImageNet 统计量标准化
        temp = (temp - 20.0) / 25.0
        x = torch.from_numpy(temp.astype(np.float32)).unsqueeze(1).repeat(1, 3, 1, 1)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[-1])
            x = x + torch.randn(1).item() * 0.06  # 温度整体漂移
            x = x + torch.randn_like(x) * 0.02

        x = torch.nn.functional.interpolate(
            x, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )
        x = (x - IMAGENET_MEAN) / IMAGENET_STD

        visible = self._visible(di)[start:end]
        label = float(np.mean(visible) >= self.positive_ratio)

        tele_df = self._telemetry(di)
        ti = min(s, len(tele_df) - 1)
        tp = max(0, ti - 10)
        telemetry = torch.tensor(
            [
                float(tele_df["sensor_temp"].iloc[ti]) / 50.0,
                float(tele_df["ambient_temp"].iloc[ti]) / 50.0,
                float(tele_df["battery"].iloc[ti]) / 100.0,
                float(
                    tele_df["sensor_temp"].iloc[ti] - tele_df["sensor_temp"].iloc[tp]
                )
                / 5.0,
            ],
            dtype=torch.float32,
        )
        return {
            "frames": x,
            "telemetry": telemetry,
            "label": torch.tensor(label, dtype=torch.float32),
            "device_idx": torch.tensor(di, dtype=torch.long),
            "anchor_s": torch.tensor(s, dtype=torch.long),
        }


def make_dataloaders(
    cfg: dict,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, list[str]]]:
    """按 meta.csv 的 split 构建 train / val / test DataLoader。"""
    meta = load_meta(cfg)
    device_map = {
        split: meta.loc[meta["split"] == split, "device_id"].tolist()
        for split in ("train", "val", "test")
    }
    train_ds = TriggerWindowDataset(cfg, device_map["train"], augment=True)
    val_ds = TriggerWindowDataset(cfg, device_map["val"], augment=False)
    test_ds = TriggerWindowDataset(cfg, device_map["test"], augment=False)

    bs = int(batch_size or cfg["train"]["batch_size"])
    nw = int(num_workers if num_workers is not None else cfg["train"]["num_workers"])
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=nw,
        pin_memory=torch.cuda.is_available(), drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader, device_map
