"""通用工具：路径、配置、随机种子、JSON 保存。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# 项目根目录（src 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置；默认读取 configs/default.yaml。"""
    if path is None:
        path = PROJECT_ROOT / "configs" / "default.yaml"
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path) -> Path:
    """相对路径统一相对项目根目录解析。"""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_seed(seed: int) -> None:
    """固定 Python / NumPy 随机种子（PyTorch 侧在训练脚本中另行设置）。"""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str | Path) -> None:
    """保存 JSON（兼容 numpy 标量 / 数组）。"""

    def _default(o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_default)


def data_dir(cfg: dict) -> Path:
    return resolve_path(cfg["data"]["root"])


def outputs_dir(cfg: dict) -> Path:
    return ensure_dir(resolve_path(cfg["outputs"]["root"]))


def list_devices(cfg: dict) -> list[str]:
    """从 meta.csv 读取全部设备 ID（按设备编号排序）。"""
    import pandas as pd

    meta = pd.read_csv(data_dir(cfg) / "meta.csv")
    return meta["device_id"].tolist()
