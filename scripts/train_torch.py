#!/usr/bin/env python
"""PyTorch 主模型训练入口（Kaggle / WSL / Linux GPU）。

本机 Windows ARM64 没有 PyTorch 官方 wheel：
- 本机复现完整业务链路请运行 scripts/run_baseline.py
- 训练 ResNet-50 + LSTM 主模型请在 Kaggle Notebooks 上传本目录后运行本脚本
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    if importlib.util.find_spec("torch") is None:
        print(
            "未检测到 PyTorch。\n"
            "本机（Windows ARM64）无官方 torch wheel，请选择：\n"
            "  1) 在 Kaggle Notebooks 中上传本项目并运行：python scripts/train_torch.py\n"
            "  2) 在 WSL2 / Linux GPU 环境安装 requirements-kaggle.txt 后运行\n"
            "本机可先运行 scripts/run_baseline.py 复现完整业务链路（无需 torch）。"
        )
        return

    from src.torch_train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
