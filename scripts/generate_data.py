#!/usr/bin/env python
"""生成合成热成像数据集。

用法：
    python scripts/generate_data.py
    python scripts/generate_data.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic import generate_dataset, load_meta
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成热成像触发数据集")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--force", action="store_true", help="覆盖已有数据")
    args = parser.parse_args()

    cfg = load_config(args.config)
    generate_dataset(cfg, force=args.force)

    meta = load_meta(cfg)
    print("\n设备划分：")
    print(meta[["device_id", "country_name", "scene", "split", "n_gt_events", "n_pir_triggers"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
