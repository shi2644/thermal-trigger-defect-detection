#!/usr/bin/env python
"""消融：逐设备鲁棒标准化对跨域泛化的影响。

对比：
- raw        原始特征（绝对温度）
- normalized 按设备 median/IQR 标准化（主流程默认）

用法：
    python scripts/run_ablation_normalization.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.baseline import add_predictions, train_baseline
from src.features import (
    WINDOW_FEATURES,
    extract_device_features,
    split_feature_table,
)
from src.metrics import binary_metrics
from src.synthetic import ensure_dataset, load_meta
from src.utils import (
    ensure_dir,
    load_config,
    resolve_path,
    save_json,
    set_seed,
)


def _metrics(pred: pd.DataFrame, threshold: float) -> dict:
    m = binary_metrics(pred["label"], pred["prob"], threshold)
    return {k: m[k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")}


def main() -> None:
    parser = argparse.ArgumentParser(description="逐设备标准化消融")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    ensure_dataset(cfg)
    meta = load_meta(cfg)

    print("[ablation] 提取原始特征（不做逐设备标准化）...")
    parts = []
    for device_id in meta["device_id"]:
        part = extract_device_features(cfg, device_id)
        parts.append(part)
        print(f"  {device_id}: {len(part)} windows")
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.merge(meta[["device_id", "country", "split"]], on="device_id", how="left")

    train_df, val_df, test_df = split_feature_table(raw)
    model = train_baseline(train_df, val_df, WINDOW_FEATURES, seed=int(cfg["seed"]))
    val_pred = add_predictions(model, val_df)
    test_pred = add_predictions(model, test_df)
    val_metrics = _metrics(val_pred, model.threshold)
    raw_metrics = _metrics(test_pred, model.threshold)

    # 读取主流程（已标准化）的测试集结果
    report_path = resolve_path(cfg["outputs"]["root"]) / "reports" / "baseline_metrics.json"
    normalized_metrics = {}
    if report_path.exists():
        import json

        with open(report_path, "r", encoding="utf-8") as f:
            normalized_metrics = json.load(f)["model"]["test"]
        normalized_metrics = {
            k: normalized_metrics[k]
            for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")
        }

    result = {
        "experiment": "per_device_robust_normalization",
        "threshold_selected_on_val": float(model.threshold),
        "val": val_metrics,
        "raw_test": raw_metrics,
        "normalized_test": normalized_metrics,
        "f1_gain": (
            normalized_metrics.get("f1", 0.0) - raw_metrics["f1"]
            if normalized_metrics
            else None
        ),
    }
    out = ensure_dir(resolve_path(cfg["outputs"]["root"]) / "reports") / "ablation_normalization.json"
    save_json(result, out)

    print("\n对比结果（测试集 = 未参与训练的 EU 国家）：")
    print(f"  原始特征   : P={raw_metrics['precision']:.3f} R={raw_metrics['recall']:.3f} "
          f"F1={raw_metrics['f1']:.3f} AUC={raw_metrics['roc_auc']:.3f}")
    if normalized_metrics:
        print(f"  逐设备标准化: P={normalized_metrics['precision']:.3f} "
              f"R={normalized_metrics['recall']:.3f} F1={normalized_metrics['f1']:.3f} "
              f"AUC={normalized_metrics['roc_auc']:.3f}")
        print(f"  F1 提升    : {result['f1_gain']:+.3f}")
    print(f"  已保存 → {out}")


if __name__ == "__main__":
    main()
