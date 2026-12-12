#!/usr/bin/env python
"""阈值校准分析：跨域场景下「验证集选阈值」为什么会失效，如何修。

比较三种阈值策略：
1. val   —— 验证集 F1 最优阈值（标准做法）
2. half  —— 固定 0.5
3. prev  —— 患病率匹配分位数阈值：取测试集分数的 (1 - 验证集正样本率) 分位数
4. oracle—— 测试集 F1 最优阈值（仅作上界，不可部署）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import aggregate_business, business_layer
from src.features import build_feature_table
from src.baseline import add_predictions, load_model
from src.metrics import binary_metrics, find_best_threshold
from src.utils import load_config, resolve_path, save_json


def _eval(df: pd.DataFrame, val_rate: float, thr: float, thr_name: str, cfg: dict) -> dict:
    m = binary_metrics(df["label"], df["prob"], thr)
    summary, _ = business_layer(cfg, df, thr)
    b = aggregate_business(summary)
    return {
        "strategy": thr_name,
        "threshold": float(thr),
        "window_f1": m["f1"],
        "window_precision": m["precision"],
        "window_recall": m["recall"],
        "missed_rate": b["missed_rate"],
        "false_trigger_rate": b["false_trigger_rate"],
        "event_precision": b["model_event_precision"],
        "event_recall": b["model_event_recall"],
        "n_model_events": b["n_model_events"],
        "val_rate": val_rate,
    }


def _fine_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """在全部相邻分数中点里搜索 F1 最优阈值（比分位数网格更接近真实上界）。"""
    cands = np.unique(y_prob)
    if len(cands) > 1:
        cands = (cands[:-1] + cands[1:]) / 2.0
    best_thr, best_f1 = 0.5, -1.0
    for thr in cands:
        f1 = binary_metrics(y_true, y_prob, float(thr))["f1"]
        if f1 > best_f1:
            best_thr, best_f1 = float(thr), float(f1)
    return best_thr


def analyze(name: str, val_df: pd.DataFrame, test_df: pd.DataFrame, cfg: dict,
            window_s: float = 2.0) -> dict:
    cfg = {**cfg, "data": {**cfg["data"], "window_s": window_s}}
    val_rate = float(val_df["label"].mean())
    val_thr, _ = find_best_threshold(val_df["label"], val_df["prob"])
    prev_thr = float(np.quantile(test_df["prob"].to_numpy(), 1.0 - val_rate))
    oracle_thr = _fine_threshold(test_df["label"].to_numpy(), test_df["prob"].to_numpy())
    rows = [
        _eval(test_df, val_rate, val_thr, "val", cfg),
        _eval(test_df, val_rate, 0.5, "half", cfg),
        _eval(test_df, val_rate, prev_thr, "prevalence", cfg),
        _eval(test_df, val_rate, oracle_thr, "oracle", cfg),
    ]
    return {
        "model": name,
        "val_auc": float(binary_metrics(val_df["label"], val_df["prob"], 0.5)["roc_auc"]),
        "test_auc": float(binary_metrics(test_df["label"], test_df["prob"], 0.5)["roc_auc"]),
        "val_prob_mean": float(val_df["prob"].mean()),
        "test_prob_mean": float(test_df["prob"].mean()),
        "strategies": {r["strategy"]: r for r in rows},
    }


def main() -> None:
    cfg = load_config()
    out = PROJECT_ROOT / "outputs" / "reports"

    features = build_feature_table(cfg, force=False, verbose=False)
    model = load_model(resolve_path(cfg["outputs"]["root"]) / "baseline_model.joblib")
    val_df = add_predictions(model, features[features["split"] == "val"].reset_index(drop=True))
    test_df = add_predictions(model, features[features["split"] == "test"].reset_index(drop=True))
    results = {"GBDT(手工特征)": analyze("GBDT(手工特征)", val_df, test_df, cfg)}

    for tag, label, win in (("lstm", "CNN+LSTM", 2.0), ("mean", "CNN+Mean", 2.0),
                            ("single_frame", "CNN 单帧", 0.5),
                            ("no_telemetry", "CNN 去遥测", 2.0),
                            ("raw_input", "CNN 未校准", 2.0)):
        d = PROJECT_ROOT / "outputs" / "cnn" / tag
        if not (d / "val_predictions.csv").exists():
            continue
        results[label] = analyze(
            label,
            pd.read_csv(d / "val_predictions.csv"),
            pd.read_csv(d / "test_predictions.csv"),
            cfg,
            window_s=win,
        )

    save_json(results, out / "threshold_analysis.json")
    for name, r in results.items():
        print(f"\n[{name}] val_AUC={r['val_auc']:.3f} test_AUC={r['test_auc']:.3f} "
              f"prob_mean {r['val_prob_mean']:.3f}→{r['test_prob_mean']:.3f}")
        for k, v in r["strategies"].items():
            print(f"   {k:<10s} thr={v['threshold']:.3f} F1={v['window_f1']:.3f} "
                  f"漏抓={v['missed_rate']:.2%} 多抓={v['false_trigger_rate']:.2%}")


if __name__ == "__main__":
    main()
