"""统一的模型层 / 业务层评估入口（基线模型与 PyTorch 模型共用）。"""

from __future__ import annotations

import pandas as pd

from .metrics import binary_metrics, per_device_metrics
from .postprocess import (
    Interval,
    analyze_device_predictions,
    match_intervals_to_points,
)
from .synthetic import load_labels, load_pir


def model_layer(
    pred_df: pd.DataFrame, threshold: float
) -> tuple[dict, pd.DataFrame]:
    """逐窗口二分类指标（整体 + 分设备）。"""
    overall = binary_metrics(pred_df["label"], pred_df["prob"], threshold)
    per_device = per_device_metrics(pred_df, "prob", threshold)
    return overall, per_device


def business_layer(
    cfg: dict,
    pred_df: pd.DataFrame,
    threshold: float,
    device_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐设备事件匹配 → 漏抓 / 多抓清单。"""
    if device_ids is None:
        device_ids = sorted(pred_df["device_id"].unique())
    summaries: list[dict] = []
    defects: list[dict] = []
    for device_id in device_ids:
        part = pred_df[pred_df["device_id"] == device_id].sort_values("timestamp_s")
        if part.empty:
            continue
        summary, device_defects, _ = analyze_device_predictions(
            cfg,
            device_id,
            part["timestamp_s"].to_numpy(),
            part["prob"].to_numpy(),
            threshold,
        )
        summaries.append(summary)
        defects.extend(device_defects)
    return pd.DataFrame(summaries), pd.DataFrame(defects)


def aggregate_business(summary_df: pd.DataFrame) -> dict:
    """把逐设备业务指标聚合成总体指标。"""
    if summary_df.empty:
        return {}
    s = summary_df.sum(numeric_only=True)
    n_model = int(s["n_model_events"])
    n_pir = int(s["n_pir_triggers"])
    n_gt = int(s["n_gt_events"])
    matched = int(s["matched"])
    missed = int(s["missed"])
    false = int(s["false_trigger"])
    agg = {
        "n_devices": len(summary_df),
        "n_model_events": n_model,
        "n_pir_triggers": n_pir,
        "n_gt_events": n_gt,
        "matched": matched,
        "missed": missed,
        "false_trigger": false,
        "missed_rate": missed / n_model if n_model else 0.0,
        "false_trigger_rate": false / n_pir if n_pir else 0.0,
        "model_event_precision": matched / n_model if n_model else 0.0,
        "model_event_recall": matched / n_gt if n_gt else 0.0,
        "missed_genuine": int(s["missed_genuine"]),
        "missed_model_fp": int(s["missed_model_fp"]),
        "false_genuine": int(s["false_genuine"]),
        "false_model_fn": int(s["false_model_fn"]),
        "pir_true_missed": int(s["pir_true_missed"]),
        "pir_true_false": int(s["pir_true_false"]),
        "pir_true_missed_rate": int(s["pir_true_missed"]) / n_gt if n_gt else 0.0,
        "pir_true_false_rate": int(s["pir_true_false"]) / n_pir if n_pir else 0.0,
    }
    return agg


def oracle_business_layer(cfg: dict, device_ids: list[str]) -> pd.DataFrame:
    """用 GT 事件区间代替模型输出，得到 PIR 的真实缺陷率（仅合成数据可做）。

    这是评估「模型误报 vs PIR 真实缺陷」的参照系：
    若模型的漏抓率与 oracle 接近，说明模型没有引入额外误报。
    """
    tolerance = float(cfg["postprocess"]["tolerance_s"])
    rows = []
    for device_id in device_ids:
        labels = load_labels(cfg, device_id)
        gt = [
            Interval(float(s), float(e))
            for s, e in zip(labels["event_starts"], labels["event_ends"])
        ]
        pir = load_pir(cfg, device_id)
        result = match_intervals_to_points(gt, pir, tolerance)
        n_gt, n_pir = len(gt), len(pir)
        missed = len(result["unmatched_intervals"])
        false = len(result["unmatched_points"])
        rows.append(
            {
                "device_id": device_id,
                "n_gt_events": n_gt,
                "n_pir_triggers": n_pir,
                "matched": len(result["matches"]),
                "true_missed": missed,
                "true_false": false,
                "pir_recall": len(result["matches"]) / n_gt if n_gt else 0.0,
                "true_missed_rate": missed / n_gt if n_gt else 0.0,
                "true_false_rate": false / n_pir if n_pir else 0.0,
            }
        )
    return pd.DataFrame(rows)


def aggregate_oracle(oracle_df: pd.DataFrame) -> dict:
    if oracle_df.empty:
        return {}
    n_gt = int(oracle_df["n_gt_events"].sum())
    n_pir = int(oracle_df["n_pir_triggers"].sum())
    missed = int(oracle_df["true_missed"].sum())
    false = int(oracle_df["true_false"].sum())
    return {
        "n_gt_events": n_gt,
        "n_pir_triggers": n_pir,
        "true_missed": missed,
        "true_false": false,
        "true_missed_rate": missed / n_gt if n_gt else 0.0,
        "true_false_rate": false / n_pir if n_pir else 0.0,
        "pir_recall": int(oracle_df["matched"].sum()) / n_gt if n_gt else 0.0,
    }


def summarize_defects(defects: pd.DataFrame) -> pd.DataFrame:
    """按设备 × 类型汇总缺陷清单。"""
    if defects.empty:
        return pd.DataFrame(columns=["device_id", "type", "count"])
    return (
        defects.groupby(["device_id", "type"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["device_id", "type"])
    )
