"""模型层（逐窗口二分类）评估指标。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def binary_metrics(y_true, y_prob, threshold: float) -> dict:
    """Precision / Recall / F1 / AUC / 混淆矩阵。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        "threshold": float(threshold),
        "n": len(y_true),
        "n_positive": int(y_true.sum()),
        "positive_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((y_pred == y_true).mean()) if len(y_true) else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    # 单类别时 AUC 无定义
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def find_best_threshold(y_true, y_prob, mode: str = "f1") -> tuple[float, dict]:
    """在验证集上搜索使 F1 最大的阈值（避免用测试集调阈值）。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    candidates = np.unique(
        np.concatenate(
            [
                np.quantile(y_prob, np.linspace(0.01, 0.99, 99)),
                np.array([0.5]),
            ]
        )
    )
    best_thr, best_score, best_metrics = 0.5, -1.0, None
    for thr in candidates:
        m = binary_metrics(y_true, y_prob, float(thr))
        score = m[mode]
        if score > best_score:
            best_thr, best_score, best_metrics = float(thr), score, m
    return best_thr, best_metrics


def per_device_metrics(
    df: pd.DataFrame, prob_col: str = "prob", threshold: float = 0.5
) -> pd.DataFrame:
    """按设备计算逐窗口指标。"""
    rows = []
    for device_id, group in df.groupby("device_id", sort=True):
        m = binary_metrics(group["label"], group[prob_col], threshold)
        m["device_id"] = device_id
        rows.append(m)
    cols = ["device_id", "n", "n_positive", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    return pd.DataFrame(rows)[cols]
