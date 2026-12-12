#!/usr/bin/env python
"""课程报告用的补充实验（全部基于 GBDT + 手工特征，本机可跑）。

实验清单
--------
E1 划分协议：随机窗口划分 / 同国跨设备划分 / 整国留出（OOD），量化数据泄漏
E2 特征组消融：温度统计 / 热区形态 / 时序变化 / 遥测 / 全部
E3 窗长消融：0.5 s（单帧）/ 1 s / 2 s / 4 s
E4 业务层敏感性：匹配容差、判定阈值对漏抓率/多抓率的影响
E5 分组置换重要性：语义特征组被打乱后 AUC 的下降

用法：
    python scripts/run_experiments.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import add_predictions, train_baseline
from src.evaluate import aggregate_business, business_layer
from src.features import (
    WINDOW_FEATURES,
    build_feature_table,
    extract_device_features,
    normalize_features_per_device,
)
from src.metrics import binary_metrics, find_best_threshold
from src.synthetic import ensure_dataset, load_meta
from src.utils import ensure_dir, load_config, resolve_path, save_json, set_seed


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
FEATURE_GROUPS: dict[str, list[str]] = {
    "温度统计": [
        f"{name}_{stat}"
        for name in ("mean", "std", "max", "p95", "p99", "max_minus_p95")
        for stat in ("mean", "max", "std")
    ],
    "热区形态": [
        f"{name}_{stat}"
        for name in (
            "hot_area_frac",
            "n_blobs",
            "largest_area_frac",
            "largest_compactness",
            "largest_peak_delta",
            "has_blob",
            "largest_cx",
            "largest_cy",
        )
        for stat in ("mean", "max", "std")
    ],
    "时序变化": ["diff_mean", "diff_max", "centroid_speed", "hot_area_change"],
    "遥测": ["sensor_temp", "ambient_temp", "battery", "sensor_temp_delta"],
}


def _fit_eval(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    seed: int,
) -> tuple[dict, dict, float]:
    """训练 GBDT → 验证集选阈值 → 返回 val/test 指标。"""
    model = train_baseline(train_df, val_df, features, seed=seed)
    val_pred = add_predictions(model, val_df)
    test_pred = add_predictions(model, test_df)
    val_m = binary_metrics(val_pred["label"], val_pred["prob"], model.threshold)
    test_m = binary_metrics(test_pred["label"], test_pred["prob"], model.threshold)
    return val_m, test_m, float(model.threshold)


def _features_for_window(cfg: dict, window_s: float, stride_s: float = 1.0) -> pd.DataFrame:
    """按指定窗长重新提取特征（含逐设备鲁棒标准化），结果缓存到磁盘。"""
    from src.utils import data_dir

    cache = data_dir(cfg) / "features" / f"features_win{window_s:g}s.pkl"
    if cache.exists():
        return pd.read_pickle(cache)

    cfg2 = {**cfg, "data": {**cfg["data"], "window_s": window_s, "stride_s": stride_s}}
    meta = load_meta(cfg2)
    parts = []
    for device_id in meta["device_id"]:
        parts.append(extract_device_features(cfg2, device_id))
    df = pd.concat(parts, ignore_index=True)
    df = normalize_features_per_device(df)
    df = df.merge(meta[["device_id", "country", "split"]], on="device_id", how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


# ---------------------------------------------------------------------------
# E1 划分协议
# ---------------------------------------------------------------------------
def experiment_splits(features: pd.DataFrame, raw_features: pd.DataFrame, seed: int) -> dict:
    meta = features[["device_id", "country", "split"]].drop_duplicates()
    official_train = features[features["split"] == "train"]
    official_val = features[features["split"] == "val"]
    official_test = features[features["split"] == "test"]

    results: dict[str, dict] = {}

    # (a) 官方：整国留出（OOD）
    val_m, test_m, thr = _fit_eval(official_train, official_val, official_test, WINDOW_FEATURES, seed)
    results["整国留出 (OOD)"] = {
        "n_train": len(official_train),
        "n_test": len(official_test),
        "threshold": thr,
        "val_f1": val_m["f1"],
        "test_f1": test_m["f1"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
    }

    # (b) 同国跨设备：train 不含 CN-03 / SEA-03 / AF-03，test = CN-03 + SEA-03
    test_devices = ["CN-03", "SEA-03"]
    same_train = features[~features["device_id"].isin(test_devices + ["AF-03"])]
    same_val = features[features["device_id"] == "AF-03"]
    same_test = features[features["device_id"].isin(test_devices)]
    val_m, test_m, thr = _fit_eval(same_train, same_val, same_test, WINDOW_FEATURES, seed)
    results["同国跨设备"] = {
        "n_train": len(same_train),
        "n_test": len(same_test),
        "threshold": thr,
        "val_f1": val_m["f1"],
        "test_f1": test_m["f1"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
    }

    # (c) 随机窗口划分（同一设备同时出现在 train/test → 泄漏）
    rng = np.random.default_rng(seed)
    df = features.reset_index(drop=True)
    idx = rng.permutation(len(df))
    n_train = int(0.7 * len(df))
    n_val = int(0.15 * len(df))
    rand_train = df.iloc[idx[:n_train]]
    rand_val = df.iloc[idx[n_train : n_train + n_val]]
    rand_test = df.iloc[idx[n_train + n_val :]]
    val_m, test_m, thr = _fit_eval(rand_train, rand_val, rand_test, WINDOW_FEATURES, seed)
    results["随机窗口划分"] = {
        "n_train": len(rand_train),
        "n_test": len(rand_test),
        "threshold": thr,
        "val_f1": val_m["f1"],
        "test_f1": test_m["f1"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
    }

    # (d) 官方划分但使用未标准化特征（跨域阈值漂移）
    raw_train = raw_features[raw_features["split"] == "train"]
    raw_val = raw_features[raw_features["split"] == "val"]
    raw_test = raw_features[raw_features["split"] == "test"]
    val_m, test_m, thr = _fit_eval(raw_train, raw_val, raw_test, WINDOW_FEATURES, seed)
    results["整国留出 + 原始特征"] = {
        "n_train": len(raw_train),
        "n_test": len(raw_test),
        "threshold": thr,
        "val_f1": val_m["f1"],
        "test_f1": test_m["f1"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
    }
    return results


# ---------------------------------------------------------------------------
# E2 特征组消融
# ---------------------------------------------------------------------------
def experiment_feature_groups(features: pd.DataFrame, seed: int) -> dict:
    train = features[features["split"] == "train"]
    val = features[features["split"] == "val"]
    test = features[features["split"] == "test"]
    results: dict[str, dict] = {}
    for name, cols in [("全部", WINDOW_FEATURES), *FEATURE_GROUPS.items()]:
        _, test_m, thr = _fit_eval(train, val, test, cols, seed)
        results[name] = {
            "n_features": len(cols),
            "threshold": thr,
            "test_f1": test_m["f1"],
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
            "test_auc": test_m["roc_auc"],
            "test_pr_auc": test_m["pr_auc"],
        }
    return results


# ---------------------------------------------------------------------------
# E3 窗长消融
# ---------------------------------------------------------------------------
def experiment_windows(cfg: dict, seed: int) -> dict:
    results: dict[str, dict] = {}
    for window_s in (0.5, 1.0, 2.0, 4.0):
        df = _features_for_window(cfg, window_s)
        train = df[df["split"] == "train"]
        val = df[df["split"] == "val"]
        test = df[df["split"] == "test"]
        _, test_m, thr = _fit_eval(train, val, test, WINDOW_FEATURES, seed)
        results[f"{window_s:g}s"] = {
            "n_frames_per_window": max(1, round(window_s * float(cfg["data"]["fps"]))),
            "n_test_windows": len(test),
            "threshold": thr,
            "test_f1": test_m["f1"],
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
            "test_auc": test_m["roc_auc"],
            "test_pr_auc": test_m["pr_auc"],
        }
    return results


# ---------------------------------------------------------------------------
# E4 业务层敏感性
# ---------------------------------------------------------------------------
def experiment_business_sensitivity(cfg: dict, threshold: float, test_pred: pd.DataFrame) -> dict:
    result: dict[str, dict] = {"tolerance_sweep": {}, "threshold_sweep": {}}

    for tol in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        cfg2 = {**cfg, "postprocess": {**cfg["postprocess"], "tolerance_s": tol}}
        summary_df, _ = business_layer(cfg2, test_pred, threshold)
        agg = aggregate_business(summary_df)
        result["tolerance_sweep"][f"{tol:g}"] = {
            "missed": agg["missed"],
            "missed_rate": agg["missed_rate"],
            "false_trigger": agg["false_trigger"],
            "false_trigger_rate": agg["false_trigger_rate"],
            "event_precision": agg["model_event_precision"],
            "event_recall": agg["model_event_recall"],
        }

    for thr in (0.3, 0.5, float(threshold), 0.8, 0.9):
        summary_df, _ = business_layer(cfg, test_pred, thr)
        agg = aggregate_business(summary_df)
        model_m = binary_metrics(test_pred["label"], test_pred["prob"], thr)
        result["threshold_sweep"][f"{thr:.3f}"] = {
            "window_f1": model_m["f1"],
            "window_precision": model_m["precision"],
            "window_recall": model_m["recall"],
            "n_model_events": agg["n_model_events"],
            "missed_rate": agg["missed_rate"],
            "false_trigger_rate": agg["false_trigger_rate"],
            "event_precision": agg["model_event_precision"],
            "event_recall": agg["model_event_recall"],
        }
    return result


# ---------------------------------------------------------------------------
# E5 分组置换重要性
# ---------------------------------------------------------------------------
def experiment_group_importance(
    features: pd.DataFrame, threshold: float, seed: int
) -> dict:
    from src.baseline import train_baseline as _train

    train = features[features["split"] == "train"]
    val = features[features["split"] == "val"]
    test = features[features["split"] == "test"]
    model = _train(train, val, WINDOW_FEATURES, seed=seed)
    base_pred = add_predictions(model, test)
    base_auc = binary_metrics(base_pred["label"], base_pred["prob"], threshold)["roc_auc"]

    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for name, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(5):
            shuffled = test.copy()
            perm = rng.permutation(len(shuffled))
            shuffled[cols] = shuffled[cols].to_numpy()[perm]
            pred = add_predictions(model, shuffled)
            m = binary_metrics(pred["label"], pred["prob"], threshold)
            drops.append(base_auc - m["roc_auc"])
        out[name] = {
            "auc_drop_mean": float(np.mean(drops)),
            "auc_drop_std": float(np.std(drops)),
            "n_features": len(cols),
        }
    return {"base_auc": float(base_auc), "groups": out}


# ---------------------------------------------------------------------------
# E1b 控制变量泄漏实验（测试集完全相同，只改训练集是否含同设备/同国数据）
# ---------------------------------------------------------------------------
def experiment_leakage_controlled(features: pd.DataFrame, seed: int) -> dict:
    df = features.reset_index(drop=True)
    rng = np.random.default_rng(seed)

    def _run(test_devices: list[str]) -> dict:
        target = df[df["device_id"].isin(test_devices)].reset_index(drop=True)
        order = rng.permutation(len(target))
        half = len(target) // 2
        test_windows = target.iloc[order[:half]]
        held_windows = target.iloc[order[half:]]
        others = df[~df["device_id"].isin(test_devices)]
        val = others[others["device_id"] == "AF-03"]
        clean_train = others[others["device_id"] != "AF-03"]
        _, clean_m, _ = _fit_eval(clean_train, val, test_windows, WINDOW_FEATURES, seed)
        _, leak_m, _ = _fit_eval(
            pd.concat([clean_train, held_windows]), val, test_windows, WINDOW_FEATURES, seed
        )
        return {
            "test_devices": test_devices,
            "n_test_windows": len(test_windows),
            "clean": {
                "test_f1": clean_m["f1"],
                "test_auc": clean_m["roc_auc"],
                "test_recall": clean_m["recall"],
                "test_precision": clean_m["precision"],
            },
            "leaky": {
                "test_f1": leak_m["f1"],
                "test_auc": leak_m["roc_auc"],
                "test_recall": leak_m["recall"],
                "test_precision": leak_m["precision"],
            },
            "f1_gain": leak_m["f1"] - clean_m["f1"],
            "auc_gain": leak_m["roc_auc"] - clean_m["roc_auc"],
        }

    return {
        "same_device_leak": _run(["CN-03", "SEA-03"]),
        "same_country_leak": _run(["EU-01", "EU-02", "EU-03"]),
    }


def main() -> None:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    ensure_dataset(cfg, verbose=False)

    out_dir = ensure_dir(resolve_path(cfg["outputs"]["root"]) / "reports")
    print("[load] 读取已缓存窗口特征表 ...")
    features = build_feature_table(cfg, force=False, verbose=False)

    # 原始（未标准化）特征表：直接重新提取，不做逐设备标准化
    meta = load_meta(cfg)
    parts = [extract_device_features(cfg, d) for d in meta["device_id"]]
    raw_features = pd.concat(parts, ignore_index=True).merge(
        meta[["device_id", "country", "split"]], on="device_id", how="left"
    )

    print("\n[E1] 划分协议对比 ...")
    e1 = experiment_splits(features, raw_features, seed)
    for k, v in e1.items():
        print(f"      {k:<22s} F1={v['test_f1']:.4f}  AUC={v['test_auc']:.4f}  R={v['test_recall']:.3f}")

    print("\n[E1b] 控制变量泄漏实验 ...")
    e1b = experiment_leakage_controlled(features, seed)
    for name, key in (("同设备泄漏", "same_device_leak"), ("同国泄漏", "same_country_leak")):
        r = e1b[key]
        print(f"      {name}: clean F1={r['clean']['test_f1']:.4f} → leaky F1={r['leaky']['test_f1']:.4f} "
              f"(ΔF1={r['f1_gain']:+.4f}, ΔAUC={r['auc_gain']:+.4f})")

    print("\n[E2] 特征组消融 ...")
    e2 = experiment_feature_groups(features, seed)
    for k, v in e2.items():
        print(f"      {k:<6s} ({v['n_features']:2d} 维)  F1={v['test_f1']:.4f}  AUC={v['test_auc']:.4f}")

    print("\n[E3] 窗长消融 ...")
    e3 = experiment_windows(cfg, seed)
    for k, v in e3.items():
        print(f"      {k:<5s} ({v['n_frames_per_window']} 帧)  F1={v['test_f1']:.4f}  AUC={v['test_auc']:.4f}")

    print("\n[E4] 业务层敏感性 ...")
    model = train_baseline(
        features[features["split"] == "train"],
        features[features["split"] == "val"],
        WINDOW_FEATURES,
        seed=seed,
    )
    test_pred = add_predictions(model, features[features["split"] == "test"])
    e4 = experiment_business_sensitivity(cfg, float(model.threshold), test_pred)
    for k, v in e4["tolerance_sweep"].items():
        print(f"      容差 ±{k}s：漏抓 {v['missed']} ({v['missed_rate']:.2%})，"
              f"多抓 {v['false_trigger']} ({v['false_trigger_rate']:.2%})")

    print("\n[E5] 分组置换重要性 ...")
    e5 = experiment_group_importance(features, float(model.threshold), seed)
    for k, v in e5["groups"].items():
        print(f"      {k:<6s} ΔAUC={v['auc_drop_mean']:.3f} ± {v['auc_drop_std']:.3f}")

    save_json(
        {"config": {"seed": seed}, "E1_splits": e1, "E1b_leakage": e1b,
         "E2_feature_groups": e2, "E3_windows": e3, "E4_business": e4,
         "E5_importance": e5},
        out_dir / "experiments_extra.json",
    )

    # 供报告直接引用的宽表
    pd.DataFrame(e1).T.to_csv(out_dir / "table_splits.csv")
    pd.DataFrame(e2).T.to_csv(out_dir / "table_feature_groups.csv")
    pd.DataFrame(e3).T.to_csv(out_dir / "table_windows.csv")
    pd.DataFrame(e4["tolerance_sweep"]).T.to_csv(out_dir / "table_tolerance.csv")
    pd.DataFrame(e4["threshold_sweep"]).T.to_csv(out_dir / "table_threshold.csv")
    print(f"\n[done] 结果 → {out_dir / 'experiments_extra.json'}")


if __name__ == "__main__":
    main()
