"""热成像帧级手工特征 + 滑窗聚合（本机 sklearn 基线使用）。

设计动机
--------
真实 PyTorch 模型在 Kaggle GPU 上训练；本机（Windows ARM64）装不了 torch，
因此提供一套可解释的手工特征 + 梯度提升树基线，保证**完整业务链路**
（数据 → 滑窗 → 模型 → 事件匹配 → 漏抓/多抓清单）在本机即可跑通、可复现。

特征围绕「小目标热源 vs 大面积热扰动」设计：
- 温度统计：均值 / 方差 / 分位数 / 极值
- 局部对比：max - p95、超过 median+3*MAD 的热点占比
- 连通域：热点数量、最大连通域面积、紧致度、峰值温差、质心
- 时序：帧间差分、质心位移、热点面积变化
- 遥测：设备温度 / 环境温度 / 电量及其变化
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .synthetic import load_frames, load_labels, load_telemetry
from .utils import data_dir, ensure_dir

FRAME_FEATURES = [
    "mean",
    "std",
    "max",
    "p95",
    "p99",
    "max_minus_p95",
    "hot_area_frac",
    "n_blobs",
    "largest_area_frac",
    "largest_compactness",
    "largest_peak_delta",
    "has_blob",
    "largest_cx",
    "largest_cy",
]

TEMPORAL_FEATURES = ["diff_mean", "diff_max", "centroid_speed", "hot_area_change"]
TELEMETRY_FEATURES = ["sensor_temp", "ambient_temp", "battery", "sensor_temp_delta"]

WINDOW_FEATURES: list[str] = (
    [f"{name}_{stat}" for name in FRAME_FEATURES for stat in ("mean", "max", "std")]
    + TEMPORAL_FEATURES
    + TELEMETRY_FEATURES
)


def decode_frames(frames_u8: np.ndarray, temp_min: float, temp_max: float) -> np.ndarray:
    """uint8 → 摄氏温度。"""
    return temp_min + frames_u8.astype(np.float32) / 255.0 * (temp_max - temp_min)


def _frame_features(frame: np.ndarray) -> np.ndarray:
    """单帧热成像 → 14 维特征。"""
    h, w = frame.shape
    med = float(np.median(frame))
    mad = float(np.median(np.abs(frame - med))) + 1e-3
    hot = frame > med + 3.0 * mad

    p95, p99 = np.percentile(frame, [95, 99])
    mx = float(frame.max())

    labeled, n = ndimage.label(hot)
    if n > 0:
        areas = np.bincount(labeled.ravel())[1:]
        idx = int(np.argmax(areas)) + 1
        area = float(areas[idx - 1])
        sl = ndimage.find_objects(labeled, max_label=idx)[idx - 1]
        bbox_area = max((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start), 1)
        compactness = area / bbox_area
        blob_values = frame[labeled == idx]
        peak_delta = float(blob_values.max() - med) if blob_values.size else 0.0
        cy, cx = ndimage.center_of_mass(hot, labeled, idx)
        cx_n, cy_n = float(cx / max(w - 1, 1)), float(cy / max(h - 1, 1))
        largest_area = area / (h * w)
        has_blob = 1.0
    else:
        compactness = 0.0
        peak_delta = 0.0
        cx_n = cy_n = 0.5
        largest_area = 0.0
        has_blob = 0.0

    return np.array(
        [
            float(frame.mean()),
            float(frame.std()),
            mx,
            float(p95),
            float(p99),
            mx - float(p95),
            float(hot.mean()),
            float(min(n, 5)),
            largest_area,
            compactness,
            peak_delta,
            has_blob,
            cx_n,
            cy_n,
        ],
        dtype=np.float32,
    )


def extract_device_features(cfg: dict, device_id: str) -> pd.DataFrame:
    """把一台设备的连续录像切成滑窗，输出窗口级特征与标签。

    窗口定义：锚点 s 覆盖 [s, s+window_s)，帧索引 [s*fps, (s+window_s)*fps)。
    标签：窗内可见帧占比 ≥ positive_frame_ratio → 1。
    """
    data_cfg = cfg["data"]
    fps = data_cfg["fps"]
    window_s = float(data_cfg["window_s"])
    win_frames = max(1, round(window_s * fps))
    temp_min, temp_max = float(data_cfg["temp_min"]), float(data_cfg["temp_max"])

    frames_u8 = np.asarray(load_frames(cfg, device_id))
    labels = load_labels(cfg, device_id)
    telemetry = load_telemetry(cfg, device_id)
    duration = data_cfg["duration_s"]
    n_frames = frames_u8.shape[0]

    decoded = decode_frames(frames_u8, temp_min, temp_max)
    frame_feat = np.stack([_frame_features(decoded[i]) for i in range(n_frames)])

    # 帧间差分 / 质心速度
    abs_diff = np.abs(np.diff(decoded, axis=0))
    diff_mean = abs_diff.mean(axis=(1, 2))
    diff_max = abs_diff.max(axis=(1, 2))
    cx, cy = frame_feat[:, 12], frame_feat[:, 13]
    has_blob = frame_feat[:, 11]
    centroid_speed = np.zeros(n_frames - 1, dtype=np.float32)
    both = (has_blob[:-1] > 0) & (has_blob[1:] > 0)
    centroid_speed[both] = np.sqrt(
        (cx[1:] - cx[:-1])[both] ** 2 + (cy[1:] - cy[:-1])[both] ** 2
    )
    hot_area = frame_feat[:, 6]
    hot_area_change = np.abs(np.diff(hot_area))

    rows: list[dict] = []
    max_anchor = round(duration - window_s)  # 含
    for s in range(0, max_anchor + 1, max(1, data_cfg["stride_s"])):
        start = s * fps
        end = start + win_frames
        if end > n_frames:
            break

        window = frame_feat[start:end]
        record: dict = {}
        for j, name in enumerate(FRAME_FEATURES):
            values = window[:, j]
            record[f"{name}_mean"] = float(values.mean())
            record[f"{name}_max"] = float(values.max())
            record[f"{name}_std"] = float(values.std())

        seg_diff_mean = diff_mean[start : end - 1]
        seg_diff_max = diff_max[start : end - 1]
        seg_speed = centroid_speed[start : end - 1]
        seg_area_change = hot_area_change[start : end - 1]
        record["diff_mean"] = float(seg_diff_mean.mean()) if seg_diff_mean.size else 0.0
        record["diff_max"] = float(seg_diff_max.max()) if seg_diff_max.size else 0.0
        record["centroid_speed"] = float(seg_speed.mean()) if seg_speed.size else 0.0
        record["hot_area_change"] = (
            float(seg_area_change.mean()) if seg_area_change.size else 0.0
        )

        tele_idx = min(s, len(telemetry) - 1)
        tele_prev = max(0, tele_idx - 10)
        record["sensor_temp"] = float(telemetry["sensor_temp"].iloc[tele_idx])
        record["ambient_temp"] = float(telemetry["ambient_temp"].iloc[tele_idx])
        record["battery"] = float(telemetry["battery"].iloc[tele_idx])
        record["sensor_temp_delta"] = float(
            telemetry["sensor_temp"].iloc[tele_idx]
            - telemetry["sensor_temp"].iloc[tele_prev]
        )

        visible = labels["frame_visible"][start:end]
        label = float(visible.mean() >= float(data_cfg["positive_frame_ratio"]))
        record["device_id"] = device_id
        record["anchor_s"] = float(s)
        record["timestamp_s"] = float(s)  # 窗口起点（后处理按区间匹配）
        record["label"] = label
        rows.append(record)

    df = pd.DataFrame(rows)
    # 保证列顺序稳定
    return df[["device_id", "anchor_s", "timestamp_s", "label", *WINDOW_FEATURES]]


def normalize_features_per_device(
    df: pd.DataFrame, feature_names: list[str] | None = None
) -> pd.DataFrame:
    """按设备做鲁棒标准化（median / IQR）。

    为什么必须做：
    不同国家/场景的绝对温度差异很大（北欧雪原 vs 非洲草原），直接用原始温度
    特征会让模型学到「场景偏移」，换到未见过的国家时概率整体漂移，固定阈值失效。
    离线分析场景下每台设备的整段录像都可用，因此可以用该设备自身的
    median/IQR 做无标签的逐设备校准，把特征变成「相对本场景」的量。
    """
    feature_names = feature_names or WINDOW_FEATURES
    parts: list[pd.DataFrame] = []
    for _, group in df.groupby("device_id", sort=False):
        g = group.copy()
        median = g[feature_names].median()
        q1 = g[feature_names].quantile(0.25)
        q3 = g[feature_names].quantile(0.75)
        scale = (q3 - q1).replace(0.0, 1.0).clip(lower=1e-3)
        g[feature_names] = (g[feature_names] - median) / scale
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_feature_table(cfg: dict, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """生成 / 读取缓存的全量窗口特征表（已按设备标准化）。"""
    cache = data_dir(cfg) / "features" / "features.pkl"
    if cache.exists() and not force:
        return pd.read_pickle(cache)

    ensure_dir(cache.parent)
    meta = pd.read_csv(data_dir(cfg) / "meta.csv")
    parts: list[pd.DataFrame] = []
    for device_id in meta["device_id"]:
        part = extract_device_features(cfg, device_id)
        parts.append(part)
        if verbose:
            print(f"[feat] {device_id}: {len(part)} windows, 正样本率 {part['label'].mean():.2%}")
    df = pd.concat(parts, ignore_index=True)
    df = normalize_features_per_device(df)
    # 附加划分信息
    df = df.merge(meta[["device_id", "country", "split"]], on="device_id", how="left")
    df.to_pickle(cache)
    if verbose:
        print(f"[feat] 特征表：{df.shape[0]} 行 × {len(WINDOW_FEATURES)} 特征 → {cache}")
    return df


def split_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按设备划分取 train / val / test。"""
    return (
        df[df["split"] == "train"].reset_index(drop=True),
        df[df["split"] == "val"].reset_index(drop=True),
        df[df["split"] == "test"].reset_index(drop=True),
    )
