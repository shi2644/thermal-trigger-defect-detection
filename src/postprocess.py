"""后处理：逐秒概率 → 应触发事件区间 → 与 PIR 实际触发时间戳比对。

匹配规则
--------
1. 对模型概率做滑动平均（抑制单点抖动）；
2. 阈值化后把相邻正类窗口合并为「应触发事件区间」；
3. 每个事件区间与 PIR 时间戳按 **±tolerance_s（默认 2s）** 做一对一贪心匹配：
   - 模型有、PIR 无  → 漏抓（模型认为该触发，设备没触发）
   - PIR 有、模型无  → 多抓（设备触发了，模型认为不该触发）
   - 两边都有        → 一致

时间容差用于吸收 PIR 响应延迟与滑窗输出滞后；容差过小会把正常触发误判为缺陷。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .synthetic import load_labels, load_pir


@dataclass
class Interval:
    start: float
    end: float
    score: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def center(self) -> float:
        return 0.5 * (self.start + self.end)

    def distance_to_point(self, t: float) -> float:
        if self.start <= t <= self.end:
            return 0.0
        return min(abs(t - self.start), abs(t - self.end))


def smooth_probs(probs: np.ndarray, window: int = 3) -> np.ndarray:
    """滑动平均；window<=1 时原样返回。"""
    probs = np.asarray(probs, dtype=float)
    if window <= 1 or len(probs) == 0:
        return probs.copy()
    window = int(window)
    left = window // 2
    right = window - 1 - left
    padded = np.pad(probs, (left, right), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def probs_to_intervals(
    timestamps: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    window_s: float,
    merge_gap: float = 2.0,
    min_event_s: float = 1.0,
) -> list[Interval]:
    """把逐秒正类片段合并成事件区间。

    输入 timestamps 为每个滑窗的锚点（秒），窗口覆盖 [t, t+window_s)。
    相邻正类片段若间隔 ≤ merge_gap 也合并，避免模型短暂漏判把一次事件拆成两次。
    """
    timestamps = np.asarray(timestamps, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if len(timestamps) == 0:
        return []
    positive = probs >= threshold

    raw: list[Interval] = []
    i = 0
    n = len(positive)
    while i < n:
        if not positive[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and positive[j + 1]:
            j += 1
        raw.append(
            Interval(
                start=float(timestamps[i]),
                end=float(timestamps[j] + window_s),
                score=float(probs[i : j + 1].max()),
            )
        )
        i = j + 1

    merged: list[Interval] = []
    for interval in raw:
        if merged and interval.start - merged[-1].end <= merge_gap:
            merged[-1].end = max(merged[-1].end, interval.end)
            merged[-1].score = max(merged[-1].score, interval.score)
        else:
            merged.append(interval)
    return [iv for iv in merged if iv.duration >= min_event_s]


def match_intervals_to_points(
    intervals: list[Interval],
    points: np.ndarray | list[float],
    tolerance: float,
) -> dict:
    """事件区间 ↔ 时间点的一对一贪心匹配（按距离由近到远）。"""
    points = np.asarray(points, dtype=float)
    candidates: list[tuple[float, int, int]] = []
    for i, interval in enumerate(intervals):
        for j, t in enumerate(points):
            dist = interval.distance_to_point(float(t))
            if dist <= tolerance:
                candidates.append((dist, i, j))
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))

    used_i: set[int] = set()
    used_j: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for dist, i, j in candidates:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        matches.append((i, j, dist))

    return {
        "matches": matches,
        "unmatched_intervals": [i for i in range(len(intervals)) if i not in used_i],
        "unmatched_points": [j for j in range(len(points)) if j not in used_j],
    }


def match_intervals_to_intervals(
    intervals_a: list[Interval],
    intervals_b: list[Interval],
    tolerance: float,
) -> dict:
    """两组事件区间的一对一贪心匹配（用于模型事件 vs GT 事件）。"""

    def _dist(a: Interval, b: Interval) -> float:
        if a.end < b.start:
            return b.start - a.end
        if b.end < a.start:
            return a.start - b.end
        return 0.0

    candidates: list[tuple[float, int, int]] = []
    for i, a in enumerate(intervals_a):
        for j, b in enumerate(intervals_b):
            dist = _dist(a, b)
            if dist <= tolerance:
                candidates.append((dist, i, j))
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))

    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for dist, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j, dist))

    return {
        "matches": matches,
        "unmatched_a": [i for i in range(len(intervals_a)) if i not in used_a],
        "unmatched_b": [j for j in range(len(intervals_b)) if j not in used_b],
    }


def _gt_intervals_from_labels(labels: dict) -> list[Interval]:
    starts = labels["event_starts"]
    ends = labels["event_ends"]
    return [Interval(float(s), float(e)) for s, e in zip(starts, ends)]


def analyze_device_predictions(
    cfg: dict,
    device_id: str,
    timestamps: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> tuple[dict, list[dict], list[Interval]]:
    """单设备业务层分析：漏抓 / 多抓清单 + 可解释的归因。"""
    pp = cfg["postprocess"]
    window_s = float(cfg["data"]["window_s"])
    timestamps = np.asarray(timestamps, dtype=float)
    smoothed = smooth_probs(probs, int(pp["smooth_window"]))
    intervals = probs_to_intervals(
        timestamps,
        smoothed,
        threshold,
        window_s=window_s,
        merge_gap=float(pp["merge_gap_s"]),
        min_event_s=float(pp["min_event_s"]),
    )

    pir_times = load_pir(cfg, device_id)
    labels = load_labels(cfg, device_id)
    gt_intervals = _gt_intervals_from_labels(labels)
    second_labels = labels["should_trigger"]
    tolerance = float(pp["tolerance_s"])

    to_pir = match_intervals_to_points(intervals, pir_times, tolerance)
    gt_to_pir = match_intervals_to_points(gt_intervals, pir_times, tolerance)

    def _gt_at(t: float) -> int:
        idx = round(t)
        if 0 <= idx < len(second_labels):
            return second_labels[idx]
        return 0

    def _overlaps_gt(iv: Interval) -> bool:
        return bool(
            match_intervals_to_intervals([iv], gt_intervals, tolerance)["matches"]
        )

    # 用 GT↔PIR 的一对一匹配结果做归因，保证与 oracle 口径一致
    pir_truly_false = set(gt_to_pir["unmatched_points"])

    defects: list[dict] = []
    missed_genuine = missed_model_fp = 0
    false_genuine = false_model_fn = 0

    for i in to_pir["unmatched_intervals"]:
        iv = intervals[i]
        genuine = _overlaps_gt(iv)
        if genuine:
            missed_genuine += 1
        else:
            missed_model_fp += 1
        nearest_pir = (
            float(np.min(np.abs(pir_times - iv.center))) if len(pir_times) else float("nan")
        )
        defects.append(
            {
                "device_id": device_id,
                "type": "漏抓",
                "timestamp_s": round(iv.center, 1),
                "prob": round(iv.score, 4),
                "nearest_pir_gap_s": round(nearest_pir, 2)
                if not np.isnan(nearest_pir)
                else np.nan,
                "gt_should_trigger": _gt_at(iv.center),
                "gt_event_nearby": int(genuine),
                "attribution": "PIR 真实漏触发" if genuine else "模型误报（画面无有效目标）",
            }
        )

    for j in to_pir["unmatched_points"]:
        t = float(pir_times[j])
        genuine = j in pir_truly_false
        if genuine:
            false_genuine += 1
        else:
            false_model_fn += 1
        # 最近模型事件的概率（若没有事件则取该时刻平滑概率）
        nearest_prob = float(smoothed[int(np.argmin(np.abs(timestamps - t)))])
        nearest_dist = (
            min((iv.distance_to_point(t) for iv in intervals), default=float("nan"))
        )
        defects.append(
            {
                "device_id": device_id,
                "type": "多抓",
                "timestamp_s": round(t, 1),
                "prob": round(nearest_prob, 4),
                "nearest_pir_gap_s": round(float(nearest_dist), 2)
                if not np.isnan(nearest_dist)
                else np.nan,
                "gt_should_trigger": _gt_at(t),
                "gt_event_nearby": int(not genuine),
                "attribution": "PIR 真实误触发" if genuine else "模型漏判导致",
            }
        )

    n_model_events = len(intervals)
    n_pir = len(pir_times)
    n_gt = len(gt_intervals)
    n_missed = len(to_pir["unmatched_intervals"])
    n_false = len(to_pir["unmatched_points"])
    n_matched = len(to_pir["matches"])

    summary = {
        "device_id": device_id,
        "n_model_events": n_model_events,
        "n_pir_triggers": n_pir,
        "n_gt_events": n_gt,
        "matched": n_matched,
        "missed": n_missed,
        "false_trigger": n_false,
        "missed_rate": n_missed / n_model_events if n_model_events else 0.0,
        "false_trigger_rate": n_false / n_pir if n_pir else 0.0,
        "model_event_precision": n_matched / n_model_events if n_model_events else 0.0,
        "model_event_recall": n_matched / n_gt if n_gt else 0.0,
        "missed_genuine": missed_genuine,
        "missed_model_fp": missed_model_fp,
        "false_genuine": false_genuine,
        "false_model_fn": false_model_fn,
        # 真实 PIR 缺陷（GT 作为裁判，仅合成数据可得，用于诊断模型误差）
        "pir_true_missed": len(gt_to_pir["unmatched_intervals"]),
        "pir_true_false": len(gt_to_pir["unmatched_points"]),
        "pir_true_missed_rate": (
            len(gt_to_pir["unmatched_intervals"]) / n_gt if n_gt else 0.0
        ),
        "pir_true_false_rate": (
            len(gt_to_pir["unmatched_points"]) / n_pir if n_pir else 0.0
        ),
        "threshold": float(threshold),
    }
    return summary, defects, intervals
