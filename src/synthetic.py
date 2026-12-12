"""合成多国 / 多设备热成像连续录像数据。

为什么用合成数据？
------------------
工业项目的现场数据（全球多国连续录像 + PIR 触发时间戳）无法公开获取。
本项目用可控的合成数据复刻**完整业务链路**：连续录像 → 滑窗 → 时序模型 →
「应触发事件集合」→ 与 PIR 时间戳比对 → 漏抓 / 多抓清单。
所有指标均来自本仓库可复现的实验，不冒充真实项目数字。

每台设备生成：
- frames/{id}.npy       uint8 连续热成像帧 (N, H, W)，按 temp_min~temp_max 线性编码
- labels/{id}.npz       帧级可见性、逐秒 GT 标签、GT 事件区间
- pir/{id}.csv          仅含 PIR 实际触发时间戳（模拟设备真实输出，不含来源标注）
- telemetry/{id}.csv    温度 / 环境温度 / 电量（按时间戳对齐）

场景设定（对应「全球多国」的跨域泛化）：
- CN  中国山地林地   背景凉、噪声低、PIR 召回高
- SEA 东南亚雨林     背景热、噪声大、植被热扰动多
- AF  非洲稀树草原   背景最热、强热扰动多、PIR 误触发率高
- EU  北欧雪原       背景冷、目标对比度高 → 整国留出作为 OOD 测试集
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from .utils import data_dir, ensure_dir, save_json, set_seed

# ---------------------------------------------------------------------------
# 场景参数
# ---------------------------------------------------------------------------
REGION_PROFILES: dict[str, dict] = {
    "CN": {
        "country_name": "中国",
        "scene": "山地林地",
        "base_temp": 18.0,
        "gradient": 3.0,
        "noise": 1.6,
        "target_delta": (8.0, 16.0),
        "clutter_delta": (3.5, 6.0),
        "clutter_rate": 0.35,      # 每分钟热扰动事件数（泊松均值系数）
        "pir_recall": 0.88,
        "pir_false_rate": 0.25,    # 每分钟 PIR 误触发数
        "hard_event_ratio": 0.18,  # 小/暗目标比例（边界样本）
    },
    "SEA": {
        "country_name": "东南亚",
        "scene": "热带雨林",
        "base_temp": 27.0,
        "gradient": 1.5,
        "noise": 2.2,
        "target_delta": (6.5, 13.0),
        "clutter_delta": (3.0, 6.5),
        "clutter_rate": 0.55,
        "pir_recall": 0.82,
        "pir_false_rate": 0.38,
        "hard_event_ratio": 0.25,
    },
    "AF": {
        "country_name": "非洲",
        "scene": "稀树草原",
        "base_temp": 32.0,
        "gradient": 5.0,
        "noise": 2.0,
        "target_delta": (7.0, 15.0),
        "clutter_delta": (3.5, 6.5),
        "clutter_rate": 0.45,
        "pir_recall": 0.80,
        "pir_false_rate": 0.42,
        "hard_event_ratio": 0.22,
    },
    "EU": {
        "country_name": "北欧",
        "scene": "针叶林雪原",
        "base_temp": 2.0,
        "gradient": 2.0,
        "noise": 1.4,
        "target_delta": (9.0, 18.0),
        "clutter_delta": (3.0, 5.0),
        "clutter_rate": 0.25,
        "pir_recall": 0.90,
        "pir_false_rate": 0.20,
        "hard_event_ratio": 0.15,
    },
}


@dataclass
class DeviceSpec:
    device_id: str
    country: str
    country_name: str
    scene: str
    split: str
    seed: int
    fps: int
    duration_s: int
    height: int
    width: int


def build_device_specs(cfg: dict) -> list[DeviceSpec]:
    """按「国家 × 设备」构建设备列表。

    划分策略（按设备分组，避免同一设备的数据泄漏到 train/test）：
    - test  : 整个 test_region（默认 EU）→ 跨国家 / 跨场景的 OOD 测试
    - val   : val_device（默认 AF-03）
    - train : 其余设备
    """
    data_cfg = cfg["data"]
    specs: list[DeviceSpec] = []
    for r_idx, region in enumerate(data_cfg["regions"]):
        profile = REGION_PROFILES[region]
        for i in range(1, data_cfg["devices_per_region"] + 1):
            device_id = f"{region}-{i:02d}"
            if region == data_cfg["test_region"]:
                split = "test"
            elif device_id == data_cfg["val_device"]:
                split = "val"
            else:
                split = "train"
            specs.append(
                DeviceSpec(
                    device_id=device_id,
                    country=region,
                    country_name=profile["country_name"],
                    scene=profile["scene"],
                    split=split,
                    seed=cfg["seed"] + r_idx * 100 + i,
                    fps=int(data_cfg["fps"]),
                    duration_s=int(data_cfg["duration_s"]),
                    height=int(data_cfg["image_size"]),
                    width=int(data_cfg["image_size"]),
                )
            )
    return specs


# ---------------------------------------------------------------------------
# 基础绘图基元
# ---------------------------------------------------------------------------
def _gaussian_blob(
    img: np.ndarray, cx: float, cy: float, sigma: float, amp: float
) -> None:
    """向图像就地叠加一个高斯热源（模拟动物 / 热扰动）。"""
    h, w = img.shape
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x0, x1 = max(0, int(cx) - radius), min(w, int(cx) + radius + 1)
    y0, y1 = max(0, int(cy) - radius), min(h, int(cy) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += amp * np.exp(
        -(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    )


def _make_background(
    spec: DeviceSpec, profile: dict, rng: np.random.Generator
) -> np.ndarray:
    """静态背景：温度梯度 + 低频纹理 + 固定热石。"""
    h, w = spec.height, spec.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.full((h, w), profile["base_temp"], dtype=np.float32)
    bg += profile["gradient"] * ((yy / max(h - 1, 1)) - 0.5) * 2.0
    bg += 1.2 * np.sin(2 * np.pi * xx / w * 1.5 + rng.uniform(0, 2 * np.pi))
    bg += 0.9 * np.cos(2 * np.pi * yy / h * 2.0 + rng.uniform(0, 2 * np.pi))

    # 固定热石 / 地热斑（静止热源，不应触发，但会干扰简单阈值法）
    for _ in range(int(rng.integers(2, 5))):
        cx = rng.uniform(4, w - 4)
        cy = rng.uniform(4, h - 4)
        _gaussian_blob(
            bg,
            cx,
            cy,
            sigma=rng.uniform(3.0, 8.0),
            amp=rng.uniform(4.0, 9.0),
        )
    return bg


def _schedule_target_events(
    rng: np.random.Generator, duration_s: float, profile: dict
) -> list[dict]:
    """安排「应触发」目标事件：目标从画面边缘进入并穿过视场。"""
    events: list[dict] = []
    t = rng.uniform(6.0, 18.0)
    while t < duration_s - 12.0:
        dur = rng.uniform(3.0, 9.0)
        if t + dur > duration_s - 2.0:
            break
        hard = bool(rng.random() < profile["hard_event_ratio"])
        radius = rng.uniform(2.2, 3.4) if hard else rng.uniform(3.0, 6.5)
        delta = (
            rng.uniform(4.5, 6.5)
            if hard
            else rng.uniform(*profile["target_delta"])
        )
        horizontal = bool(rng.random() < 0.75)
        events.append(
            {
                "start_s": float(t),
                "duration_s": float(dur),
                "radius": float(radius),
                "delta": float(delta),
                "horizontal": horizontal,
                "hard": hard,
                "phase": float(rng.uniform(0, 2 * np.pi)),
                "wobble": float(rng.uniform(0.04, 0.12)),
            }
        )
        t += dur + rng.uniform(18.0, 45.0)
    return events


def _schedule_clutter(
    rng: np.random.Generator, duration_s: float, profile: dict
) -> list[dict]:
    """热扰动事件：植被摆动 / 阳光斑块 / 小型温血非目标，视觉上类似弱目标。"""
    n = int(rng.poisson(profile["clutter_rate"] * duration_s / 60.0 * 2.0))
    clutter: list[dict] = []
    for _ in range(n):
        dur = rng.uniform(3.0, 12.0)
        start = rng.uniform(0.0, max(duration_s - dur - 1.0, 0.0))
        strong = bool(rng.random() < 0.15)
        clutter.append(
            {
                "start_s": float(start),
                "duration_s": float(dur),
                "radius": float(
                    rng.uniform(3.0, 5.0) if strong else rng.uniform(4.0, 8.5)
                ),
                "delta": float(
                    rng.uniform(5.5, 7.0)
                    if strong
                    else rng.uniform(*profile["clutter_delta"])
                ),
                "center": (float(rng.uniform(6, 58)), float(rng.uniform(6, 58))),
                "amp": (float(rng.uniform(2, 9)), float(rng.uniform(2, 9))),
                "period": float(rng.uniform(5.0, 15.0)),
                "phase": float(rng.uniform(0, 2 * np.pi)),
            }
        )
    return clutter


def _runs_from_bool(labels: np.ndarray, max_gap: int = 1) -> list[tuple[int, int]]:
    """把布尔序列转成连续区间（允许合并 ≤max_gap 的短空洞）。"""
    intervals: list[tuple[int, int]] = []
    start = None
    last_true = None
    for i, value in enumerate(labels):
        if value:
            if start is None:
                start = i
            last_true = i
        elif start is not None and last_true is not None and i - last_true > max_gap:
            intervals.append((start, last_true))
            start, last_true = None, None
    if start is not None and last_true is not None:
        intervals.append((start, last_true))
    return intervals


def _simulate_device(
    spec: DeviceSpec, cfg: dict
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[float, float]],
    np.ndarray,
    pd.DataFrame,
    dict,
]:
    """模拟单台设备，返回帧、帧级可见性、逐秒标签、GT 事件、PIR、遥测。"""
    rng = np.random.default_rng(spec.seed)
    profile = REGION_PROFILES[spec.country]
    fps, duration = spec.fps, spec.duration_s
    h, w = spec.height, spec.width
    n_frames = duration * fps

    background = _make_background(spec, profile, rng)
    target_events = _schedule_target_events(rng, duration, profile)
    clutter_events = _schedule_clutter(rng, duration, profile)

    # 为每个目标事件预生成帧级闪烁系数（模拟遮挡 / 姿态变化）
    for ev in target_events:
        start_f = round(ev["start_s"] * fps)
        end_f = min(n_frames, round((ev["start_s"] + ev["duration_s"]) * fps))
        n = max(1, end_f - start_f)
        flicker = (
            1.0
            + 0.05 * np.sin(np.linspace(0, 5 * np.pi, n) + ev["phase"])
            + rng.normal(0, 0.05, n)
        )
        dips = rng.random(n) < 0.08
        if dips.any():
            flicker[dips] *= rng.uniform(0.45, 0.75, size=int(dips.sum()))
        ev["flicker"] = np.clip(flicker, 0.25, 1.30)
        ev["start_f"] = start_f
        ev["end_f"] = end_f

        # 目标轨迹：横向或纵向穿越画面
        if ev["horizontal"]:
            ev["p0"] = (float(-ev["radius"]), float(rng.uniform(0.25, 0.75) * h))
            ev["p1"] = (float(w + ev["radius"]), float(rng.uniform(0.25, 0.75) * h))
        else:
            ev["p0"] = (float(rng.uniform(0.25, 0.75) * w), float(-ev["radius"]))
            ev["p1"] = (float(rng.uniform(0.25, 0.75) * w), float(h + ev["radius"]))

    frames = np.empty((n_frames, h, w), dtype=np.uint8)
    frame_visible = np.zeros(n_frames, dtype=np.uint8)

    temp_min, temp_max = float(cfg["data"]["temp_min"]), float(cfg["data"]["temp_max"])
    jitter_y = jitter_x = 0

    for f in range(n_frames):
        t = f / fps
        if rng.random() < 0.05:  # 设备轻微抖动（随机游走，限制 ±1px）
            jitter_y = int(np.clip(jitter_y + rng.choice([-1, 1]), -1, 1))
        if rng.random() < 0.05:
            jitter_x = int(np.clip(jitter_x + rng.choice([-1, 1]), -1, 1))

        img = np.roll(background, (jitter_y, jitter_x), axis=(0, 1)).astype(np.float32)
        img += 0.9 * np.sin(2 * np.pi * t / 300.0 + spec.seed * 0.01)
        img += 0.4 * (t / duration)  # 缓慢升温趋势

        # ---- 目标事件 ----
        for ev in target_events:
            if not (ev["start_f"] <= f < ev["end_f"]):
                continue
            progress = (f - ev["start_f"]) / max(1, ev["end_f"] - ev["start_f"] - 1)
            x0, y0 = ev["p0"]
            x1, y1 = ev["p1"]
            cx = x0 + (x1 - x0) * progress
            cy = y0 + (y1 - y0) * progress
            cy += ev["wobble"] * h * np.sin(2 * np.pi * progress * 1.5 + ev["phase"])
            sigma = ev["radius"] / 1.8
            flick = float(ev["flicker"][f - ev["start_f"]])
            _gaussian_blob(img, cx, cy, sigma, ev["delta"] * flick)

            # GT：目标中心进入画面 + 尺寸/温差达到最小可见标准
            visible = (
                1.0 <= cx <= w - 2.0
                and 1.0 <= cy <= h - 2.0
                and ev["radius"] >= 2.5
                and ev["delta"] * flick >= 5.0
            )
            if visible:
                frame_visible[f] = 1

        # ---- 热扰动（不应触发）----
        for cl in clutter_events:
            if not (cl["start_s"] <= t < cl["start_s"] + cl["duration_s"]):
                continue
            cx = cl["center"][0] + cl["amp"][0] * np.sin(
                2 * np.pi * t / cl["period"] + cl["phase"]
            )
            cy = cl["center"][1] + cl["amp"][1] * np.cos(
                2 * np.pi * t / (cl["period"] * 1.3) + cl["phase"]
            )
            _gaussian_blob(img, cx, cy, cl["radius"] / 1.8, cl["delta"])

        img += rng.normal(0.0, profile["noise"], (h, w)).astype(np.float32)
        encoded = np.clip((img - temp_min) / (temp_max - temp_min) * 255.0, 0, 255)
        frames[f] = encoded.astype(np.uint8)

    # ---- 逐秒 GT 标签 ----
    second_visible = frame_visible.reshape(duration, fps).any(axis=1)
    gt_intervals: list[tuple[float, float]] = [
        (float(s), float(e) + 1.0)
        for s, e in _runs_from_bool(second_visible, max_gap=1)
    ]

    # ---- PIR 触发 ----
    pir_times: list[float] = []
    recall = float(np.clip(profile["pir_recall"] + rng.normal(0, 0.03), 0.5, 0.98))
    for start, end in gt_intervals:
        ev_dur = end - start
        p = recall * (0.55 if ev_dur < 1.5 else 1.0)
        if rng.random() < p:
            delay = rng.uniform(0.2, 1.8)
            fire_t = min(start + delay, end + 0.5)
            pir_times.append(round(float(fire_t), 1))

    # PIR 误触发：优先落在热扰动时段，其次随机
    n_false = int(rng.poisson(profile["pir_false_rate"] * duration / 60.0))
    for _ in range(n_false):
        for _attempt in range(30):
            if clutter_events and rng.random() < 0.6:
                cl = clutter_events[int(rng.integers(0, len(clutter_events)))]
                cand = cl["start_s"] + rng.uniform(0, cl["duration_s"])
            else:
                cand = rng.uniform(0, duration)
            if any(abs(cand - s) <= 2.0 for s, e in gt_intervals):
                continue
            if any(abs(cand - p) <= 1.5 for p in pir_times):
                continue
            pir_times.append(round(float(cand), 1))
            break
    pir_times = np.array(sorted(pir_times), dtype=np.float32)

    # ---- 遥测（1 Hz）----
    t_axis = np.arange(duration, dtype=np.float32)
    phase = rng.uniform(0, 2 * np.pi)
    telemetry = pd.DataFrame(
        {
            "timestamp_s": t_axis,
            "sensor_temp": (
                profile["base_temp"]
                + 1.5 * np.sin(2 * np.pi * t_axis / 280.0 + phase)
                + 0.5 * np.sin(2 * np.pi * t_axis / 90.0)
                + rng.normal(0, 0.25, duration)
            ).astype(np.float32),
            "ambient_temp": (
                profile["base_temp"]
                - 1.5
                + 1.2 * np.sin(2 * np.pi * t_axis / 300.0 + phase * 0.7)
                + rng.normal(0, 0.20, duration)
            ).astype(np.float32),
            "battery": np.clip(
                100.0 - 0.006 * t_axis + rng.normal(0, 0.04, duration), 20.0, 100.0
            ).astype(np.float32),
        }
    )

    info = {
        "n_gt_events": len(gt_intervals),
        "n_pir_triggers": len(pir_times),
        "n_clutter_events": len(clutter_events),
    }
    return frames, frame_visible, second_visible.astype(np.uint8), gt_intervals, pir_times, telemetry, info


def generate_dataset(cfg: dict, force: bool = False, verbose: bool = True) -> dict:
    """生成全部设备数据并落盘，返回 summary。"""
    root = data_dir(cfg)
    summary_path = root / "summary.json"
    if summary_path.exists() and not force:
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    set_seed(int(cfg["seed"]))
    root = ensure_dir(root)
    for sub in ("frames", "labels", "pir", "telemetry"):
        ensure_dir(root / sub)

    specs = build_device_specs(cfg)
    rows: list[dict] = []
    total_frames = 0
    for spec in specs:
        frames, frame_visible, second_visible, gt_intervals, pir_times, telemetry, info = (
            _simulate_device(spec, cfg)
        )
        n_frames = frames.shape[0]
        total_frames += n_frames

        np.save(root / "frames" / f"{spec.device_id}.npy", frames)
        np.savez_compressed(
            root / "labels" / f"{spec.device_id}.npz",
            frame_times=(np.arange(n_frames) / spec.fps).astype(np.float32),
            frame_visible=frame_visible,
            second_times=np.arange(spec.duration_s, dtype=np.float32),
            should_trigger=second_visible,
            event_starts=np.array([s for s, _ in gt_intervals], dtype=np.float32),
            event_ends=np.array([e for _, e in gt_intervals], dtype=np.float32),
        )
        pd.DataFrame({"timestamp_s": pir_times}).to_csv(
            root / "pir" / f"{spec.device_id}.csv", index=False
        )
        telemetry.to_csv(root / "telemetry" / f"{spec.device_id}.csv", index=False)

        rows.append(
            {
                "device_id": spec.device_id,
                "country": spec.country,
                "country_name": spec.country_name,
                "scene": spec.scene,
                "split": spec.split,
                "fps": spec.fps,
                "duration_s": spec.duration_s,
                "n_frames": n_frames,
                "n_gt_events": info["n_gt_events"],
                "n_pir_triggers": info["n_pir_triggers"],
            }
        )
        if verbose:
            print(
                f"[gen] {spec.device_id:<6s} split={spec.split:<5s} "
                f"frames={n_frames:4d} GT事件={info['n_gt_events']:2d} "
                f"PIR={info['n_pir_triggers']:2d} 热扰动={info['n_clutter_events']}"
            )

    meta = pd.DataFrame(rows)
    meta.to_csv(root / "meta.csv", index=False)

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "description": "合成热成像连续录像 + PIR 触发 + 遥测，用于复现红外相机触发缺陷检出链路",
        "n_devices": len(specs),
        "n_frames": total_frames,
        "splits": meta["split"].value_counts().to_dict(),
        "temperature_encoding": {
            "dtype": "uint8",
            "temp_min": float(cfg["data"]["temp_min"]),
            "temp_max": float(cfg["data"]["temp_max"]),
            "formula": "T = temp_min + u8/255 * (temp_max - temp_min)",
        },
        "device_specs": [asdict(s) for s in specs],
        "config": cfg,
    }
    save_json(summary, summary_path)
    if verbose:
        print(
            f"[gen] 完成：{len(specs)} 台设备，{total_frames} 帧，"
            f"划分 {summary['splits']}，输出目录 {root}"
        )
    return summary


def ensure_dataset(cfg: dict, force: bool = False, verbose: bool = True) -> dict:
    """数据不存在时自动生成。"""
    return generate_dataset(cfg, force=force, verbose=verbose)


# ---------------------------------------------------------------------------
# 读取工具
# ---------------------------------------------------------------------------
def load_meta(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(data_dir(cfg) / "meta.csv")


def load_frames(cfg: dict, device_id: str):
    return np.load(data_dir(cfg) / "frames" / f"{device_id}.npy", mmap_mode="r")


def load_labels(cfg: dict, device_id: str) -> dict:
    with np.load(data_dir(cfg) / "labels" / f"{device_id}.npz") as z:
        return {k: z[k] for k in z.files}


def load_pir(cfg: dict, device_id: str) -> np.ndarray:
    path = data_dir(cfg) / "pir" / f"{device_id}.csv"
    df = pd.read_csv(path)
    return df["timestamp_s"].to_numpy(dtype=np.float32)


def load_telemetry(cfg: dict, device_id: str) -> pd.DataFrame:
    return pd.read_csv(data_dir(cfg) / "telemetry" / f"{device_id}.csv")
