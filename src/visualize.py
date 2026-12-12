"""项目可视化：热成像样例、事件时间线、混淆矩阵、指标对比。

配色遵循统一的数据可视化规范：
- 顺序型量（温度）用感知均匀的单色系热力图；
- 分类标识（模型 / PIR / 匹配）用固定顺序的分类色，不循环取色；
- 缺陷（漏抓 / 多抓）用状态色 + 文字标注，不只靠颜色传达含义；
- 单轴、细线条、弱化网格，关键数值直接标注。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .features import decode_frames
from .postprocess import (
    analyze_device_predictions,
    smooth_probs,
)
from .synthetic import load_frames, load_labels, load_pir

# 分类色（固定顺序）与状态色
C = {
    "series1": "#2a78d6",   # 蓝：模型
    "series2": "#eb6834",   # 橙：PIR
    "series3": "#1baf7a",   # 青：一致 / GT
    "critical": "#d03b3b",  # 红：漏抓
    "warning": "#fab219",   # 黄：多抓
    "good": "#0ca30c",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "surface": "#fcfcfb",
}

# 单色顺序色阶（浅 → 深）
BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": C["surface"],
            "axes.facecolor": C["surface"],
            "savefig.facecolor": C["surface"],
            "axes.edgecolor": C["axis"],
            "axes.labelcolor": C["ink2"],
            "xtick.color": C["muted"],
            "ytick.color": C["muted"],
            "text.color": C["ink"],
            "grid.color": C["grid"],
            "grid.linewidth": 0.8,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": False,
            "figure.dpi": 110,
        }
    )


setup_style()


def _save(fig: plt.Figure, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _decode_device(cfg: dict, device_id: str) -> np.ndarray:
    frames = np.asarray(load_frames(cfg, device_id))
    return decode_frames(
        frames,
        float(cfg["data"]["temp_min"]),
        float(cfg["data"]["temp_max"]),
    )


def _per_second_max(temp: np.ndarray, fps: int) -> np.ndarray:
    n_sec = temp.shape[0] // fps
    return temp[: n_sec * fps].reshape(n_sec, fps, *temp.shape[1:]).max(axis=(1, 2, 3))


# ---------------------------------------------------------------------------
# 1. 样例帧
# ---------------------------------------------------------------------------
def plot_sample_frames(cfg: dict, device_id: str, out_path: str | Path) -> None:
    temp = _decode_device(cfg, device_id)
    labels = load_labels(cfg, device_id)
    visible = labels["frame_visible"].astype(bool)
    h, w = temp.shape[1:]

    # 无目标：取无目标帧中画面最冷的一帧（远离热扰动）
    empty_idx = int(np.argmin(np.where(visible, np.inf, temp.max(axis=(1, 2)))))
    # 目标居中：可见帧中热点最靠近画面中心的帧
    yy, xx = np.mgrid[0:h, 0:w]
    dist_center = (yy - h / 2) ** 2 + (xx - w / 2) ** 2
    vis_idx = np.where(visible)[0]
    if len(vis_idx):
        peak_pos = temp[vis_idx].reshape(len(vis_idx), -1).argmax(axis=1)
        d = dist_center.ravel()[peak_pos]
        center_idx = int(vis_idx[int(np.argmin(d))])
        # 进入边缘：第一个可见帧
        edge_idx = int(vis_idx[0])
    else:
        center_idx = edge_idx = int(np.argmax(temp.max(axis=(1, 2))))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), constrained_layout=True)
    titles = [
        f"无目标 · 不应触发（t={empty_idx / cfg['data']['fps']:.1f}s）",
        f"目标进入边缘（t={edge_idx / cfg['data']['fps']:.1f}s）",
        f"目标位于画面中央（t={center_idx / cfg['data']['fps']:.1f}s）",
    ]
    im = None
    for ax, idx, title in zip(axes, [empty_idx, edge_idx, center_idx], titles):
        im = ax.imshow(temp[idx], cmap="inferno")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("温度（℃）", color=C["ink2"])
    cbar.outline.set_visible(False)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 2. 纯 GT 时间线（数据探索）
# ---------------------------------------------------------------------------
def plot_groundtruth_timeline(
    cfg: dict, device_id: str, out_path: str | Path
) -> None:
    fps = int(cfg["data"]["fps"])
    temp = _decode_device(cfg, device_id)
    max_temp = _per_second_max(temp, fps)
    labels = load_labels(cfg, device_id)
    should = labels["should_trigger"]
    starts, ends = labels["event_starts"], labels["event_ends"]
    pir = load_pir(cfg, device_id)
    duration = len(should)
    seconds = np.arange(duration)

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 5.4), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 0.55, 0.9]},
    )
    fig.subplots_adjust(hspace=0.62)

    ax = axes[0]
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color=C["series3"], alpha=0.16, linewidth=0)
    ax.plot(seconds, max_temp, color=C["ink2"], lw=1.0)
    ax.set_ylabel("最高温度（℃）")
    ax.grid(axis="y", alpha=0.6)
    ax.set_title(
        f"{device_id} · 连续录像最高温度（绿色区间 = GT 应触发事件）",
        loc="left", pad=4,
    )

    ax = axes[1]
    ax.vlines(pir, 0, 1, color=C["series2"], lw=1.6)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel("PIR", rotation=0, ha="right", va="center", color=C["series2"])
    ax.set_title(f"PIR 实际触发时间戳（{len(pir)} 次）", loc="left", fontsize=10, pad=4)

    ax = axes[2]
    ax.fill_between(
        seconds, 0, should, step="post",
        color=C["series3"], alpha=0.28, linewidth=0,
    )
    ax.step(seconds, should, where="post", color=C["series3"], lw=1.4)
    ax.set_ylim(-0.08, 1.15)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["否", "是"])
    ax.set_ylabel("应触发", rotation=0, ha="right", va="center")
    ax.set_xlabel("时间（秒）")
    ax.grid(axis="x", alpha=0.6)
    ax.set_title(
        f"GT 逐秒标签：{len(starts)} 个应触发事件，正样本率 {should.mean():.1%}",
        loc="left", fontsize=10, pad=4,
    )
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 3. 预测时间线（模型 + 后处理结果）
# ---------------------------------------------------------------------------
def plot_prediction_timeline(
    cfg: dict,
    device_id: str,
    pred_df: pd.DataFrame,
    threshold: float,
    out_path: str | Path,
) -> None:
    fps = int(cfg["data"]["fps"])
    temp = _decode_device(cfg, device_id)
    max_temp = _per_second_max(temp, fps)
    labels = load_labels(cfg, device_id)
    should = labels["should_trigger"]
    starts, ends = labels["event_starts"], labels["event_ends"]
    pir = load_pir(cfg, device_id)
    duration = len(should)
    seconds = np.arange(duration)

    pred = pred_df[pred_df["device_id"] == device_id].sort_values("timestamp_s")
    ts = pred["timestamp_s"].to_numpy()
    raw = pred["prob"].to_numpy()
    smoothed = smooth_probs(raw, int(cfg["postprocess"]["smooth_window"]))
    summary, defects, intervals = analyze_device_predictions(
        cfg, device_id, ts, raw, threshold
    )

    fig, axes = plt.subplots(
        4, 1, figsize=(11.5, 7.6), sharex=True,
        gridspec_kw={"height_ratios": [1.15, 0.5, 1.7, 0.8]},
    )
    fig.subplots_adjust(hspace=0.62)

    ax = axes[0]
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color=C["series3"], alpha=0.16, linewidth=0)
    ax.plot(seconds, max_temp, color=C["ink2"], lw=1.0)
    ax.set_ylabel("最高温度（℃）")
    ax.grid(axis="y", alpha=0.6)
    ax.set_title(
        f"{device_id} · 模型 {summary['n_model_events']} 个事件 / "
        f"PIR {summary['n_pir_triggers']} 次 / GT {summary['n_gt_events']} 个 "
        f"（绿色 = GT 应触发）",
        loc="left", pad=4,
    )

    ax = axes[1]
    ax.vlines(pir, 0, 1, color=C["series2"], lw=1.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel("PIR", rotation=0, ha="right", va="center", color=C["series2"])
    ax.set_title(f"PIR 实际触发时间戳（{len(pir)} 次）", loc="left", fontsize=10, pad=4)

    ax = axes[2]
    for iv in intervals:
        ax.axvspan(iv.start, iv.end, color=C["series1"], alpha=0.10, linewidth=0)
    ax.plot(ts, smoothed, color=C["series1"], lw=2.0)
    ax.axhline(threshold, color=C["muted"], lw=1.0, ls=(0, (4, 3)))
    ax.text(
        2.0, threshold + 0.035, f"阈值 {threshold:.2f}",
        ha="left", va="bottom", color=C["ink2"], fontsize=9,
    )
    ax.set_ylim(-0.03, 1.06)
    ax.set_ylabel("应触发概率")
    ax.grid(axis="y", alpha=0.7)
    ax.set_title(
        "模型逐秒输出：滑动平均概率（蓝色区间 = 模型判定的应触发事件）",
        loc="left", fontsize=10, pad=4,
    )

    ax = axes[3]
    ax.fill_between(
        seconds, 0, should, step="post",
        color=C["series3"], alpha=0.25, linewidth=0,
    )
    ax.step(seconds, should, where="post", color=C["series3"], lw=1.2)
    missed = [d["timestamp_s"] for d in defects if d["type"] == "漏抓"]
    false = [d["timestamp_s"] for d in defects if d["type"] == "多抓"]
    if missed:
        ax.scatter(
            missed, np.full(len(missed), 0.5), marker="v", s=60,
            color=C["critical"], zorder=5, label=f"漏抓 {len(missed)}",
        )
    if false:
        ax.scatter(
            false, np.full(len(false), 0.5), marker="D", s=45,
            color=C["warning"], edgecolor=C["ink"], linewidth=0.4, zorder=5,
            label=f"多抓 {len(false)}",
        )
    ax.set_ylim(-0.08, 1.2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["否", "是"])
    ax.set_ylabel("GT", rotation=0, ha="right", va="center")
    ax.set_xlabel("时间（秒）")
    ax.grid(axis="x", alpha=0.6)
    if missed or false:
        ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax.set_title(
        "GT 逐秒标签与缺陷标记（仅合成数据可对照）",
        loc="left", fontsize=10, pad=4,
    )

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 4. 模型层评估
# ---------------------------------------------------------------------------
def plot_confusion_matrix(metrics: dict, out_path: str | Path) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap=BLUE_SEQ)
    labels = ["不应触发", "应触发"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            color = "#ffffff" if cm[i, j] > vmax * 0.55 else C["ink"]
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color=color, fontsize=15, fontweight="bold")
    ax.set_title(
        f"测试集混淆矩阵 · F1={metrics['f1']:.3f} "
        f"(P={metrics['precision']:.3f}, R={metrics['recall']:.3f})",
        fontsize=10,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, out_path)


def plot_per_device_metrics(device_df: pd.DataFrame, out_path: str | Path) -> None:
    df = device_df.set_index("device_id")[["precision", "recall", "f1"]]
    x = np.arange(len(df))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    series = [
        ("precision", "Precision", C["series1"]),
        ("recall", "Recall", C["series2"]),
        ("f1", "F1", C["series3"]),
    ]
    for k, (col, label, color) in enumerate(series):
        pos = x + (k - 1) * width
        bars = ax.bar(pos, df[col], width * 0.92, label=label, color=color)
        for bar, val in zip(bars, df[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=C["ink2"],
            )
    ax.set_xticks(x, df.index)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("分数")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), fontsize=9)
    ax.set_title("测试集各设备逐窗口指标（OOD：未见过的国家）", loc="left", pad=26)
    _save(fig, out_path)


def plot_score_distribution(
    df: pd.DataFrame, threshold: float, out_path: str | Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    bins = np.linspace(0, 1, 41)
    neg = df.loc[df["label"] == 0, "prob"]
    pos = df.loc[df["label"] == 1, "prob"]
    ax.hist(neg, bins=bins, alpha=0.65, label=f"无目标 (n={len(neg):,})",
            color=C["series1"], density=True)
    ax.hist(pos, bins=bins, alpha=0.65, label=f"有目标 (n={len(pos):,})",
            color=C["series2"], density=True)
    ax.axvline(threshold, color=C["ink2"], lw=1.0, ls=(0, (4, 3)))
    ax.text(threshold + 0.02, ax.get_ylim()[1] * 0.9,
            f"阈值 {threshold:.2f}", color=C["ink2"], fontsize=9)
    ax.set_xlabel("模型预测概率")
    ax.set_ylabel("密度")
    ax.legend(loc="upper center", fontsize=9)
    ax.grid(axis="y", alpha=0.6)
    ax.set_title("正负样本概率分布（测试集）", loc="left")
    _save(fig, out_path)


def _feature_group(name: str) -> str:
    """把 50 维特征归到可解释的语义组。"""
    if name.startswith(("diff_", "centroid_speed", "hot_area_change")):
        return "时序变化（帧间差分 / 质心）"
    if name.startswith(("sensor_temp", "ambient_temp", "battery")):
        return "遥测（设备温度 / 电量）"
    if name.startswith(("hot_area_frac", "n_blobs", "largest_", "has_blob")):
        return "热区形态（面积 / 数量 / 紧致度）"
    if name.startswith(("mean_", "std_", "max_", "p95_", "p99_", "max_minus_p95_")):
        return "温度统计（均值 / 分位数）"
    return "其他"


def plot_feature_importance(
    model,
    val_df: pd.DataFrame,
    feature_names: list[str],
    out_path: str | Path,
    seed: int = 42,
    n_repeats: int = 5,
) -> None:
    """语义分组置换重要性：整组打乱，看 ROC-AUC 掉多少。

    比逐特征重要性更稳、也更好讲：回答「时序信息到底有没有用」。
    """
    from collections import defaultdict

    from sklearn.metrics import roc_auc_score

    sample = val_df.sample(min(len(val_df), 800), random_state=seed)
    X = sample[feature_names].to_numpy(dtype=np.float32)
    y = sample["label"].to_numpy(dtype=int)

    groups: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(feature_names):
        groups[_feature_group(name)].append(i)

    base_auc = float(roc_auc_score(y, model.model.predict_proba(X)[:, 1]))
    rng = np.random.default_rng(seed)
    rows: list[tuple[str, float, float]] = []
    for group, idxs in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, idxs] = Xp[perm][:, idxs]
            auc = float(roc_auc_score(y, model.model.predict_proba(Xp)[:, 1]))
            drops.append(base_auc - auc)
        rows.append((group, float(np.mean(drops)), float(np.std(drops))))

    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    values = np.array([max(r[1], 0.0) for r in rows])
    errors = np.array([r[2] for r in rows])

    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.barh(
        np.arange(len(labels)), values, xerr=errors, color=C["series1"],
        height=0.6, error_kw={"elinewidth": 1, "capsize": 3, "ecolor": C["ink2"]},
    )
    for y_pos, value in enumerate(values):
        ax.text(value + errors[y_pos] + 0.004, y_pos, f"{value:.3f}", va="center",
                fontsize=9, color=C["ink2"])
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
    ax.set_xlabel("整组置换后 ROC-AUC 下降（越大越重要）")
    ax.grid(axis="x", alpha=0.6)
    ax.set_title(f"语义分组置换重要性（验证集，baseline AUC={base_auc:.3f}）", loc="left")
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 5. PyTorch 训练曲线（Kaggle）
# ---------------------------------------------------------------------------
def plot_training_curves(history: list[dict], out_path: str | Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    ax = axes[0]
    ax.plot(epochs, [h["train_loss"] for h in history], color=C["series1"],
            lw=2, marker="o", ms=4, label="训练")
    ax.plot(epochs, [h["val_loss"] for h in history], color=C["series2"],
            lw=2, marker="o", ms=4, label="验证")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.6)
    ax.legend(fontsize=9)
    ax.set_title("损失曲线", loc="left")

    ax = axes[1]
    ax.plot(epochs, [h["val_f1"] for h in history], color=C["series3"],
            lw=2, marker="o", ms=4)
    best = max(history, key=lambda h: h["val_f1"])
    ax.scatter([best["epoch"]], [best["val_f1"]], s=60, color=C["series3"],
               edgecolor=C["ink"], linewidth=0.5, zorder=5)
    ax.annotate(
        f"最佳 {best['val_f1']:.3f}", (best["epoch"], best["val_f1"]),
        textcoords="offset points", xytext=(6, 6), fontsize=9,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("验证集 F1")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.6)
    ax.set_title("验证集 F1", loc="left")
    _save(fig, out_path)
