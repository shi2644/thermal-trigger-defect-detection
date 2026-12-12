#!/usr/bin/env python
"""生成课程报告所需的图表（单栏宽度，便于双栏排版）。

输出：outputs/report_figures/*.png
    fig1_dataset.png     样例帧 + GT/PIR 时间线
    fig2_pipeline.png    方法总览
    fig3_curves.png      ROC / PR 曲线（GBDT vs CNN-LSTM）
    fig4_ablation.png    窗长 / 特征组 / 划分协议
    fig5_timeline.png    单设备预测时间线与缺陷标记
    fig6_attribution.png 缺陷归因与容差敏感性
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import add_predictions, load_model
from src.features import WINDOW_FEATURES, build_feature_table
from src.postprocess import analyze_device_predictions, smooth_probs
from src.synthetic import load_frames, load_labels, load_pir
from src.utils import ensure_dir, load_config, resolve_path
from src.visualize import C, BLUE_SEQ, _decode_device, _save, _per_second_max

OUT = PROJECT_ROOT / "outputs" / "report_figures"
REP = PROJECT_ROOT / "outputs" / "reports"


def _save_both(fig: plt.Figure, stem: Path) -> None:
    """同时保存 300 dpi PNG 与矢量 SVG；PDF 中优先用 SVG，缩放不糊。"""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def fig_dataset(cfg: dict) -> None:
    device = "EU-02"
    temp = _decode_device(cfg, device)
    labels = load_labels(cfg, device)
    visible = labels["frame_visible"].astype(bool)
    fps = int(cfg["data"]["fps"])
    h, w = temp.shape[1:]

    empty_idx = int(np.argmin(np.where(visible, np.inf, temp.max(axis=(1, 2)))))
    vis_idx = np.where(visible)[0]
    yy, xx = np.mgrid[0:h, 0:w]
    dist_center = (yy - h / 2) ** 2 + (xx - w / 2) ** 2
    peak_pos = temp[vis_idx].reshape(len(vis_idx), -1).argmax(axis=1)
    center_idx = int(vis_idx[int(np.argmin(dist_center.ravel()[peak_pos]))])
    edge_idx = int(vis_idx[0])

    fig = plt.figure(figsize=(3.4, 2.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35], hspace=0.34, wspace=0.05)
    for j, (idx, title) in enumerate(
        [(empty_idx, "无目标（热石）"), (edge_idx, "目标入画"), (center_idx, "目标居中")]
    ):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(temp[idx], cmap="inferno")
        ax.set_title(f"{title}\nt={idx / fps:.0f}s", fontsize=6.5, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    # 第 2 行：最高温度 + GT + PIR
    max_temp = _per_second_max(temp, fps)
    should = labels["should_trigger"]
    starts, ends = labels["event_starts"], labels["event_ends"]
    pir = load_pir(cfg, device)
    sec = np.arange(len(should))
    ax = fig.add_subplot(gs[1, :])
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color=C["series3"], alpha=0.30, linewidth=0)
    ax.plot(sec, max_temp, color=C["ink2"], lw=0.7)
    ax.set_ylabel("最高温度 (℃)", fontsize=6)
    ax.tick_params(labelsize=5.8)
    ax.grid(axis="y", alpha=0.5)
    ax2 = ax.twinx()
    ax2.vlines(pir, 0, 1, color=C["series2"], lw=0.9)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.set_ylabel("PIR", fontsize=6, color=C["series2"], rotation=0, labelpad=6)
    ax.set_xlabel("时间 (s)　绿色=GT 应触发　橙线=PIR 实际触发", fontsize=6)
    _save_both(fig, OUT / "fig1_dataset")


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    def box(y, h, title, body, color="#ffffff", edge=C["axis"]):
        ax.add_patch(FancyBboxPatch(
            (0.3, y), 9.4, h, boxstyle="round,pad=0.08,rounding_size=0.16",
            linewidth=0.8, edgecolor=edge, facecolor=color,
        ))
        ax.text(0.62, y + h - 0.55, title, fontsize=8.0, fontweight="bold", va="center")
        ax.text(0.62, y + h * 0.33, body, fontsize=7.2, va="center", color=C["ink2"],
                linespacing=1.35)

    def arrow(y0, y1):
        ax.add_patch(FancyArrowPatch((5.0, y0), (5.0, y1), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.8, color=C["muted"]))

    box(9.05, 1.35, "① 连续热成像录像", "12 台设备 × 480 s × 2 fps；4 类场景")
    arrow(9.0, 8.75)
    box(7.25, 1.55, "② 全时段滑窗", "窗长 2 s、步长 1 s（T=4 帧）；全时段滑动")
    arrow(7.2, 6.95)
    box(4.95, 2.05, "③ 判别模型（两条路径）",
        "A. 50 维手工特征 → GBDT\nB. 轻量 CNN → LSTM/Mean → 遥测融合",
        "#eef4fd", C["series1"])
    arrow(4.9, 4.65)
    box(3.05, 1.65, "④ 概率 → 应触发事件",
        "平滑 → 阈值 → 合并间隔 ≤2 s 的正类片段")
    arrow(3.0, 2.75)
    box(0.95, 1.85, "⑤ 与 PIR 时间戳比对",
        "±2 s 一对一匹配 → 漏抓 / 多抓 / 一致\nGT 做 Oracle 归因（PIR 缺陷 vs 模型误差）",
        "#fdf1ec", C["series2"])

    _save_both(fig, OUT / "fig2_pipeline")


def _gbdt_predictions(cfg: dict) -> tuple[pd.DataFrame, float]:
    features = build_feature_table(cfg, force=False, verbose=False)
    model = load_model(resolve_path(cfg["outputs"]["root"]) / "baseline_model.joblib")
    test = features[features["split"] == "test"].reset_index(drop=True)
    df = add_predictions(model, test)
    df.to_csv(REP / "gbdt_test_predictions.csv", index=False)
    return df, float(model.threshold)


def fig_curves(gbdt_df: pd.DataFrame, gbdt_thr: float) -> None:
    cnn_dir = PROJECT_ROOT / "outputs" / "cnn" / "lstm"
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15))
    series = [("GBDT（手工特征）", gbdt_df, C["series1"], "-")]
    cnn_path = cnn_dir / "test_predictions.csv"
    cnn_meta = None
    if cnn_path.exists():
        cnn_df = pd.read_csv(cnn_path)
        cnn_meta = json.loads((cnn_dir / "metrics.json").read_text(encoding="utf-8"))
        series.append(("CNN+LSTM（端到端）", cnn_df, C["series2"], "--"))

    for ax, mode in zip(axes, ["roc", "pr"]):
        for name, df, color, ls in series:
            y = df["label"].to_numpy()
            p = df["prob"].to_numpy()
            if mode == "roc":
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, color=color, ls=ls, lw=1.1, label=name)
            else:
                prec, rec, _ = precision_recall_curve(y, p)
                ax.plot(rec, prec, color=color, ls=ls, lw=1.1, label=name)
        ax.set_xlabel("假正率 FPR" if mode == "roc" else "召回率 Recall", fontsize=6.5)
        ax.set_ylabel("真正率 TPR" if mode == "roc" else "精确率 Precision", fontsize=6.5)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.4)
        if mode == "roc":
            ax.plot([0, 1], [0, 1], color=C["muted"], lw=0.7, ls=":")
            ax.set_title("ROC 曲线（测试集 OOD）", fontsize=7)
        else:
            ax.set_title("PR 曲线（测试集 OOD）", fontsize=7)
    axes[0].legend(fontsize=5.6, loc="lower right")
    fig.tight_layout(pad=0.3)
    _save_both(fig, OUT / "fig3_curves")


def fig_ablation() -> None:
    exp = json.loads((REP / "experiments_extra.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.35))
    axes = axes.ravel()

    # (a) 窗长
    wins = exp["E3_windows"]
    keys = list(wins.keys())
    f1 = [wins[k]["test_f1"] for k in keys]
    auc = [wins[k]["test_auc"] for k in keys]
    x = np.arange(len(keys))
    axes[0].bar(x - 0.19, f1, 0.36, color=C["series1"], label="F1")
    axes[0].bar(x + 0.19, auc, 0.36, color=C["series3"], label="AUC")
    for xi, vi in zip(x - 0.19, f1):
        axes[0].text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=5.2)
    axes[0].set_xticks(x, keys, fontsize=5.8)
    axes[0].set_ylim(0.6, 1.06)
    axes[0].set_title("(a) 滑窗长度（蓝=F1，绿=AUC）", fontsize=6.6, pad=3)

    # (b) 特征组
    fg = exp["E2_feature_groups"]
    names = list(fg.keys())
    vals = [fg[k]["test_f1"] for k in names]
    colors = [C["series1"] if k == "全部" else C["muted"] for k in names]
    axes[1].barh(np.arange(len(names)), vals, color=colors, height=0.6)
    for i, v in enumerate(vals):
        axes[1].text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=5.2)
    axes[1].set_yticks(np.arange(len(names)), names, fontsize=5.8)
    axes[1].set_xlim(0, 1.13)
    axes[1].set_title("(b) 单组特征可用性（F1）", fontsize=6.6, pad=3)

    # (c) 划分协议
    sp = exp["E1_splits"]
    order = ["整国留出 (OOD)", "同国跨设备", "随机窗口划分"]
    short = ["整国\n留出", "同国\n跨设备", "随机\n划分"]
    vals = [sp[k]["test_f1"] for k in order]
    axes[2].bar(np.arange(3), vals, color=[C["series3"], C["series2"], C["series1"]],
                width=0.55)
    for i, v in enumerate(vals):
        axes[2].text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.6)
    axes[2].set_xticks(np.arange(3), short, fontsize=5.6)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("(c) 划分协议（F1）", fontsize=6.6, pad=3)

    # (d) 受控泄漏实验
    leak = exp["E1b_leakage"]
    names = ["同设备泄漏", "同国泄漏"]
    clean = [leak["same_device_leak"]["clean"]["test_f1"],
             leak["same_country_leak"]["clean"]["test_f1"]]
    leaky = [leak["same_device_leak"]["leaky"]["test_f1"],
             leak["same_country_leak"]["leaky"]["test_f1"]]
    x = np.arange(2)
    axes[3].bar(x - 0.19, clean, 0.36, color=C["muted"], label="无泄漏")
    axes[3].bar(x + 0.19, leaky, 0.36, color=C["critical"], label="有泄漏")
    for xi, a, b in zip(x, clean, leaky):
        axes[3].text(xi - 0.19, a + 0.012, f"{a:.2f}", ha="center", fontsize=5.2)
        axes[3].text(xi + 0.19, b + 0.012, f"{b:.2f}", ha="center", fontsize=5.2)
    axes[3].set_xticks(x, names, fontsize=5.8)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_title("(d) 泄漏导致的 F1 虚高", fontsize=6.6, pad=3)
    axes[3].legend(fontsize=5.2, loc="lower center", ncol=2, handlelength=1.0, columnspacing=0.8)

    for ax in axes:
        ax.grid(axis="y", alpha=0.35)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.25, w_pad=0.7, h_pad=0.7)
    _save_both(fig, OUT / "fig4_ablation")


def fig_timeline(cfg: dict, gbdt_df: pd.DataFrame, thr: float, device: str = "EU-02") -> None:
    fps = int(cfg["data"]["fps"])
    temp = _decode_device(cfg, device)
    max_temp = _per_second_max(temp, fps)
    labels = load_labels(cfg, device)
    should = labels["should_trigger"]
    starts, ends = labels["event_starts"], labels["event_ends"]
    pir = load_pir(cfg, device)
    pred = gbdt_df[gbdt_df["device_id"] == device].sort_values("timestamp_s")
    ts = pred["timestamp_s"].to_numpy()
    raw = pred["prob"].to_numpy()
    smooth = smooth_probs(raw, int(cfg["postprocess"]["smooth_window"]))
    summary, defects, intervals = analyze_device_predictions(cfg, device, ts, raw, thr)

    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.5), sharex=True,
                             gridspec_kw={"height_ratios": [0.75, 1.4, 0.8]})
    sec = np.arange(len(should))
    ax = axes[0]
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color=C["series3"], alpha=0.2, linewidth=0)
    ax.plot(sec, max_temp, color=C["ink2"], lw=0.7)
    ax.vlines(pir, max_temp.min(), max_temp.max(), color=C["series2"], lw=0.8, alpha=0.85)
    ax.set_ylabel("温度 (℃)", fontsize=6)
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", alpha=0.4)
    ax.set_title(f"{device}：绿色=GT 应触发，橙线=PIR 触发", fontsize=6.5, pad=3)

    ax = axes[1]
    for iv in intervals:
        ax.axvspan(iv.start, iv.end, color=C["series1"], alpha=0.10, linewidth=0)
    ax.plot(ts, smooth, color=C["series1"], lw=1.1)
    ax.axhline(thr, color=C["muted"], lw=0.7, ls=(0, (3, 2)))
    ax.text(2, thr + 0.05, f"阈值 {thr:.2f}", fontsize=5.4, color=C["ink2"],
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    missed = [d["timestamp_s"] for d in defects if d["type"] == "漏抓"]
    false = [d["timestamp_s"] for d in defects if d["type"] == "多抓"]
    if missed:
        ax.scatter(missed, np.full(len(missed), 0.08), marker="v", s=22,
                   color=C["critical"], zorder=5)
    if false:
        ax.scatter(false, np.full(len(false), 0.08), marker="D", s=14,
                   color=C["warning"], edgecolor=C["ink"], linewidth=0.3, zorder=5)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("应触发概率", fontsize=6)
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", alpha=0.4)
    ax.set_title("模型逐秒概率（▼ 漏抓　◆ 多抓）", fontsize=6.5, pad=3)

    ax = axes[2]
    ax.fill_between(sec, 0, should, step="post", color=C["series3"], alpha=0.25, linewidth=0)
    ax.step(sec, should, where="post", color=C["series3"], lw=0.9)
    ax.set_ylim(-0.1, 1.15)
    ax.set_yticks([0, 1], ["否", "是"], fontsize=6)
    ax.set_xlabel("时间 (s)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.set_title(f"GT 逐秒标签（{summary['n_gt_events']} 个事件）", fontsize=6.5, pad=3)
    fig.tight_layout(pad=0.3, h_pad=0.5)
    _save_both(fig, OUT / "fig5_timeline")


def fig_attribution() -> None:
    metrics = json.loads((REP / "baseline_metrics.json").read_text(encoding="utf-8"))
    exp = json.loads((REP / "experiments_extra.json").read_text(encoding="utf-8"))
    b = metrics["business"]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.05))
    ax = axes[0]
    cats = ["漏抓 2", "多抓 8"]
    genuine = [b["missed_genuine"], b["false_genuine"]]
    model_err = [b["missed_model_fp"], b["false_model_fn"]]
    x = np.arange(2)
    ax.bar(x, genuine, 0.45, color=C["critical"], label="PIR 真实缺陷")
    ax.bar(x, model_err, 0.45, bottom=genuine, color=C["muted"], label="模型自身误差")
    for xi, g, m in zip(x, genuine, model_err):
        ax.text(xi, g / 2, str(g), ha="center", va="center", color="white", fontsize=7)
        ax.text(xi, g + m / 2, str(m), ha="center", va="center", color="white", fontsize=7)
    ax.set_xticks(x, cats, fontsize=7)
    ax.set_ylabel("事件数", fontsize=6.5)
    ax.set_title("(a) 缺陷清单归因", fontsize=7)
    ax.legend(fontsize=5.6, loc="upper left")
    ax.set_ylim(0, 10.5)

    ax = axes[1]
    tol = exp["E4_business"]["tolerance_sweep"]
    ks = list(tol.keys())
    missed = [tol[k]["missed_rate"] for k in ks]
    false = [tol[k]["false_trigger_rate"] for k in ks]
    x = np.arange(len(ks))
    ax.plot(x, missed, marker="o", ms=3, lw=1.1, color=C["critical"], label="漏抓率")
    ax.plot(x, false, marker="s", ms=3, lw=1.1, color=C["warning"], label="多抓率")
    for xi, v in zip(x, false):
        ax.text(xi, v + 0.012, f"{v:.1%}", ha="center", fontsize=5.4)
    ax.set_xticks(x, [f"±{k}s" for k in ks], fontsize=6)
    ax.set_ylim(0, 0.3)
    ax.set_ylabel("比率", fontsize=6.5)
    ax.set_title("(b) 匹配容差敏感性", fontsize=7)
    ax.legend(fontsize=5.6)
    ax.grid(alpha=0.4)

    for ax in axes:
        ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3)
    _save_both(fig, OUT / "fig6_attribution")


def main() -> None:
    ensure_dir(OUT)
    cfg = load_config()
    fig_dataset(cfg)
    fig_pipeline()
    gbdt_df, thr = _gbdt_predictions(cfg)
    fig_curves(gbdt_df, thr)
    fig_ablation()
    fig_timeline(cfg, gbdt_df, thr)
    fig_attribution()
    print(f"[done] 图表 → {OUT}")


if __name__ == "__main__":
    main()
