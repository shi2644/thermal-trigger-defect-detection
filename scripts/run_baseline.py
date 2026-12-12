#!/usr/bin/env python
"""本机基线：手工特征 + HistGradientBoosting，跑通完整业务链路。

用法：
    python scripts/run_baseline.py
    python scripts/run_baseline.py --rebuild-features   # 重新提取特征
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.baseline import add_predictions, save_model, train_baseline
from src.evaluate import (
    aggregate_business,
    aggregate_oracle,
    business_layer,
    model_layer,
    oracle_business_layer,
    summarize_defects,
)
from src.features import (
    WINDOW_FEATURES,
    build_feature_table,
    split_feature_table,
)
from src.metrics import binary_metrics
from src.synthetic import ensure_dataset, load_meta
from src.utils import ensure_dir, load_config, resolve_path, save_json, set_seed
from src.visualize import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_groundtruth_timeline,
    plot_per_device_metrics,
    plot_prediction_timeline,
    plot_sample_frames,
    plot_score_distribution,
)


def _pct(value: float) -> str:
    return f"{value:.2%}"


def main() -> None:
    parser = argparse.ArgumentParser(description="本机基线：特征 + GBDT + 业务后处理")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    ensure_dataset(cfg)

    print("\n[1/5] 构建滑窗特征表 ...")
    features = build_feature_table(cfg, force=args.rebuild_features)
    train_df, val_df, test_df = split_feature_table(features)
    meta = load_meta(cfg)
    print(
        f"      train={train_df['device_id'].nunique()} 设备 / {len(train_df)} 窗口，"
        f"val={val_df['device_id'].nunique()} 设备 / {len(val_df)} 窗口，"
        f"test={test_df['device_id'].nunique()} 设备 / {len(test_df)} 窗口"
    )
    print(f"      正样本率：train {train_df['label'].mean():.2%}，test {test_df['label'].mean():.2%}")

    print("\n[2/5] 训练 HistGradientBoosting 基线 ...")
    model = train_baseline(train_df, val_df, WINDOW_FEATURES, seed=int(cfg["seed"]))
    out_dir = ensure_dir(resolve_path(cfg["outputs"]["root"]))
    report_dir = ensure_dir(out_dir / "reports")
    fig_dir = ensure_dir(out_dir / "figures")
    save_model(model, out_dir / "baseline_model.joblib")

    val_pred = add_predictions(model, val_df)
    test_pred = add_predictions(model, test_df)
    val_metrics = binary_metrics(val_pred["label"], val_pred["prob"], model.threshold)
    test_metrics, per_device = model_layer(test_pred, model.threshold)
    print(
        f"      阈值={model.threshold:.3f} | val F1={val_metrics['f1']:.4f} | "
        f"test F1={test_metrics['f1']:.4f} "
        f"(P={test_metrics['precision']:.3f}, R={test_metrics['recall']:.3f}, "
        f"AUC={test_metrics['roc_auc']:.3f})"
    )

    print("\n[3/5] 业务层：模型事件 ↔ PIR 时间戳匹配 ...")
    business_df, defects_df = business_layer(cfg, test_pred, model.threshold)
    business_agg = aggregate_business(business_df)
    test_devices = sorted(test_pred["device_id"].unique())
    oracle_df = oracle_business_layer(cfg, test_devices)
    oracle_agg = aggregate_oracle(oracle_df)
    print(
        f"      模型事件 {business_agg['n_model_events']} | PIR {business_agg['n_pir_triggers']} | "
        f"GT {business_agg['n_gt_events']} | 一致 {business_agg['matched']}"
    )
    print(
        f"      漏抓率={_pct(business_agg['missed_rate'])} "
        f"({business_agg['missed']} 个，其中 PIR 真漏抓 {business_agg['missed_genuine']}、"
        f"模型误报 {business_agg['missed_model_fp']})"
    )
    print(
        f"      多抓率={_pct(business_agg['false_trigger_rate'])} "
        f"({business_agg['false_trigger']} 个，其中 PIR 真误触发 {business_agg['false_genuine']}、"
        f"模型漏判 {business_agg['false_model_fn']})"
    )
    print(
        f"      Oracle（GT 直接对比 PIR）：真漏抓率={_pct(oracle_agg['true_missed_rate'])}，"
        f"真误触发率={_pct(oracle_agg['true_false_rate'])}，PIR 召回={_pct(oracle_agg['pir_recall'])}"
    )

    print("\n[4/5] 保存报告与图表 ...")
    result = {
        "dataset": {
            "n_devices": int(meta.shape[0]),
            "splits": meta["split"].value_counts().to_dict(),
            "n_train_windows": len(train_df),
            "n_val_windows": len(val_df),
            "n_test_windows": len(test_df),
            "positive_rate_test": float(test_df["label"].mean()),
        },
        "model": {
            "type": "HistGradientBoostingClassifier",
            "n_features": len(WINDOW_FEATURES),
            "threshold": float(model.threshold),
            "val": val_metrics,
            "test": test_metrics,
        },
        "business": business_agg,
        "oracle": oracle_agg,
        "test_devices": test_devices,
    }
    save_json(result, report_dir / "baseline_metrics.json")
    per_device.to_csv(report_dir / "model_metrics_per_device.csv", index=False)
    business_df.to_csv(report_dir / "business_summary_per_device.csv", index=False)
    oracle_df.to_csv(report_dir / "oracle_pir_defects.csv", index=False)
    defects_df.to_csv(report_dir / "defect_list.csv", index=False)
    summarize_defects(defects_df).to_csv(report_dir / "defect_counts.csv", index=False)

    plot_confusion_matrix(test_metrics, fig_dir / "test_confusion_matrix.png")
    plot_per_device_metrics(per_device, fig_dir / "test_per_device_metrics.png")
    plot_score_distribution(test_pred, model.threshold, fig_dir / "test_score_distribution.png")
    try:
        plot_feature_importance(
            model, val_df, WINDOW_FEATURES, fig_dir / "feature_importance.png",
            seed=int(cfg["seed"]),
        )
    except Exception as exc:  # noqa: BLE001 - 可选图表失败不应中断主流程
        print(f"      [warn] 特征重要性图跳过：{exc}")

    for device_id in test_devices:
        plot_prediction_timeline(
            cfg, device_id, test_pred, model.threshold,
            fig_dir / f"prediction_timeline_{device_id}.png",
        )
    first = test_devices[0]
    plot_sample_frames(cfg, first, fig_dir / "sample_frames.png")
    plot_groundtruth_timeline(cfg, first, fig_dir / "groundtruth_timeline.png")

    print(f"      图表 → {fig_dir}")
    print(f"      报告 → {report_dir}")

    print("\n[5/5] 缺陷清单预览：")
    if defects_df.empty:
        print("      无缺陷（模拟数据下不太可能，请检查数据生成）")
    else:
        preview = defects_df.head(10).copy()
        preview["prob"] = preview["prob"].map(lambda x: f"{x:.3f}")
        print(preview.to_string(index=False))

    print("\n完成。核心指标已写入 outputs/reports/baseline_metrics.json")


if __name__ == "__main__":
    main()
