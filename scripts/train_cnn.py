#!/usr/bin/env python
"""端到端轻量 CNN 时序模型训练（CPU 可跑；Kaggle 上可换 ResNet-50）。

用法：
    python scripts/train_cnn.py --tag lstm
    python scripts/train_cnn.py --temporal mean --tag mean
    python scripts/train_cnn.py --window-s 0.5 --temporal mean --tag single_frame
    python scripts/train_cnn.py --no-telemetry --tag no_telemetry
    python scripts/train_cnn.py --loss bce --tag bce
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn import CNNTriggerNet
from src.cnn_data import FastWindowDataset
from src.evaluate import (
    aggregate_business,
    aggregate_oracle,
    business_layer,
    model_layer,
    oracle_business_layer,
)
from src.losses import build_loss
from src.metrics import binary_metrics, find_best_threshold
from src.synthetic import ensure_dataset, load_meta
from src.utils import ensure_dir, load_config, resolve_path, save_json, set_seed


def _make_loaders(cfg: dict, batch_size: int, input_norm: str = "device"):
    meta = load_meta(cfg)
    device_map = {
        split: meta.loc[meta["split"] == split, "device_id"].tolist()
        for split in ("train", "val", "test")
    }
    train_ds = FastWindowDataset(cfg, device_map["train"], augment=True,
                                 image_size=cfg["model"]["image_size"],
                                 input_norm=input_norm)
    val_ds = FastWindowDataset(cfg, device_map["val"], augment=False,
                               image_size=cfg["model"]["image_size"],
                               input_norm=input_norm)
    test_ds = FastWindowDataset(cfg, device_map["test"], augment=False,
                                image_size=cfg["model"]["image_size"],
                                input_norm=input_norm)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        device_map,
    )


@torch.no_grad()
def _predict(model, loader) -> dict[str, np.ndarray]:
    model.eval()
    probs, labels, devs, anchors = [], [], [], []
    for batch in loader:
        logits = model(batch["frames"], batch["telemetry"])
        probs.append(torch.sigmoid(logits).numpy())
        labels.append(batch["label"].numpy())
        devs.append(batch["device_idx"].numpy())
        anchors.append(batch["anchor_s"].numpy())
    return {
        "prob": np.concatenate(probs),
        "label": np.concatenate(labels).astype(int),
        "device_idx": np.concatenate(devs),
        "anchor_s": np.concatenate(anchors),
    }


def _train_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["frames"], batch["telemetry"])
        loss = criterion(logits, batch["label"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.item()) * len(batch["label"])
        n += len(batch["label"])
    return total / max(n, 1)


def _to_pred_df(out: dict[str, np.ndarray], device_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "device_id": [device_ids[int(i)] for i in out["device_idx"]],
            "anchor_s": out["anchor_s"].astype(float),
            "timestamp_s": out["anchor_s"].astype(float),
            "prob": out["prob"],
            "label": out["label"],
        }
    )


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    cfg["data"] = {**cfg["data"], "window_s": args.window_s}
    cfg["model"] = {**cfg["model"], "image_size": args.image_size,
                    "temporal": args.temporal, "use_telemetry": not args.no_telemetry}
    cfg["train"] = {**cfg["train"], "loss": args.loss}
    seed = int(cfg["seed"]) + args.seed_offset
    set_seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    ensure_dataset(cfg, verbose=False)
    train_loader, val_loader, test_loader, device_map = _make_loaders(
        cfg, args.batch_size, input_norm=args.input_norm
    )
    print(
        f"[data] train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"test={len(test_loader.dataset)} | T={round(args.window_s * cfg['data']['fps'])} 帧"
    )

    model = CNNTriggerNet(
        temporal=args.temporal,
        dropout=float(cfg["model"]["dropout"]),
        use_telemetry=not args.no_telemetry,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] CNNTriggerNet({args.temporal}) | 参数量={n_params/1e3:.1f}k")

    criterion = build_loss(args.loss, gamma=float(cfg["train"]["focal_gamma"]),
                           alpha=float(cfg["train"]["focal_alpha"]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=float(cfg["train"]["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = ensure_dir(resolve_path(cfg["outputs"]["root"]) / "cnn" / args.tag)
    history: list[dict] = []
    best_f1, best_state, patience = -1.0, None, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = _train_epoch(model, train_loader, criterion, optimizer)
        val_out = _predict(model, val_loader)
        val_auc = float(binary_metrics(val_out["label"], val_out["prob"], 0.5)["roc_auc"])
        val_f1 = float(binary_metrics(val_out["label"], val_out["prob"], 0.5)["f1"])
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_auc": val_auc, "val_f1_at_0.5": val_f1})
        print(f"  epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
              f"val_AUC={val_auc:.4f} | val_F1@0.5={val_f1:.4f} | {time.time()-t0:.1f}s")

        # 早停监控 AUC：阈值 0.5 下 F1 在训练早期常为 0，不适合做早停信号
        if val_auc > best_f1 + 1e-4:
            best_f1, patience = val_auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                print(f"  早停：验证 AUC {args.patience} 个 epoch 未提升")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_out = _predict(model, val_loader)
    threshold, val_metrics = find_best_threshold(val_out["label"], val_out["prob"])
    test_out = _predict(model, test_loader)
    pred_df = _to_pred_df(test_out, device_map["test"])
    test_metrics, per_device = model_layer(pred_df, threshold)
    business_df, defects_df = business_layer(cfg, pred_df, threshold, device_map["test"])
    business_agg = aggregate_business(business_df)
    oracle_df = oracle_business_layer(cfg, device_map["test"])
    oracle_agg = aggregate_oracle(oracle_df)

    print(f"[eval] thr={threshold:.3f} | val F1={val_metrics['f1']:.4f} | "
          f"test F1={test_metrics['f1']:.4f} "
          f"(P={test_metrics['precision']:.3f}, R={test_metrics['recall']:.3f}, "
          f"AUC={test_metrics['roc_auc']:.3f})")
    print(f"[business] 漏抓率={business_agg['missed_rate']:.2%} "
          f"({business_agg['missed']}/{business_agg['n_model_events']}) | "
          f"多抓率={business_agg['false_trigger_rate']:.2%} "
          f"({business_agg['false_trigger']}/{business_agg['n_pir_triggers']})")

    result = {
        "model": {
            "type": f"CNNTriggerNet({args.temporal})",
            "n_params": int(n_params),
            "window_s": args.window_s,
            "n_frames_per_window": round(args.window_s * cfg["data"]["fps"]),
            "use_telemetry": not args.no_telemetry,
            "input_norm": args.input_norm,
            "loss": args.loss,
            "threshold": float(threshold),
            "val": val_metrics,
            "test": test_metrics,
        },
        "business": business_agg,
        "oracle": oracle_agg,
        "history": history,
    }
    save_json(result, out_dir / "metrics.json")
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
    val_df = _to_pred_df(val_out, device_map["val"])
    val_df.to_csv(out_dir / "val_predictions.csv", index=False)
    per_device.to_csv(out_dir / "per_device.csv", index=False)
    defects_df.to_csv(out_dir / "defect_list.csv", index=False)
    print(f"[done] → {out_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="轻量 CNN 时序模型训练")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--temporal", choices=["lstm", "attention", "mean"], default="lstm")
    parser.add_argument("--window-s", type=float, default=2.0)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--input-norm", choices=["device", "none"], default="device",
                        help="device=逐设备中位数/IQR 校准；none=按全局温度范围缩放")
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--tag", type=str, default="lstm")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
