"""PyTorch 主模型训练 / 评估流程（Kaggle / GPU 环境）。

运行：
    python scripts/train_torch.py
    python scripts/train_torch.py --epochs 8 --temporal attention --no-telemetry --tag attn_notele

模型设计：
- ResNet-50（ImageNet 预训练）抽帧级特征
- LSTM / Attention 做时序聚合
- 遥测向量 MLP 编码后融合（可消融）
- Focal Loss 处理正负样本不平衡
- 先冻结 backbone 训分类头，再全量微调
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from .dataset import make_dataloaders
from .evaluate import (
    aggregate_business,
    aggregate_oracle,
    business_layer,
    model_layer,
    oracle_business_layer,
)
from .losses import build_loss
from .metrics import binary_metrics, find_best_threshold
from .model import TriggerNet
from .synthetic import ensure_dataset
from .utils import ensure_dir, load_config, resolve_path, save_json, set_seed
from .visualize import (
    plot_confusion_matrix,
    plot_per_device_metrics,
    plot_prediction_timeline,
    plot_score_distribution,
    plot_training_curves,
)


def _predict(model: TriggerNet, loader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    probs, logits, labels, devs, anchors = [], [], [], [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device, non_blocking=True)
            telemetry = batch["telemetry"].to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=use_amp):
                out = model(frames, telemetry)
            logits.append(out.float().cpu().numpy())
            probs.append(torch.sigmoid(out.float()).cpu().numpy())
            labels.append(batch["label"].numpy())
            devs.append(batch["device_idx"].numpy())
            anchors.append(batch["anchor_s"].numpy())
    return {
        "prob": np.concatenate(probs),
        "logit": np.concatenate(logits),
        "label": np.concatenate(labels),
        "device_idx": np.concatenate(devs),
        "anchor_s": np.concatenate(anchors),
    }


def _train_epoch(model, loader, criterion, optimizer, scaler, device) -> float:
    model.train()
    total_loss, total_n = 0.0, 0
    use_amp = device.type == "cuda"
    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        telemetry = batch["telemetry"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(frames, telemetry)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * len(targets)
        total_n += len(targets)
    return total_loss / max(total_n, 1)


def _to_pred_df(out: dict[str, np.ndarray], device_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "device_id": [device_ids[int(i)] for i in out["device_idx"]],
            "anchor_s": out["anchor_s"].astype(float),
            "timestamp_s": out["anchor_s"].astype(float),
            "prob": out["prob"],
            "label": out["label"].astype(int),
        }
    )


def _apply_args(cfg: dict, args: argparse.Namespace) -> dict:
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.temporal is not None:
        cfg["model"]["temporal"] = args.temporal
    if args.loss is not None:
        cfg["train"]["loss"] = args.loss
    if args.no_telemetry:
        cfg["model"]["use_telemetry"] = False
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    if args.window_s is not None:
        cfg["data"]["window_s"] = float(args.window_s)
    return cfg


def run(cfg: dict, args: argparse.Namespace) -> dict:
    set_seed(int(cfg["seed"]))
    torch.manual_seed(int(cfg["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg["seed"]))
        torch.backends.cudnn.benchmark = True

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    )
    print(f"[torch] device={device.type} | temporal={cfg['model']['temporal']} | "
          f"loss={cfg['train']['loss']} | telemetry={cfg['model']['use_telemetry']}")

    ensure_dataset(cfg)
    train_loader, val_loader, test_loader, device_map = make_dataloaders(cfg)
    print(
        f"[data] train={len(train_loader.dataset)} windows ({len(device_map['train'])} 设备) | "
        f"val={len(val_loader.dataset)} | test={len(test_loader.dataset)} ({len(device_map['test'])} 设备)"
    )

    model = TriggerNet(
        telemetry_dim=4,
        pretrained=bool(cfg["model"]["pretrained"]),
        temporal=str(cfg["model"]["temporal"]),
        lstm_hidden=int(cfg["model"]["lstm_hidden"]),
        dropout=float(cfg["model"]["dropout"]),
        use_telemetry=bool(cfg["model"]["use_telemetry"]),
    ).to(device)

    criterion = build_loss(
        str(cfg["train"]["loss"]),
        gamma=float(cfg["train"]["focal_gamma"]),
        alpha=float(cfg["train"]["focal_alpha"]),
    )
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["train"]["lr"]) * 0.1},
            {"params": head_params, "lr": float(cfg["train"]["lr"])},
        ],
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg["train"]["epochs"])
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    out_dir = ensure_dir(resolve_path(args.output_dir)) if args.output_dir else ensure_dir(
        resolve_path(cfg["outputs"]["root"]) / (f"torch_{args.tag}" if args.tag else "torch")
    )
    fig_dir = ensure_dir(out_dir / "figures")
    ckpt_path = out_dir / "best_model.pt"

    epochs = int(cfg["train"]["epochs"])
    freeze_epochs = int(cfg["train"]["freeze_backbone_epochs"])
    patience_limit = int(cfg["train"]["early_stop_patience"])
    history: list[dict] = []
    best_f1, best_epoch, patience = -1.0, -1, 0

    print(f"[train] 开始训练：{epochs} epochs，先冻结 backbone {freeze_epochs} epoch")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.set_backbone_trainable(epoch > freeze_epochs)
        train_loss = _train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_out = _predict(model, val_loader, device)
        with torch.no_grad():
            val_loss = float(
                criterion(
                    torch.from_numpy(val_out["logit"]),
                    torch.from_numpy(val_out["label"]),
                ).item()
            )
        val_f1 = float(binary_metrics(val_out["label"], val_out["prob"], 0.5)["f1"])
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_f1": val_f1,
                "lr": float(optimizer.param_groups[-1]["lr"]),
                "backbone_frozen": bool(epoch <= freeze_epochs),
            }
        )
        print(
            f"  epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_F1@0.5={val_f1:.4f} | "
            f"{time.time() - t0:.1f}s"
        )

        if val_f1 > best_f1 + 1e-4:
            best_f1, best_epoch, patience = val_f1, epoch, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch,
                    "val_f1_at_0.5": val_f1,
                },
                ckpt_path,
            )
            print(f"    ↑ 保存最佳模型（val F1={val_f1:.4f}）")
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"    早停：验证集 F1 连续 {patience_limit} 个 epoch 未提升")
                break

    save_json(history, out_dir / "history.json")
    plot_training_curves(history, fig_dir / "training_curves.png")

    # ---- 用最佳模型在验证集上选阈值，再评估测试集 ----
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    val_out = _predict(model, val_loader, device)
    threshold, val_metrics = find_best_threshold(val_out["label"], val_out["prob"])
    print(f"[eval] 验证集最优阈值={threshold:.3f} | val F1={val_metrics['f1']:.4f}")

    test_out = _predict(model, test_loader, device)
    pred_df = _to_pred_df(test_out, device_map["test"])
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    test_metrics, per_device = model_layer(pred_df, threshold)
    business_df, defects_df = business_layer(
        cfg, pred_df, threshold, device_ids=device_map["test"]
    )
    business_agg = aggregate_business(business_df)
    oracle_df = oracle_business_layer(cfg, device_map["test"])
    oracle_agg = aggregate_oracle(oracle_df)

    print(
        f"[eval] test F1={test_metrics['f1']:.4f} "
        f"(P={test_metrics['precision']:.3f}, R={test_metrics['recall']:.3f}, "
        f"AUC={test_metrics['roc_auc']:.3f})"
    )
    print(
        f"[business] 漏抓率={business_agg['missed_rate']:.2%} "
        f"({business_agg['missed']}/{business_agg['n_model_events']}) | "
        f"多抓率={business_agg['false_trigger_rate']:.2%} "
        f"({business_agg['false_trigger']}/{business_agg['n_pir_triggers']})"
    )
    print(
        f"[oracle] 真漏抓率={oracle_agg['true_missed_rate']:.2%} | "
        f"真误触发率={oracle_agg['true_false_rate']:.2%}"
    )

    result = {
        "model": {
            "type": f"TriggerNet(ResNet50+{cfg['model']['temporal']})",
            "pretrained": bool(cfg["model"]["pretrained"]),
            "use_telemetry": bool(cfg["model"]["use_telemetry"]),
            "loss": str(cfg["train"]["loss"]),
            "best_epoch": best_epoch,
            "val_f1_at_0.5": best_f1,
            "threshold": float(threshold),
            "val": val_metrics,
            "test": test_metrics,
        },
        "business": business_agg,
        "oracle": oracle_agg,
        "history": history,
    }
    save_json(result, out_dir / "metrics.json")
    per_device.to_csv(out_dir / "model_metrics_per_device.csv", index=False)
    business_df.to_csv(out_dir / "business_summary_per_device.csv", index=False)
    defects_df.to_csv(out_dir / "defect_list.csv", index=False)
    oracle_df.to_csv(out_dir / "oracle_pir_defects.csv", index=False)

    plot_confusion_matrix(test_metrics, fig_dir / "test_confusion_matrix.png")
    plot_per_device_metrics(per_device, fig_dir / "test_per_device_metrics.png")
    plot_score_distribution(pred_df, threshold, fig_dir / "test_score_distribution.png")
    for device_id in device_map["test"]:
        plot_prediction_timeline(
            cfg, device_id, pred_df, threshold,
            fig_dir / f"prediction_timeline_{device_id}.png",
        )

    print(f"[done] 产物目录：{out_dir}")
    return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temporal", choices=["lstm", "attention", "mean"], default=None)
    parser.add_argument("--loss", choices=["bce", "focal"], default=None)
    parser.add_argument("--window-s", type=float, default=None, help="消融：单帧设 0.5")
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None, help="输出目录后缀，便于消融实验归档")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="PyTorch 热成像触发模型训练")
    add_arguments(parser)
    args = parser.parse_args(argv)
    cfg = _apply_args(load_config(args.config), args)
    run(cfg, args)


if __name__ == "__main__":
    main()
