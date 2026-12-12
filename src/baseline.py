"""本机可运行的基线模型：HistGradientBoosting + 手工热成像特征。

这不是「降级方案」的凑数模型：
- 它验证了特征工程 + 业务后处理链路的正确性；
- 与 PyTorch 时序模型的对比本身就是项目里「单帧 vs 多帧」消融的一部分
  （手工特征窗内含 4 帧统计量，但不是端到端时序建模）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .metrics import find_best_threshold
from .utils import ensure_dir


@dataclass
class BaselineModel:
    model: HistGradientBoostingClassifier
    threshold: float
    feature_names: list[str]
    val_metrics: dict
    seed: int

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_names].to_numpy(dtype=np.float32)
        return self.model.predict_proba(X)[:, 1]


def train_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_names: list[str],
    seed: int = 42,
) -> BaselineModel:
    """训练基线，并在验证集上选择 F1 最优阈值。"""
    X_train = train_df[feature_names].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = val_df[feature_names].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=int)

    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.06,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=seed,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    threshold, val_metrics = find_best_threshold(y_val, val_prob, mode="f1")
    return BaselineModel(
        model=model,
        threshold=threshold,
        feature_names=list(feature_names),
        val_metrics=val_metrics,
        seed=seed,
    )


def add_predictions(model: BaselineModel, df: pd.DataFrame) -> pd.DataFrame:
    """返回带 prob 列的副本。"""
    out = df.copy()
    out["prob"] = model.predict_proba(out)
    return out


def save_model(model: BaselineModel, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    joblib.dump(model, path)


def load_model(path: str | Path) -> BaselineModel:
    return joblib.load(path)
