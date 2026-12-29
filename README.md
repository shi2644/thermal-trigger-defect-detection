# Thermal Trigger Defect Detection

从连续热成像录像中自动检出 PIR 触发相机的**漏抓（missed trigger）**与**多抓（false trigger）**。

> 工业红外触发相机项目的复现。数据为物理启发的合成数据，所有指标均来自本仓库实际运行，**不代表任何生产系统**。

> 报告（匿名版，去掉了姓名与学号）：[thermal-trigger-paper.pdf](thermal-trigger-paper.pdf)

## 问题

野外红外触发相机依靠 PIR 感知红外辐射变化来触发抓拍。需要回答两个问题：

- 该触发的时候有没有触发？（漏抓）
- 不该触发的时候有没有乱触发？（多抓）

项目把它拆成两层：

```text
模型层：连续录像 → 2 s 滑窗 → 逐秒判定「应当触发 / 不应触发」
业务层：模型应触发事件集合 ↔ PIR 实际触发时间戳
        ±2 s 容差一对一匹配 → 漏抓清单 / 多抓清单
```

关键设计：**滑窗必须全时段滑动，不能以 PIR 触发点为中心切窗**。PIR 有响应延迟，而且“该触发却没触发”的时段不会出现在 PIR 记录里；以触发点为中心会直接漏掉漏抓样本。

## 数据

物理启发的多场景热成像仿真器，覆盖 4 个国家 / 12 台设备：

| Split | 设备 | 帧数 | 滑窗数 | 说明 |
|---|---|---|---|---|
| train | 8 台 | 7,680 | 3,832 | CN / SEA / AF |
| val | 1 台 | 960 | 479 | AF-03 |
| test | 3 台 | 2,880 | 1,437 | EU，整国 OOD |

- 每台 480 s × 2 fps；窗长 2 s、步长 1 s、窗内 4 帧；正样本率约 11–12%。
- 合成场景包含固定热石、植被热扰动、小 / 暗目标、传感器噪声、设备抖动，以及 80–90% 召回的 PIR 与误触发。
- 数据按设备分组、整国留出，避免同设备 / 同场景泄漏。
- 运行 `python scripts/generate_data.py` 可重建全部合成数据。

另附 Kaggle iWildCam 元数据统计（203,029 张图、323 个机位）用于外部效度讨论；iWildCam 没有连续录像 + PIR 时间戳，**不参与主实验指标**，也不产出漏抓率。

## 方法

```text
连续录像 → 2 s 滑窗（1 s 步长，2 fps）
        → 50 维手工特征 + GBDT
          或 轻量 CNN + LSTM / Mean + 遥测 MLP
        → 3 s 滑动平均 → 阈值化 → 合并相邻正类
        → 与 PIR 做 ±2 s 一对一贪心匹配
        → 漏抓 / 多抓 / 一致
        → GT Oracle 归因：PIR 真实缺陷 vs 模型误差
```

- **基线**：50 维手工特征（温度统计、热区形态、时序变化、遥测）+ `HistGradientBoostingClassifier`。
- **端到端**：轻量 CNN（约 3–5.5 万参数）+ LSTM / Mean 时序聚合 + 遥测融合；BCE 损失，AdamW + 余弦退火。
- **跨域校准**：逐设备 median/IQR 鲁棒标准化；OOD 场景下用患病率匹配的分位数阈值，避免验证集固定阈值漂移。
- **评估**：模型层看 Precision / Recall / F1 / AUC / PR-AUC；业务层看漏抓率与多抓率；Oracle 区分 PIR 真实缺陷与模型误差。

## 结果（合成测试集，整国 OOD）

| 模型 | Precision | Recall | F1 | AUC | 漏抓率 | 多抓率 |
|---|---:|---:|---:|---:|---:|---:|
| GBDT + 手工特征 | 0.879 | 0.920 | **0.899** | 0.987 | 5.71% | 19.51% |
| CNN + LSTM（验证集阈值） | 0.436 | 0.966 | 0.601 | 0.976 | 19.05% | 17.07% |
| CNN + LSTM（分位阈值） | 0.842 | 0.799 | 0.820 | 0.976 | 5.71% | 19.51% |
| CNN + Mean（分位阈值） | 0.939 | 0.891 | **0.914** | 0.984 | **2.94%** | 19.51% |

GBDT 业务层：35 个模型事件、41 次 PIR 触发、38 个 GT 事件；漏抓 2 个（5.71%），多抓 8 个（19.51%）。Oracle 显示 PIR 自身有 5.26% 真漏触发与 12.20% 真误触发，PIR 召回 94.74%。

## 关键消融

| 实验 | 结果 |
|---|---|
| 逐设备 median/IQR 标准化 | 测试 F1 **0.439 → 0.899**（+0.459） |
| 单帧 vs 多帧 | GBDT F1：0.682 / 0.899 / 0.855（0.5 s / 2 s / 4 s 窗） |
| LSTM vs Mean | CNN AUC：0.976 vs 0.984 |
| 有无遥测融合 | CNN AUC：0.976 vs 0.973 |
| 时序特征打乱 | AUC 下降约 **0.211** |
| 同设备泄漏 | F1 +0.061；同国泄漏 +0.020 |

## 快速开始

本机可运行部分（无需 PyTorch）：

```bash
python -m pip install -r requirements.txt
python scripts/generate_data.py
python scripts/run_baseline.py
python -m unittest discover -s tests -v
```

可选：逐设备标准化消融：

```bash
python scripts/run_ablation_normalization.py
```

PyTorch 端到端模型（建议 GPU / Kaggle）：

```bash
python -m pip install -r requirements-kaggle.txt
python scripts/train_cnn.py --tag lstm
python scripts/train_cnn.py --tag mean --temporal mean
python scripts/train_cnn.py --tag single_frame --temporal mean --window-s 0.5
python scripts/train_cnn.py --tag no_telemetry --no-telemetry
```

已执行的讲解 notebook：`notebooks/热成像触发缺陷检出.ipynb`。

## 目录

```text
├── configs/                 # 数据与训练配置
├── docs/                    # 数据说明、真实数据接入
├── notebooks/               # 已执行 notebook
├── outputs/                 # 精选结果、指标与图表
├── scripts/                 # 数据生成 / 基线 / CNN / 阈值 / 图表
├── src/                     # 合成数据、特征、模型、后处理、评估
├── tests/                   # 事件合并与数据生成测试
├── requirements.txt
└── requirements-kaggle.txt
```

## 边界

- 指标均来自**合成数据**，不是任何生产系统的指标。
- 端到端实验使用的是约 3–5.5 万参数的**轻量 CNN**；仓库另有 ResNet-50 + LSTM 的代码路径，但未产出指标。
- iWildCam 只使用元数据 / 预览图做外部效度讨论，未训练真实数据模型。
- 课程 / 项目报告见 [thermal-trigger-paper.pdf](thermal-trigger-paper.pdf)（CIE6007 项目报告，匿名版：已去掉姓名与学号）。
- PIR 召回率、误触发率是合成参数，不代表真实设备。

## License

MIT
