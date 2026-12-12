"""热成像触发缺陷检出（工业红外相机项目复现）。

模块划分：
- synthetic   合成多国/多设备热成像连续录像 + PIR 时间戳 + 遥测
- features    热成像帧级手工特征 + 滑窗聚合（本机 sklearn 基线）
- baseline    HistGradientBoosting 基线模型
- postprocess 概率 → 事件片段 → 与 PIR 时间戳匹配 → 漏抓/多抓清单
- evaluate    模型层与业务层评估
- dataset / model / train_torch  PyTorch 主模型（Kaggle / GPU）
"""
