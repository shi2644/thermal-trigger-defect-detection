# Kaggle iWildCam 数据说明（并行验证）

> 数据源：Kaggle 数据集 [`thanhquang71/iwildcam-v2.0-2020-wilds-dataset`](https://www.kaggle.com/datasets/thanhquang71/iwildcam-v2-0-2020-wilds-dataset)
> 这是 **WILDS iWildCam v2.0** 的 Kaggle 镜像，约 **12 GB**，许可为 CDLA-Permissive 1.0。
>
> 当前仓库只下载了**元数据 + 少量样本图像**用于确认格式；全量图像未下载。样本与完整数据都不进入 git。

---

## 1. 为什么用它、不能用它做什么

iWildCam 是**相机陷阱 burst 图片**数据，每条序列（burst）包含同一机位连续拍摄的若干帧。

| 能力 | 能否覆盖 |
|---|---|
| 有目标 / 空图二分类 | ✅ |
| burst 多帧时序建模 | ✅ |
| 跨机位 / 跨地区泛化（location-disjoint） | ✅ |
| 多抓 / 误触发（空图被判为有目标） | ✅ 用空图序列做代理 |
| **漏抓（该触发却没触发）** | ❌ 没有连续录像 + PIR 时间戳 |

因此定位是：**真实 Kaggle 数据验证模型层与多抓检测**；**合成连续录像保留完整漏抓/多抓 + PIR 比对链路**。两者并行、分开汇报。

---

## 2. 当前已下载内容

目录：`data/kaggle_iwildcam/`

```
data/kaggle_iwildcam/
├── meta/
│   ├── metadata.csv                           # 33 MB，203,029 张图的元数据
│   ├── categories.csv                         # 类别表（含 empty）
│   └── iwildcam2021_train_annotations_final.json  # 82 MB，COCO 风格标注
├── images/                                    # 149 张样本 JPEG（约 8 MB）
├── sample_manifest.csv                        # 第一版抽样清单（28 张）
└── preview_manifest.csv                       # 最终预览清单（6 个 burst × 4 帧）
```

样本预览图：[outputs/figures/iwildcam_sample_grid.png](../outputs/figures/iwildcam_sample_grid.png)

---

## 3. `metadata.csv` 字段

| 字段 | 含义 |
|---|---|
| `split` | `train` / `val` / `test` / `id_val` / `id_test`；`test` 是 location-disjoint 的 OOD 划分 |
| `location` | 机位 ID（共 323 个） |
| `location_remapped` | WILDS 重映射后的机位 ID |
| `seq_id` | burst / 序列 ID（共 36,484 条） |
| `sequence_remapped` | WILDS 重映射后的序列 ID |
| `y` | 类别 ID；**0 = empty（无动物）** |
| `category_id` | 原始类别 ID |
| `datetime` | 拍摄时间 |
| `filename` | 图像文件名 |
| `image_id` | 图像 UUID（与 filename 基本一致） |

样本图像实际尺寸以 796×448、560×448、597×448 为主（Kaggle 镜像已做缩放，并非原始 1920×1080）。

---

## 4. 数据规模与分布

| 项 | 数值 |
|---|---|
| 图像总数 | 203,029 |
| burst / 序列数 | 36,484 |
| 机位数 | 323 |
| 类别数（含 empty） | 182 |
| **empty（y=0）** | **69,487（34.2%）** |
| train / test / val | 129,809 / 42,791 / 14,961 |
| id_val / id_test | 7,314 / 8,154 |

> 34.2% 的空图是「多抓/误触发」的天然负样本；按 location 分组划分可直接做 OOD 评估。

---

## 5. 标注 JSON 的实际情况

`iwildcam2021_train_annotations_final.json` 结构为：

```json
{
  "images": [{"id": "...", "seq_id": "...", "location": 3, "datetime": "...", "width": 1920, "height": 1080, ...}],
  "annotations": [{"id": "...", "image_id": "...", "category_id": 73}],
  "categories": [{"id": 0, "name": "empty"}, ...]
}
```

**注意：这份标注只有图像级 category_id，没有 bbox / segmentation。**
如果需要检测框或实例掩码，应使用 **iWildCam 2022（FGVC9）** 的 `instance_masks/`（Kaggle 竞赛数据），或 MegaDetector 预训练检测器另行生成。

---

## 6. 预览样本说明

最终预览包含 6 个 burst，每行 4 帧：

| 行 | split | 类别 | 机位 | 画面特点 |
|---|---|---|---|---|
| 1 | train | empty（空图） | 165 | 彩色，近处植物遮挡 |
| 2 | train | mazama temama（鹿） | 512 | 红外夜视 |
| 3 | train | tapirus bairdii（貘） | 453 | 彩色白天 |
| 4 | test (OOD) | empty（空图） | 336 | 彩色，灌丛 |
| 5 | test (OOD) | equus quagga（斑马） | 131 | 红外 |
| 6 | test (OOD) | puma concolor（美洲狮） | 519 | 彩色 |

这些序列用于确认：
- burst 内帧的时间连续性；
- 彩色 / 红外夜视两种成像差异；
- empty 与动物样本的视觉差异；
- train / test 机位与场景的域差异。

---

## 7. 如何获取完整数据

### 方式 A：Kaggle Notebook 挂载（推荐）

1. 在 Kaggle 创建 Notebook；
2. 右侧 **Add Data** → 搜索 `iwildcam-v2.0-2020-wilds-dataset` → 添加；
3. 数据会挂载到 `/kaggle/input/iwildcam-v2.0-2020-wilds-dataset/iwildcam_v2.0/`，无需下载；
4. 运行后续的 `scripts/train_iwildcam.py`（待实现）或自定义训练脚本。

### 方式 B：本地下载

```powershell
..\..\.venv\Scripts\python.exe -m kaggle datasets download `
  -d thanhquang71/iwildcam-v2.0-2020-wilds-dataset `
  -p data/kaggle_iwildcam/full --unzip
```

约 12 GB，解压后更大；下载前确认磁盘空间。

### 方式 C：只下元数据 + 抽样图像（当前做法）

```powershell
# 元数据
..\..\.venv\Scripts\python.exe -m kaggle datasets download `
  -d thanhquang71/iwildcam-v2.0-2020-wilds-dataset `
  -f iwildcam_v2.0/metadata.csv -p data/kaggle_iwildcam/meta --unzip

# 单张图像（示例）
..\..\.venv\Scripts\python.exe -m kaggle datasets download `
  -d thanhquang71/iwildcam-v2.0-2020-wilds-dataset `
  -f "iwildcam_v2.0/train/<filename>.jpg" -p data/kaggle_iwildcam/images --unzip
```

---

## 8. 下一步（并行验证）

1. `src/iwildcam.py`：读取 metadata，按 `seq_id` 组 burst，二分类标签 `y != 0`
2. `TriggerNet` 增加 burst 模式：每个 burst 采样 T 帧（默认 4），标签为 burst 级
3. 训练/评估：binary F1、AUC、按 location 分组的 OOD；empty 序列作为多抓代理
4. 与合成链路的指标**分开记录**，不混写；iWildCam 结果不得写成漏抓率

> 诚实边界：iWildCam 是图片 burst，不是连续录像；它不能替代 PIR 时间戳比对，也不能产出漏抓率。
