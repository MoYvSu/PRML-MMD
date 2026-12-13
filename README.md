# PRML-MMD

> **新加入队友请先阅读：[团队交接与冲榜指南 (`docs/HANDOFF.md`)](docs/HANDOFF.md)** — 包含完整分数演进（`0.45 → 0.5835 单模型 → 0.602 五折 WBF`）、核心架构（`D-FINE-XLarge rgbir_dual`）、一键复现命令、避坑清单与下一步冲榜路线图（`0.602 → 0.62+`）。

融合可见光（RGB）、热红外和深度图的 12 类目标检测项目。最新主线方案已从早期三模态 YOLO11（`0.45–0.46`）与三模态 `D-FINE midfusion`（`0.567` 两批均值）升级为 **双骨干 `RGB+IR` D-FINE-XLarge（`rgbir_dual`）+ 抗偷懒模态丢弃 + 3×3 局部视野复核 + 5 折 WBF**，线上榜单已达 **`0.602`**（单模型配对种子稳定 **`0.583 / 0.584`**）。

比赛项目根为外层的 `PRML_MultimodalDetection`。数据压缩包放在 `../archives/`，预训练权重放在 `../weights/`，解压数据和运行产物分别放在本仓库的 `data/` 和 `runs/`。目录及命名规则见 [项目约定](AGENTS.md)。

## 运行基线

在仓库根目录执行。已验证的 GPU 环境使用 Python 3.12、PyTorch 2.8.0、torchvision 0.23.0 和 CUDA 12.8。在有兼容驱动的环境里，先安装对应的 PyTorch，再安装本仓库的依赖。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

将数据解压到 `data/`，并把 [YOLO11n 预训练权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) 放在 `../weights/yolo11n.pt`。

```text
data/
├── Train2000/    visible/、infrared/、depth/、labels/
└── Test1000/     visible/、infrared/、depth/
```

```bash
python train_prml_baseline.py --split-only
python train_prml_baseline.py --epochs 50 --weights ../weights/yolo11n.pt --name 20261129_yolo11n
```

第一条命令生成或复核固定的 **1,600 组训练、400 组验证**名单。划分会根据文件名合并可识别的拍摄序列，并兼顾类别和图像格式。第二条命令使用 [基线配置](config/train/baseline.yaml)，以 **1024 像素、每批 8 组、混合精度**训练。将 `--name` 中的日期换成实际启动日期。验证使用从 `Train2000` 划出的 400 组，`Test1000` 用于最终预测。

- **验证指标**位于 `runs/<实验名>/results.csv`。
- **最佳权重**位于 `runs/<实验名>/weights/best.pt`。
- **过程图及阶段权重**默认在第 1 轮、每 5 轮及末轮保存，位置见[训练产物说明](docs/training.md)。
- **创建另一次实验**时可传 `--name` 指定新的输出目录。

## 单模型局部复核

[predict_prml_local_views.py](predict_prml_local_views.py) 从原图同步裁取三模态局部视野，用同一套权重复核小框。`local_scores_positions` 用局部预测修正已有框的分数和位置。

使用已训练的七通道 YOLO11m 权重时，将输出指定到对应实验的 `submission/<mode>/`。已选定推理方式时可直接导出提交包。

```bash
python predict_prml_local_views.py export-direct --weights runs/yolo11m_pretrained_1024_e50/weights/best.pt --mode local_scores_positions --output-dir runs/yolo11m_pretrained_1024_e50/submission/local_scores_positions
```

该目录保存含 1,000 个预测 TXT 的 `results.zip` 和导出记录 `export.json`。需要先做本地验证对照时，使用相同的 `--weights` 和 `--output-dir` 先运行 `validate`，再用 `export` 导出。

## D-FINE-XLarge 基线（RGB 与三模态 Mid-Fusion 单模型）

[train_prml_dfine.py](train_prml_dfine.py) 为纯 RGB 单模型入口；[train_prml_dfine_3modal.py](train_prml_dfine_3modal.py) 基于 [prml/multimodal_dfine.py](prml/multimodal_dfine.py) 实现统一三模态单模型（`midfusion` 架构拷贝预训练 IR 浅中层权重，搭配双通道物理深度与 stride-8 Zero-Conv 门控注入，支持 16:9 多尺度、`.jpg` 采样加权、全量训练、SWA 及 3×3 局部视野导出）：

```bash
python train_prml_dfine_3modal.py train --name 20261130_dfine_x_midfusion_full --arch midfusion --full-data --jpg-weight 2 --multi-scale --epochs 16 --swa-epochs 4 --batch 6
python train_prml_dfine_3modal.py export --checkpoint runs/20261130_dfine_x_midfusion_full/weights/swa.pt --arch midfusion --local-config config/infer/local_g3_42x45.json --output-dir runs/20261130_dfine_x_midfusion_full/submission/swa_local_g3_42x45
```

## 仓库导航

| 位置 | 用途 |
| --- | --- |
| [train_prml_baseline.py](train_prml_baseline.py) | 三模态 YOLO11 预训练基线入口 |
| [train_prml_dfine.py](train_prml_dfine.py) | D-FINE-XLarge 纯 RGB 单模型入口 |
| [train_prml_dfine_3modal.py](train_prml_dfine_3modal.py) | 统一三模态 D-FINE-XLarge（`midfusion` / `zeroconv`）训练与局部视野导出入口 |
| [config/infer/local_g3_42x45.json](config/infer/local_g3_42x45.json) | 3×3 局部视野复核推理配置 |
| [config/train/](config/train/) | 可复用的训练参数与留存设置 |
| [prml/](prml/) | 验证划分、阶段权重和过程图的实现 |
| [multimodal_config.py](multimodal_config.py) | 模型与数据配置路径、设备和参考输出位置 |
| [train_yolo_3modal.py](train_yolo_3modal.py)、[test_yolo.py](test_yolo.py) | 参考仓库的训练和预测入口 |
| [ultralytics/](ultralytics/) | 参考仓库使用的框架源码，包含三模态读取、融合和模型配置 |
| [dataset_tools/](dataset_tools/)、[tests/](tests/) | 上游数据维护工具和框架测试 |
| [docs/upstream/](docs/upstream/) | 参考仓库说明与 Ultralytics 中英文原始说明 |

数据、权重、训练与预测输出放在本地或服务器，通过 [Git 忽略规则](.gitignore) 管理。

## 上游来源

项目基于 [Hongyao-Chen/MMD_baseline](https://github.com/Hongyao-Chen/MMD_baseline) 的 `120b08d` 版本。参考脚本的默认训练设置、数据工具说明，以及 Windows 和 CPU 安装方式见[参考仓库文档](docs/upstream/mmd-baseline.md)。许可见 [LICENSE](LICENSE)。
