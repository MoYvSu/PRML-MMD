# 训练配置与实验产物

## 运行与复现

默认训练参数集中在 [config/train/baseline.yaml](../config/train/baseline.yaml)。在仓库根目录运行：

```bash
python train_prml_baseline.py --config config/train/baseline.yaml --name baseline_pretrained_1024_e50
```

沿用仓库原有命令时可以省略 `--config`。`--epochs` 和 `--weights` 分别覆盖训练轮数和初始权重。每个实验使用独立名称和输出目录，已有同名目录时训练会报错。

[YOLO11s 对照配置](../config/train/yolo11s.yaml)将模型大小改为 `s`，并使用对应的 `yolo11s.pt` 预训练权重。在仓库根目录准备权重后运行 `python train_prml_baseline.py --config config/train/yolo11s.yaml`。

跑对照实验时，复制 YAML、修改要比较的参数，并指定不同的 `--name`。`resolved.yaml` 保存实际参数、Git 提交、运行库版本，以及模型配置、初始权重和划分名单的 SHA-256，方便复核输入是否一致。

## 每次训练保留的文件

```text
runs/<实验名>/
├── resolved.yaml           实际配置、代码版本及输入文件指纹
├── args.yaml               Ultralytics 训练参数
├── train.log               训练日志
├── results.csv             逐轮损失和验证指标
├── results.png             训练曲线
├── class_metrics.csv       最终选中权重在验证集的逐类指标
├── weights/
│   ├── best.pt             验证表现最佳的权重
│   ├── last.pt             最后一轮权重
│   └── epoch_005.pt        含优化器状态的阶段 checkpoint
└── monitor/
    ├── samples.txt         固定的验证样本名单
    └── epoch_005/          同一批样本的人工框和预测框对比图
```

默认在第 1 轮、每 5 轮及末轮保存阶段 checkpoint 和 8 组验证图。阶段权重保留优化器等接续训练所需的状态。可在配置的 `artifacts` 中调整间隔、样本数量和展示置信阈值。

对比图左边是人工标注，右边是对应阶段的预测。模型仍读取 RGB、热红外、深度三种图像，框统一叠加在彩色图上。观察样本固定取自 `Train2000` 的验证划分；`Test1000` 留给正式预测。训练曲线和逐类 CSV 在训练结束时生成。

训练结果、样本名单、图像和权重统一保存在被 Git 忽略的 `runs/` 下，代码仓库跟踪实验模板和实现。
