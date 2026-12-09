# PRML-MMD 目录和命名约定

比赛文件统一归入现有的 `PRML_MultimodalDetection` 项目。服务器使用相同的相对目录结构。新建、下载、训练和导出前必须核对最终路径，比赛文件禁止写入课程项目 `PRML`。

```text
PRML_MultimodalDetection/
├── archives/                           原始数据压缩包
├── weights/                            通用预训练权重
├── .venv/                              Python 环境
└── MMD_baseline/                        Git 仓库
    ├── config/train/                    可复用的训练配置
    ├── data/
    │   ├── Train2000/                   原始训练数据和标注
    │   ├── Test1000/                    原始测试数据
    │   ├── splits/                      固定训练和验证名单
    │   ├── variants/                    派生训练集
    │   └── audits/                      数据审查和人工补标
    │       ├── depth/
    │       └── labels/
    ├── results/                         统一扁平提交目录（单层短名）
    │   └── <mmdd>_<tag>/
    │       ├── results.zip
    │       └── export.json
    └── runs/
        └── <mmdd>_<tag>/
            ├── resolved.yaml            实际使用的配置
            ├── train.log
            ├── results.csv
            ├── weights/
            └── monitor/                 固定验证样本的过程图
```

- **实验和提交目录**统一使用简短的 `<mmdd>_<tag>`（例如 `1209_midfusion`、`1210_copypaste`），避免冗长前缀和多层嵌套；同日复跑加 `_v2`，详细模型和超参数记入 `resolved.yaml` 与 `export.json`。
- **对照实验**共用一个实验目录，训练组用简短子目录名，例如 `control/`、`pseudo/`。组内保存自己的配置、日志、指标、权重和过程图。生成的伪标签补丁放在实验的 `patch/`，抽查图放在 `review/`。发布可复用的训练数据副本时使用 `data/variants/<id>/`。
- **训练产物**随实验保存。权重使用 `best.pt`、`last.pt`、`swa.pt`、`epoch_###.pt`，过程图使用 `monitor/epoch_###/`。人工补标和审查报告放在 `data/audits/` 对应目录，原始标注与补丁各自保存。
- **提交文件**统一扁平输出至 `MMD_baseline/results/<mmdd>_<tag>/`（不再嵌套 `runs/.../submission/<mode>/` 两层）。ZIP 文件固定叫 `results.zip`，导出记录固定叫 `export.json`。
- **执行和交付**时，使用 `--name`、`--output-dir` 等参数明确指定合规位置，链接直接指向该目录的成品。数据、补丁、权重、日志、预测及提交包使用现有 Git 忽略目录保存。
