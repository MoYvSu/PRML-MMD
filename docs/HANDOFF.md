# PRML-MMD 团队交接与冲榜指南（Handoff）

> **更新日期**：2026-12-13  
> **当前最高线上成绩**：**`0.602`**（`D-FINE-XLarge rgbir_dual` 5 折 WBF；单模型配对种子稳定 **`0.583 / 0.584`**）  
> **赛题入口**：AI Studio 星河社区 PRML 多模态目标检测赛（`https://aistudio.baidu.com/projectdetail/10897399`）  
> **榜单现状**：Top 8 位于 **`0.606 ~ 0.634`**，距冲入前排仅差 `0.004 ~ 0.032`

---

## 1. 赛题核心与成绩演进

### 1.1 数据与评测规则
- **数据规模**：`Train2000`（2,000 组 RGB + 热红外 IR + 深度 Depth 三元组）与 `Test1000`（1,000 组测试三元组）。
- **三大子域**（按文件名特征自动区分，分布存在明显差异）：
  - `png_6dig`：6 位数字命名的高清 `.png`（如 `000001.png`）
  - `png_clip`：带片段前缀的高清 `.png`（多为复杂/暗光场景，IR 信息量极高）
  - `jpg`：中低分辨率 `.jpg`（**在 `Train2000` 仅占 7.5%，在 `Test1000` 占 15.5%**，因此训练时使用 `--jpg-weight 2` 平衡采样）
- **12 个检测类别（等权宏平均 `mAP@50-95`，每类占总分 `1/12`）**：
  - `0: person`, `1: boat`, `2: animal`, `3: seat`, `4: sign`, `5: bicycle`, `6: car`, `7: ball`, `8: light`, `9: garbage can`, `10: uav`, `11: tricycle`
  - **关键难点**：评测按 IoU `0.50:0.05:0.95` 等权平均，且每张图按置信度截断最多 **100 个框**。其中 **3 个极稀缺类（`rare3`：`boat / ball / tricycle`）** 在整个 `Train2000` 与 `Test1000` 中实例数极少（`tricycle` 仅约 8~10 个），单个样本波动就会对总分造成 `±0.01+` 的影响。

### 1.2 里程碑战绩表（已线上核验）

| 阶段 / 方案 | 架构与模态 | 评测方式 | 线上 `mAP@50-95` | 关键结论 |
| --- | --- | --- | --- | --- |
| 早期基线 | YOLO11n / YOLO11m（7 通道三模态） | 单模型 | `0.45 ~ 0.46` | 长期瓶颈，小目标与跨模态表征不足 |
| 架构跃迁 | `D-FINE-XLarge`（`zeroconv` / `midfusion`）+ `local_g3_42x45` | 单模型 | `0.530 → 0.569` | 换用 DETR 系 `D-FINE` + 3×3 局部复核直接暴涨 |
| 旧方案上限（单种波动验证） | `D-FINE midfusion`（全量 16 ep，`seed=20261120` vs `20261210`） | 单模型双种子 | `0.574` / `0.560`（均值 **`0.5670`**） | 揭露单种子线上方差高达 **`0.014`**，且存在“模态偷懒”（IR 基本未用） |
| **核心突破（单模型）** | **`D-FINE rgbir_dual`**（丢弃 Depth + 双骨干 + 抗偷懒模态丢弃，双种子） | 单模型双种子 | **`0.583` / `0.584`**（均值 **`0.5835`**） | 两批均值 **`+0.0165`**，种子方差缩小 **`14×`**（`0.014 → 0.001`） |
| **当前最高（5 折融合）** | **`D-FINE rgbir_dual` 5 折 `swa.pt` + 局部复核 + WBF + 后处理** | 5 折同构 WBF | **`0.602`** | 5/5 折 IR 均为正收益，11/12 类别提升 |

---

## 2. 仓库结构与核心脚本导航

全项目统一遵守 [目录与命名约定 (`AGENTS.md`)](../AGENTS.md)（外层 `PRML_MultimodalDetection/` 为唯一项目根，数据压缩包放 `../archives/`，预训练权重放 `../weights/`，结果包放 `../results/` 或 `runs/`，均被 `.gitignore` 忽略，**切勿将权重、数据或压缩包提交进 Git**）。

| 文件路径 | 核心用途 |
| --- | --- |
| [`prml/multimodal_dfine.py`](../prml/multimodal_dfine.py) | 核心模型定义，包含突破架构 **`rgbir_dual`**（双完整 HGNetv2-X 骨干 + `SpatialRGBIRFusion` 空间门控融合 + 自动黑边回退）及历史 `midfusion` / `zeroconv` |
| [`train_prml_dfine_3modal.py`](../train_prml_dfine_3modal.py) | 主力训练与单模型导出入口（含 `COCO_WARM_MAP` 与 12/12 全覆盖 `OBJ365_WARM_MAP`、16:9 多尺度、`rgb_drop / ir_drop` 互斥丢弃、Copy-Paste、SWA、`local_g3_42x45` 导出） |
| [`prml/kfold_split.py`](../prml/kfold_split.py) | 固定 5 折分层分组划分（序列级防泄漏，兼顾 3 子域与极稀缺类，`data/splits/kfold5_stratified_s20261210/fold_{0..4}`） |
| [`dataset_tools/eval_oof_cv5.py`](../dataset_tools/eval_oof_cv5.py) | **全量 2,000 图无泄漏 OOF 评测引擎**：自动对比 `RGB-only` vs `Full RGB+IR` vs `Local`，拆分 `dense9 / rare3` 与三大子域，并扫描后处理阈值 |
| [`dataset_tools/export_cv5_wbf.py`](../dataset_tools/export_cv5_wbf.py) | **当前 `0.602` 导出脚本**：对多折/多模型推理执行 3×3 局部复核 + 类别级 WBF + `min_side>=12px` + `NMS 0.85` 打包 `results.zip` |
| [`config/infer/local_g3_42x45.json`](../config/infer/local_g3_42x45.json) | 经过验证的 3×3 局部视野复核配置（仅对含小框的大图裁剪复核，不破坏大框） |
| [`probe_modality_dfine.py`](../probe_modality_dfine.py) | 单模态信息量探针脚本（已证明纯 IR 有效、纯 Depth 无效） |
| [`dataset_tools/eval_val_inference.py`](../dataset_tools/eval_val_inference.py) | 单折推理策略/TTA/双模型融合快速离线验证工具 |
| [`dataset_tools/run_stageA_tta.py`](../dataset_tools/run_stageA_tta.py) | 多视图 TTA 与 7 模型 WBF 实验脚本（已验证嵌套过深无额外增益，仅作参考） |
| [`train_prml_mmgdino_3modal.py`](../train_prml_mmgdino_3modal.py) / [`train_prml_rfdetr_rgbir.py`](../train_prml_rfdetr_rgbir.py) | 跨架构探索归档（`MM-GroundingDINO-L` 与 `RF-DETR-Large`，已证实架构弱于 `D-FINE`） |
| [`docs/data_output_audit.md`](data_output_audit.md) | 早期数据与输出质量审计记录 |

---

## 3. 当前最优方案（`0.602`）技术核心与一键复现

### 3.1 为什么 `rgbir_dual` 能实现大跨越？
1. **彻底丢弃 Depth 分支**：单模态探针实测纯深度图 `mAP@50-95 = 0.0769`（`uav=0.000, ball=0.001, bicycle=0.009`），属于纯噪声/死重；纯热红外 IR 则达到 **`jpg = 0.4443 / png_clip = 0.4324`**，直接救回 RGB 漏检的 `tricycle / uav` 与大量夜间目标。
2. **双完整预训练骨干（`HGNetv2-X` × 2）+ 空间门控融合（`SpatialRGBIRFusion`）**：
   - 总参数 `96.17M`（IR 骨干 `33.23M` + 融合 `0.46M`），开启 `--grad-ckpt` 后在 `800×1440` 分辨率下峰值显存仅 **`7.28 GB`**，单张 24GB 4090 轻松训练。
   - 在 `S2 / S3 / S4` 三尺度执行非零初始化融合（初始 `0.85·RGB + 0.15·IR`），遇到 IR 全黑边或通道缺失时自动 100% 平滑回退至 RGB。
3. **抗偷懒互斥模态丢弃（Anti-Laziness Modality Dropout）**：
   - 此前 `midfusion` 存在严重“模态偷懒”（IR 分支输出能量 `auxE ≈ 0.005`，模型完全依赖 RGB）。
   - 训练中设置 `--rgb-drop-prob 0.22 --ir-drop-prob 0.15`（互斥丢弃，末 4 轮 SWA 窗口线性退火至 `0.0 / 0.05`），迫使网络真正学会用 IR 独立检测。结果 `auxE` 跃升至 **`0.10 ~ 0.20`**！
4. **2,000 图无泄漏 5 折 OOF 实证（`1211_rgbir_cv5_f{0..4}` `swa.pt`）**：
   - **5/5 折全部录得 IR 正增益**（`f0 +0.0199`, `f1 +0.0097`, `f2 +0.0045`, `f3 +0.0064`, `f4 +0.0206`）；
   - **2,000 图 Pooled OOF**：`RGB-only(G) = 0.52320` → **`Full RGB+IR(G) = 0.53558 (+0.01238)`** → **`Full Local = 0.54041`** → **`+ 后处理 = 0.54151 (+0.00110)`**；
   - **11/12 类别因 IR 受益**（`light +0.0697`, `sign +0.0158`, `car +0.0157`, `uav +0.0118`, `boat +0.0110`, `tricycle +0.0109`）；三大子域全部提升（`png_clip +0.0175`, `jpg +0.0076`, `png_6dig +0.0031`）。
5. **物理先验后处理（OOF 稳健 `+0.0011`）**：
   - `Train2000` 全部 14,417 个真实 GT 中，最小框长边 `min(max(w, h)) = 10.00 px`（`<10px` 为 0 个，`<12px` 仅 4 个）。
   - 推理导出统一过滤 `min_side < 12px` 碎噪声框，并执行同类高阈值去重 `NMS IoU = 0.85`。

### 3.2 一键复现命令（在 `MMD_baseline/` 目录下执行）

> **环境要求**：Python 3.12 + PyTorch 2.8.0 (cu128) + `transformers>=5.x` + `ultralytics`（`pip install -e .`）。离线加载 HF 模型时请确保代码中已设置 `use_kernels=False`。  
> **数据与权重位置**：数据解压至 `MMD_baseline/data/{Train2000,Test1000}`，预训练权重 `ustc-community/dfine-xlarge-obj2coco` 放至 `../weights/dfine-xlarge-obj2coco`。

#### (1) 生成固定 5 折分层划分（若尚未生成）
```bash
python -m prml.kfold_split
```

#### (2) 训练 5 折 `D-FINE rgbir_dual`（单张 4090 约 1.5h/折）
```bash
for F in 0 1 2 3 4; do
  python train_prml_dfine_3modal.py train \
    --name 1211_rgbir_cv5_f${F} \
    --arch rgbir_dual \
    --train-list data/splits/kfold5_stratified_s20261210/fold_${F}/train.txt \
    --val-list data/splits/kfold5_stratified_s20261210/fold_${F}/val.txt \
    --rgb-drop-prob 0.22 --ir-drop-prob 0.15 \
    --jpg-weight 2 --rare-rfs \
    --copypaste-prob 0.30 --close-copypaste-epochs 4 \
    --multi-scale --epochs 20 --close-mosaic-epochs 4 --swa-epochs 4 \
    --batch 4 --grad-accum 2 --grad-ckpt \
    --lr-backbone 1.8e-5 --lr-ir 3.0e-5 --lr-head 1.8e-4 --lr-aux 2.5e-4 \
    --seed 20261210
done
```

#### (3) 全量 2,000 图无泄漏 OOF 评测（验证任何改动必跑！）
```bash
python dataset_tools/eval_oof_cv5.py \
  --prefix 1211_rgbir_cv5 \
  --split-dir data/splits/kfold5_stratified_s20261210 \
  --ckpt-name swa.pt \
  --out-dir runs/1211_rgbir_cv5_oof
```

#### (4) 导出 5 折 WBF 最高分提交包（线上 **`0.602`**）
```bash
python dataset_tools/export_cv5_wbf.py \
  --checkpoints \
    runs/1211_rgbir_cv5_f0/weights/swa.pt \
    runs/1211_rgbir_cv5_f1/weights/swa.pt \
    runs/1211_rgbir_cv5_f2/weights/swa.pt \
    runs/1211_rgbir_cv5_f3/weights/swa.pt \
    runs/1211_rgbir_cv5_f4/weights/swa.pt \
  --local-config config/infer/local_g3_42x45.json \
  --wbf-iou 0.60 --min-side 12 --nms-iou 0.85 \
  --output-dir ../results/1212_rgbir_cv5_wbf
```

#### (5) 训练全量 2,000 图单模型并导出（线上 **`0.583 / 0.584`**）
```bash
python train_prml_dfine_3modal.py train \
  --name 1212_rgbir_full_s1 \
  --arch rgbir_dual --full-data \
  --rgb-drop-prob 0.22 --ir-drop-prob 0.15 \
  --jpg-weight 2 --rare-rfs \
  --copypaste-prob 0.30 --close-copypaste-epochs 4 \
  --multi-scale --epochs 20 --close-mosaic-epochs 4 --swa-epochs 4 \
  --batch 4 --grad-accum 2 --grad-ckpt \
  --lr-backbone 1.8e-5 --lr-ir 3.0e-5 --lr-head 1.8e-4 --lr-aux 2.5e-4 \
  --seed 20261120

python train_prml_dfine_3modal.py export \
  --checkpoint runs/1212_rgbir_full_s1/weights/swa.pt \
  --arch rgbir_dual \
  --local-config config/infer/local_g3_42x45.json \
  --min-side 12 --nms-iou 0.85 \
  --output-dir ../results/1212_rgbir_full_s1
```

#### (6) AI Studio 提交规范
- 导出的 `results.zip` 内严格包含 **1,000 个 `.txt`** 文件（对应 `Test1000/visible` 的每个 stem），每行格式：`cls cx cy w h conf`（归一化到 `[0, 1]`，单图 `≤100` 行）。
- 在 AI Studio 项目 BML Codelab 中上传并创建新版本，再到赛题提交页选择该版本（比赛文件与附件均选同一份 `results.zip`）。

---

## 4. 核心科学结论与「避坑清单」（已证伪路线，切勿重复踩坑）

> **铁律 1 — 严禁单折/单种子拍脑袋决策**：旧方案单种子线上波动可达 `0.014`（`0.560` vs `0.574`）。所有新思路必须先跑 **`fold_0` 同配置对照**，有效后再跑 **5 折 2,000 图 OOF**，并分开观察 **`dense9`（9 个常规类）** 与 **`rare3`（`boat/ball/tricycle`）**。本项目的 2,000 图 OOF 已经多次精准预测了线上涨跌。

> **铁律 2 — 训练必须严格使用 100% 原始 `Train2000/labels`**：人工修补标注或混入 `Test1000` 标注反而掉分！原因在于官方标注体系系统性省略了极小/远景模糊目标，人工“更勤快地补框”会改变召回校准分布，拉低 `rare3` 高精度 AP。

已证伪/收益为负的方向汇总：

| 已验证死胡同 | 实测数据 | 失败根因与结论 |
| --- | --- | --- |
| **深度图分支 / REC 比特平面深度** | 纯 Depth 探针 `0.077`；REC 线上 `0.551 / 0.542` | `Train2000/Test1000` 深度图存在严重空洞与缺失，直接舍弃 Depth，专注 `RGB+IR` |
| **人工补标 `Train2000` + `Test1000` 稀缺类切片 Copy-Paste** | 2,000 图 OOF `0.5415 → 0.5322 (-0.0093)`；线上 **`0.587`**（较 `0.602` 跌 `-0.015`） | 拆解发现高分辨率本身赢了 **7/9 常规类**（`garbage_can +0.010, person +0.008`），是人工补标/测试切片导致 `rare3` 暴跌 **`-0.0383`**（`boat -0.046, tricycle -0.040`） |
| **349 张 `Test1000` 整图加入训练（`extra_list`）** | 双种子线上 `0.568 / 0.561`（均值 `0.5645` vs 基线 `0.5670`） | 分布偏置叠加标注风格差异，无稳定正收益 |
| **7 模型 × 多尺度/翻转嵌套 TTA WBF** | 单模型 TTA OOF `+0.0094`，但嵌套进 7 模型 WBF 线上仅 **`0.600`**（vs `0.602`） | 同构 `704×1280` 5 折已接近该架构上限，三层嵌套 WBF 过度稀释了稀缺类置信度 |
| **跨种子权重平均（Model Soup）** | 离线 `garbage_can` 召回 `185→60`，`tricycle` `14→5` | 非 COCO 类别分类头与融合门控随机初始化，不同种子间不具备线性模式连通性（Linear Mode Connectivity） |
| **缩小 `.jpg` 推理分辨率（`384×640`）** | `fold_0` `jpg` AP 从 `0.591` 暴跌至 `0.332` | `.jpg` 仍需保持 `704×1280` 推理 |
| **`MM-GroundingDINO-Large`（Swin-L + BERT）** | `fold_0 = 0.492`（落后 D-FINE `-0.051`，`mAP75 -0.103`，耗时 `5.8h/折`） | 架构过重且精定位能力显著弱于 D-FINE，性价比低，放弃 |
| **`RF-DETR-Large-2026`（DINOv2-ViT-S）** | `fold_0 = 0.456`（落后 `D-FINE rgbir_dual` `0.568` 达 `-0.112`） | 单尺度 `P4`（stride-16）缺乏 stride-8 小目标特征；但低权重融合（`0.4`）仍令 `mAP75 +0.005`、`rare3 +0.017`，**证实了 ViT+CNN 跨架构互补价值**！（注：`RF-DETR-2XLarge` 为闭源 `rfdetr_plus`，无法获取） |

---

## 5. 服务器现状与已保留资产

当前 4090 服务器已完成磁盘清理（约 **24 GB 可用空间**，GPU 空闲），以下核心资产已保留在服务器项目目录中（具体连接信息请向队内负责人单独获取，**切勿写入仓库**）：

- **已训练核心权重（`MMD_baseline/runs/`）**：
  - `1211_rgbir_cv5_f{0..4}/weights/{swa.pt, best.pt}`：当前 `0.602` 的完整 5 折主力模型
  - `1211_rgbir_cv5_oof/`：2,000 图 OOF 详细预测与指标 JSON（所有后续融合/调参的基准）
  - `1212_rgbir_full_s1`、`1212_rgbir_full_s2`：全量单模型双种子（线上 `0.583 / 0.584`）
  - `1209_planA`、`1211_dfine_f0`、`1213_rfdetr_rgbir_f0`：历史对照与跨架构对照权重
- **已下载预训练权重（`../weights/`）**：
  - `dfine-xlarge-obj2coco`（当前主力预训练权重）
  - **`deimv2-dinov3-x-coco`**（**已下载就绪！** 见下方路线 1，可直接开发验证）
  - `rf-detr`

---

## 6. 下一步冲榜路线图（`0.602 → 0.62 ~ 0.63+`，按推荐优先级排序）

当前 `D-FINE-XLarge`（CNN 骨干 `HGNetv2-X`）单架构 5 折已在 `0.602` 附近饱和。**冲击 Top 5（`0.62+`）最干净、胜率最高的四条路线如下**：

### 优先级 1：跨架构 ViT + CNN 融合 — **`DEIMv2-DINOv3-X` (`rgbir_dual`)**（最高预期 `+0.015 ~ +0.025`）
- **为什么是它**：
  - 它是目前公开可用的**最强真 ViT 检测器之一**（Meta `DINOv3-ViT` 骨干 + 3 尺度 Spatial Tuning Adapter `S2/S3/S4`（**具备 stride-8 小目标能力**，彻底规避了 `RF-DETR-Large` 单尺度 `P4` 的致命缺陷）+ D-FINE FDR 解码器，COCO `57.8% AP`）。
  - 权重 `../weights/deimv2-dinov3-x-coco` **已下载在服务器上**，且原生兼容当前 `transformers 5.27.0`。
- **实施与避坑要点**：
  1. 复用 `SpatialRGBIRFusion` 思想，给 `DEIMv2` 接入双路 `RGB+IR` 骨干与 `rgb_drop=0.22 / ir_drop=0.15`。
  2. **关键踩坑提醒**：加载配置时**必须先设置 `cfg.eval_size = None; cfg.anchor_image_size = None` 且 `use_kernels=False`**；使用标准 ImageNet 均值方差归一化；由于预训练 2D RoPE 是在正方形 `640×640` 上学的（零样本直接推 `704×1280` 只有 `0.068`），必须以 `704×1280` 微调约 20 轮让 RoPE 充分适配 16:9。
  3. **推进节奏**：先单跑 `fold_0`（约 1.5~2h），验证单折 `≥0.55` 且与 `1211_rgbir_cv5_f0` WBF 融合有明显正向增益后，再跑满 5 折与现有 `D-FINE` 5 折做跨架构 WBF！

### 优先级 2：12/12 全语义热启动 — **`dfine-xlarge-obj365` (`rgbir_dual`)**（预期 `+0.008 ~ +0.015`）
- **为什么是它**：当前 `dfine-xlarge-obj2coco` 仅覆盖 COCO 的 9/12 类，最难且权重占 `3/12` 的 **`garbage can / uav / tricycle`** 分类头全是随机初始化！
- **实施极其省力**：HuggingFace 官方提供 `ustc-community/dfine-xlarge-obj365`（Objects365 365 类预训练），且 **`OBJ365_WARM_MAP`（12/12 全映射）已经写好在 [`train_prml_dfine_3modal.py`](../train_prml_dfine_3modal.py#L68-L103) 中**！下载权重后直接用 `--weights ../weights/dfine-xlarge-obj365` 跑 `fold_0` 对照即可，同样在 100% 原始 `Train2000/labels` 上训练，还能和 `obj2coco` 版做预训练多样性 WBF。

### 优先级 3：纯净版高分辨率 `832×1472` `D-FINE rgbir_dual` 5 折（多尺度 WBF，预期 `+0.005 ~ +0.010`）
- **实证依据**：Stage B 实验虽然因混入人工修标导致 `rare3` 崩盘，但在 `dense9` 上证明了 `--high-res`（`[704×1280 .. 896×1600]`，推理 `832×1472`）在 **7/9 常规类稳定领先**（`garbage_can +0.010, person +0.008, sign +0.005`）。
- **实施**：严格去掉 `--label-dir` 和 `--test-cp-json`，在 **100% 原始 `Train2000/labels`** 上重跑 `--high-res --img-h 832 --img-w 1472`，然后与现有 `704×1280` 5 折做跨分辨率 WBF（天然规避单模型嵌套 TTA 的稀释问题）。

### 优先级 4：精细化 OOF 后处理与第二 CNN 骨干（锦上添花）
- **按类别 OOF 标定 WBF 参数**：基于 2,000 图 OOF 网格搜索不同类别的 `wbf_iou`（密集小目标 vs 大目标）与不同架构间的融合权重（切忌在 `Test1000` 上盲调）。
- **第二 CNN 架构候选**：`RT-DETRv2-R101`（ResNet-101 骨干，同样原生 HF），若 `DEIMv2-DINOv3-X` + `D-FINE-obj365` 融合完成后仍有算力，可补充作为第三异构家族。
