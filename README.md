# 第四章 · RT-DETR-R18 剪枝与蒸馏

**[实验结果](research_results/ch4/)** · **[源码与复现](experiments_ch4/)** · [工控机测速骨架](工控机交付/ch4_align_probe/) · [第三章最新归档](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3/research_results/ch3)

[论文实验总览与三类结果入口](research_results/README.md)

**[第三章消融索引](research_results/ch3/README.md)** · **[第三章新模型技术手册](README_CH3_4070TI.md)** · [论文实验导航](research_results/README.md) · [工控机交付](工控机交付/README.md)

本分支为 `ch4`。下文保留第三章开发阶段的架构背景，第三章最终结果以 `ch3` 分支为准。

## 第三章改进模型总览（与原基线的架构联系）

原生基线 `U8.0.201_RT-DETR-R18` 共 27 层（层 0–7 骨干 `ResNet-18-vd`、层 9 `AIFI`、层 11–19 自上而下 FPN 输出小目标 `X3(80×80)`、层 20–25 自下而上 PAN 输出中目标 `F4(40×40)` 与大目标 `F5(20×20)`、层 26 `RTDETRDecoder`）。针对 `tomato_clean_v2` 验证集中**中目标占 87.1%、钠黄光色偏严重、小目标易遮挡**的特点，第三章按**三个正交功能槽位**在原基线上做最小侵入式扩展，全部保持 **`524/533`** 预训练权重无损语义迁移与初始化严格恒等起点：

```text
原模型数据流:  Backbone(0~7) ─► AIFI(9) ─► FPN ─► X3(80×80) ─► Down ─► Concat ─► F4 RepC3(40×40) ─► F5(20×20) ─► Decoder(26)
                                                       │                  │             │                            ▲
新模块落位:                                    【槽位一】IA-SFFM   【槽位二·候选2】 【槽位二·候选1】           【槽位三·训练损失】
                                               (P3 光照与小目标)    P4-CGF(门控融合) P4-MSC(条形大核)          O2M-Anneal / WIoU-v3
```

| 槽位 | 模块代号（`--variant`） | 与原模型的精确接口关系 | 目标痛点与推理成本 |
|---|---|---|---|
| **槽位一（已保留）** | **`IA-SFFM`**（`iasffm`） | 插在原层 19 `X3(80×80)` 后（新层 20），下游层号顺移 `+1` | 钠黄光色偏与小目标边缘校准；`+0.17%` 参数、`<0.1%` FLOPs |
| **槽位二（中目标二选一）** | **`P4-MSC`**（`p4_msc`） | 插在原 `F4 RepC3(40×40)` 后（不碰上游 `IA-SFFM`），总层数 `+1` | 中目标（87.1%）枝叶遮挡大核上下文补全；`+0.39%` 参数，纯 DWConv |
| **槽位二（中目标二选一）** | **`P4-CGF`**（`p4_cgf`） | 原地替换原 `F4` 入口 `Concat`，保持 `512ch` 直通 `F4 RepC3`（层数 `+0`） | 门控融合并把 `P3` 光照校准残差传导至 `P4` 中目标；`+0.41%` 参数 |
| **槽位三（损失二选一）** | **`O2M-Anneal`**（`o2m_anneal`） | 不改 YAML；解码器独立辅助头 `nq=300, k=2`，权重 `0.5→0.0` 余弦退火 | 密集正样本监督且消除后期分类过拟合；**0 推理开销** |
| **槽位三（损失二选一）** | **`WIoU-v3`**（`wiou_v3`） | 不改 YAML；仅替换回归项 `GIoU`，保留原生 `VFL` 与匈牙利匹配 | 动态聚焦中目标主力框、抑制遮挡模糊框有害梯度；**0 推理开销** |

> 完整模块原理、12 个新增变体（单模块 / `IA-SFFM` 两两叠加 / 完整三槽位组合）精确层号映射与校验命令，请直接阅读 **[第三章改进模型技术手册（README_CH3_4070TI.md）](README_CH3_4070TI.md)**。

## 基线说明

 Ultralytics 8.0.201 的RTdetr-v18

**模型定义**

| 内容 | 冻结设置 |
|---|---|
| 标识 | `U8.0.201_RT-DETR-R18`；包内 `ultralytics.__baseline__` |
| 框架版本 | `ultralytics.__version__ == '8.0.201'`，保留权重所需的包路径 |
| 结构文件 | [rtdetr-r18.yaml](ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml) |
| 骨干 | 三卷积 stem、ResNet18 的 2/2/2/2 个 BasicBlock |
| 颈部 | AIFI + FPN/PAN；输出256通道，四个 RepC3 内部128通道 |
| Decoder | 隐藏维度256，8个注意力头，300个正常query，3层解码 |
| 去噪嵌入 | 官方的 `nc` 行；不是 `nc+1` 行 |
| 输出协议 | 保留8.0.201的 `4+nc` 分数输出，每query取最大类别；不额外套YOLO NMS |
| 参数量 | COCO 80类：20,184,208；数据集类别数变化会改变分类相关参数量 |
| 最佳权重 | 以验证集内部 `mAP50-95` 选择 `best.pt` |
| 论文最终评分 | 各模型的预测JSON交给同一个 `pycocotools==2.0.10` 评估器 |

原权重中去噪嵌入的末行从未被有效类别索引使用。转换工具只删除这256个未使用参数，其他533个状态项严格加载；附带权重的转换前后160输入预测最大差为0。原权重未被覆盖，来源和哈希记录在 [权重来源](weights/rtdetr-r18.provenance.json)。

**环境**

以下命令均在本工程目录内执行。

验证环境为 Python 3.9.25、PyTorch 2.2.2+cu118、torchvision 0.17.2+cu118。直接依赖固定在 [requirements-research.txt](requirements-research.txt)，导出依赖在 [requirements-export.txt](requirements-export.txt)。使用独立环境，避免和其他版本的 `ultralytics` 混装。

```bash
# 在独立的 Python 3.9 环境内执行
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-research.txt
python -m pip install -r requirements-export.txt
# 需要 yolo 命令或从其他目录导入本包时，再执行
python -m pip install -e .

python -c "import ultralytics; print(ultralytics.__file__, ultralytics.__version__, ultralytics.__baseline__)"
```

在本目录直接运行 `train.py`、`val.py` 等脚本会优先使用本目录的包。运行 YOLO11/YOLO26 等其他框架的比较实验时，使用它们各自的环境；不要在这份旧框架里直接加载新模型权重。

**预训练权重**

本目录已提供转换后的 `weights/rtdetr-r18.pt`。若从源码重新准备，使用原提取版的权重：

```bash
python tools/prepare_pretrained.py --source ../uRTdetr/weights/rtdetr-r18.pt --output weights/rtdetr-r18.pt
```

工具不会覆盖已有输出。原文件 SHA256 为 `09d2bb02597162b10e7ef9a1f4146bd20fb638589579dcf73a67dcac21df5713`。训练请使用本目录转换后的权重，避免直接加载原始81行嵌入后静默跳过该项。

**训练**

当前论文采用 `tomato_clean_v2`，训练 3105 张、验证 385 张、测试 347 张，另隔离 163 张。`BASELINE_MANIFEST.json` 记录代码冻结提交 `e4cfdd0` 时的文件指纹。

```bash
python train.py --cfg research_results/02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/train-r18.yaml --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --device 0
```

论文基线使用 [150 轮训练配置](research_results/02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/train-r18.yaml)。batch=8，imgsz=640，AdamW，lr0=0.0001，weight_decay=0.0001，FP32，seed=0，mosaic=0，patience=40。仓库默认的 300 轮配置用于复现历史实验。Python API 同样通过 `cfg` 指定上述 150 轮配置。

```bash
# 修改运行名与有限的命令行覆盖
python train.py --cfg research_results/02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/train-r18.yaml --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --device 0 --batch 8 --name r18_seed1 --seed 1

# 从零训练：明确指定 YAML，不会加载预训练权重
python train.py --cfg research_results/02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/train-r18.yaml --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --model ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml --device 0 --name r18_scratch

# 从尚未完成的 last.pt 恢复；继续原run和原训练参数
python train.py --cfg research_results/02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/train-r18.yaml --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --resume runs/train/U8.0.201_RT-DETR-R18/weights/last.pt
```

默认每10轮另存一个checkpoint，`args.yaml` 保存最终解析后的训练参数，checkpoint内保存基线标识。训练结束会按官方流程去除优化器并保存FP16模型副本，加载后按默认FP32运行；文件大小不用于推断参数量。已结束并精简的权重不用于断点续训。

GPU `grid_sample` 反向传播仍受 PyTorch 的非确定性限制；固定seed和`deterministic=True`并不保证CUDA逐位一致。记录各实验的seed、环境和最终配置。

**验证与独立测试集**

训练期间只使用验证集选best，不使用测试集挑参数或挑checkpoint。

```bash
# 验证集
python val.py --weights runs/train/U8.0.201_RT-DETR-R18/weights/best.pt --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --device 0

# 仅在论文方案冻结后执行最终测试
python val.py --weights runs/train/U8.0.201_RT-DETR-R18/weights/best.pt --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --split test --device 0 --name r18_test
```

输出包括 `metrics.json` 与 `predictions.json`。类别表按 `ap_class_index` 映射名称；不再用数组行号冒充类别ID。默认640输入、FP32、conf0.001、max_det300，不使用测试时增强。RT-DETR无NMS，`iou`不是其NMS阈值；在YOLO中该参数仍可能参与NMS。

内部AP已采用101个召回率阈值的precision-envelope均值，但匹配与数据集处理仍不等于完整COCO评估。论文主表请使用下方共同评估结果，不直接混用不同仓库终端里的mAP。

**与 YOLO 等模型共同评分**

方案冻结后，统一生成一次测试集标注。该转换器针对本项目这类自建YOLO检测数据，类别ID为0到nc-1，名称顺序必须与各模型一致。

```bash
python tools/yolo_to_coco.py --data ../dataset/tomato_clean_v2/tomato_clean_v2.yaml --split test --output evaluation/tomato_test_gt.json

python tools/evaluate_coco.py --annotations evaluation/tomato_test_gt.json --predictions runs/val/r18_test/predictions.json --output evaluation/r18_test_coco.json

# 在YOLO原框架/环境中导出同一测试集的 predictions.json 后，用同一命令评分
python tools/evaluate_coco.py --annotations evaluation/tomato_test_gt.json --predictions /path/to/yolo/predictions.json --output evaluation/yolo_test_coco.json
```

各模型统一数据集与类别顺序、640输入、FP32测试、conf0.001、输出上限300，不使用TTA；记录各自模型本来的后处理。共同评分固定COCO bbox规则、IoU0.50到0.95、maxDets=[1,10,100]。这是标准COCO AP设置，区别于导出前保留300个候选。

数字或文字文件名均可，但导出ID必须与标注的原始类型一致。共同评估器先严格校验，再在内部统一映射为整数，支持混合文件名；缺失或错类型的ID、未知类别会直接报错。文件名推导的ID重复时，先修复命名。标准COCO数据集使用原始COCO标注及其80→91类别映射，不使用此自建集转换器。

评分JSON记录两份输入的SHA256、pycocotools版本和评估设置。没有对应GT的面积指标可能为-1，表示不适用，并非负精度。数据划分、类别顺序、预训练来源、训练轮数和调参预算也应在不同模型间固定或明确披露；不同架构可以保留各自公开记录的优化器方案。

**预测、速度与导出**

```bash
python detect.py --weights runs/train/U8.0.201_RT-DETR-R18/weights/best.pt --source ../dataset/tomato_clean_v2/images/val --device 0

python get_FPS.py --weights runs/train/U8.0.201_RT-DETR-R18/weights/best.pt --device 0 --imgsz 640 --batch 1 --warmup 50 --iterations 200 --output r18_fps.json

python export.py --weights runs/train/U8.0.201_RT-DETR-R18/weights/best.pt --format onnx --imgsz 640 --device cpu
python detect.py --weights runs/train/U8.0.201_RT-DETR-R18/weights/best.onnx --source ../dataset/tomato_clean_v2/images/val --imgsz 640 --device cpu
```

测速只包含融合后模型前向，不包含读图、预处理或后处理，不能与包含这些步骤的FPS混比。比较模型使用相同硬件、精度、batch和计时范围。`get_flops` 使用实际输入尺寸做THOP统计，不再把32小图的结果按面积外推；THOP统计覆盖范围也应在论文中说明。

当前验收范围包括固定形状ONNX和ONNX Runtime。动态图导出会明确拒绝；TensorRT、多卡NCCL、OpenVINO和INT8尚未实测。RT-DETR的量化校准数据入口已改用拉伸预处理的数据集，但不据此承诺量化精度。

**验收与版本追溯**

```bash
python -m unittest discover -s tests -v
```

完整回归还需要导出依赖；CUDA检查在无GPU时跳过。测试只使用隔离合成图，不修改论文数据集，也不代表真实数据集精度。最终结果见 [validation](validation)，改动说明见 [BASELINE_CHANGES.md](BASELINE_CHANGES.md)。

原审计和旧训练结果保留为历史证据。使用本版本重新建立正式基线，不把修复前的r18结果与修复后的改进结果混入同一消融表。基线文件、配置和预训练来源由 `BASELINE_MANIFEST.json` 记录。

代码遵循 [AGPL-3.0](LICENSE)。ResNet18迁移最初来自魔鬼面具版本，框架来源为 Ultralytics v8.0.201，具体修复与有意保留的差异均在改动说明中列出。
