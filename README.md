# uRTdetr —— 干净的 RT-DETR 基线

以 **Ultralytics 官方 v8.0.201** 为对照，从「魔鬼面具」fork 中剥离出的、**只保留 RT-DETR 必需代码**的干净基线。已删除所有无关扩展（DCN/mamba/cutlass 等 CUDA 扩展、数十种外部骨干、400+ 实验 yaml、SAR 数据集、教程文档），保留 r18/r34/r50 等 ResNet 变体所需的全部改动。

## 与官方的关系

| 内容 | 来源 | 说明 |
|---|---|---|
| 框架核心（engine/utils/data/models/trackers） | fork（= 官方 8.0.201 + r18 相关小改） | 保证与 `rtdetr-r18.pt` 权重完全兼容 |
| `nn/modules/` | fork | 仅比官方多 4 个类：`ConvNormLayer / BasicBlock / BottleNeck / Blocks`，以及 `RepC3` 的中间通道、`RTDETRDecoder` 的去噪嵌入等 r18 必需改动 |
| `nn/tasks.py` | **已重写** | 删除所有 zoo 导入，`parse_model` 替换为「官方逻辑 + r18 分支」的干净版本 |
| 模型配置 | fork 保留 7 个基线 yaml | r18/r34/r50/r50-m/r101/l/x |
| 权重 | fork 发布 | 6 个 `.pt`（见下） |

> 关键点：官方 U 版只有 `rtdetr-l`/`rtdetr-x`（HGNet 主干），**没有 r18**。r18 是 fork 用「官方模块 + `ConvNormLayer/BasicBlock/Blocks`」组合出来的 ResNet18 变体，所以本基线 = 官方框架 + 这 4 个类 + r18 配置与权重。

## 目录结构

```
uRTdetr/
├── ultralytics/            # 干净框架包（无 extra_modules / backbone zoo）
│   ├── cfg/models/rt-detr/ # 7 个基线 yaml
│   ├── nn/modules/         # block/conv/head/transformer（含 r18 模块）
│   ├── nn/tasks.py         # 已清理的模型解析逻辑
│   └── engine/ data/ utils/ models/ ...
├── weights/                # 6 个预训练权重
├── train.py  val.py  detect.py  export.py
├── get_FPS.py  get_model_erf.py  main_profile.py
├── get_all_yaml_param_and_flops.py  get_COCO_metrice.py
├── heatmap.py  plot_result.py  test_env.py
├── requirements.txt  setup.py  setup.cfg
└── README.md
```

## 权重清单

| 权重 | 大小 | 用途 |
|---|---|---|
| `weights/rtdetr-r18.pt` | 81M | **r18 基线**（fork 训练，COCO 80 类） |
| `weights/rtdetr-r34.pt` | 126M | r34 对比 / 教师 |
| `weights/rtdetr-r50.pt` | 172M | r50 对比 / 教师（第 4 章蒸馏可用） |
| `weights/rtdetr-r50-m.pt` | 147M | r50-m 对比 |
| `weights/rtdetr-l.pt` | 66M | 官方 l 权重 |
| `weights/rtdetr-x.pt` | 135M | 官方 x 权重 |

## 环境配置（Linux + CUDA 12.8 驱动）

```bash
conda create -n uRTdetr python=3.10 -y
conda activate uRTdetr

# torch 1.13.1 + cu117（与 fork 测试环境一致，驱动 570 向下兼容）
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cu117
pip install "numpy<2"

# 安装依赖（含 dill，加载 r18.pt 必需）
cd /path/to/uRTdetr
pip uninstall ultralytics -y
pip install -r requirements.txt

# 可选：需要 yolo CLI 时再执行
python setup.py develop
```

验证：
```bash
python -c "import ultralytics, torch; print(ultralytics.__version__, torch.__version__, torch.cuda.is_available())"
```

## 快速开始

```bash
# 1) 用 r18 权重跑一张图（烟雾测试）
python -c "from ultralytics import RTDETR; RTDETR('weights/rtdetr-r18.pt').predict('images/', save=True)"

# 2) 查看 r18 结构与参数量/FLOPs
python main_profile.py  # 或 python -c "from ultralytics import RTDETR; RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml').info()"

# 3) 训练（迁移到番茄 3 类时，直接指定 r18.pt，框架会自动丢弃不匹配的分类头）
python train.py --data 你的data.yaml --model weights/rtdetr-r18.pt --epochs 100 --imgsz 640

# 4) 导出（TensorRT，第 4 章用）
python export.py --weights weights/rtdetr-r18.pt --format engine --imgsz 640
```

## 关键注意

1. **`rtdetr-r18.pt` 是 COCO 80 类**，迁移到番茄（`immature/half/ripe` 3 类）时走 `.load()`/`train` 的 transfer 机制，勿手改 head。
2. **权重必须用 dill 加载**：本基线已在 `requirements.txt` 加入 `dill>=0.3.8`。
3. **r18 配置在 `ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml`**，其中 `nc: 80` 是 COCO 默认，训练番茄时由 `data.yaml` 的类别数覆盖。
4. 本基线**不含** DCNv3/mamba/cutlass 等扩展；后续做自己的改进（如 ADCFF/SFFM/CPA）时，在 `nn/modules/` 加类 + 在 `nn/tasks.py` 的 `parse_model` 加解析分支即可，逻辑已最简。
