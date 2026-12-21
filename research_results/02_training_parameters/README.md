# 02 基线参数、多种子基准与输入/学习率排查

本目录归档在锁定 `tomato_clean_v2` 后，针对原生 `RT-DETR-R18` 及核心单模块 `IA-SFFM` 所做的全部超参数、随机种子、颜色/几何输入及学习率排查实验。

> 完整数据对比表、客观对比与配方锁定原因见：[数据分析.md](数据分析.md) · [返回总目录](../README.md)

---

## 一、轮数、种子与抗过拟合正则化实验

| 序号 | 实验目录（点击直跳） | 关键参数变化（对照锁定基线） | 实验目的 | 核心记录 |
|---|---|---|---|---|
| 1 | [r18_tomato_clean_v2_e100_p40_seed0](r18_tomato_clean_v2_e100_p40_seed0/) | `epochs=100`（线性 LR 缩短） | 验证 100 轮预算是否充分 | [验证集诊断](r18_tomato_clean_v2_e100_p40_seed0/验证集诊断.md) |
| 2 | **[r18_tomato_clean_v2_e150_p40_seed0](r18_tomato_clean_v2_e150_p40_seed0/)** | **`epochs=150, patience=40, seed=0`（锁定基准）** | **第三章主基线（seed 0）** | [轮数选择](r18_tomato_clean_v2_e150_p40_seed0/基线轮数与参数选择.md) · [划分说明](r18_tomato_clean_v2_e150_p40_seed0/番茄数据集来源与场景划分说明.md) · [验证集诊断](r18_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) |
| 3 | [r18_tomato_clean_v2_e200_p40_seed0](r18_tomato_clean_v2_e200_p40_seed0/) | `epochs=200`（线性 LR 拉长） | 验证更长预算能否继续涨点 | [验证集诊断](r18_tomato_clean_v2_e200_p40_seed0/验证集诊断.md) |
| 4 | [r18_tomato_clean_v2_e150_p40_seed1](r18_tomato_clean_v2_e150_p40_seed1/) | `seed=1`（其余同锁定基线） | 评估随机种子波动（3 种子基准第 2 组） | [验证集诊断](r18_tomato_clean_v2_e150_p40_seed1/验证集诊断.md) |
| 5 | [r18_tomato_clean_v2_regularized_e150_p40_seed0](r18_tomato_clean_v2_regularized_e150_p40_seed0/) | `cos_lr=True, wd=1e-3, hsv_h=0.005, hsv_s=0.3, mosaic=0.5, close_mosaic=15` | 测试综合抗过拟合正则化组合能否改善后期分类回升 | [五组对比](r18_tomato_clean_v2_regularized_e150_p40_seed0/R18五组训练对比.md) · [验证集诊断](r18_tomato_clean_v2_regularized_e150_p40_seed0/验证集诊断.md) |

---

## 二、原生 R18 多种子补全与输入增强排查（`baseline_study/`）

| 序号 | 实验目录（点击直跳） | 关键参数变化 | 实验目的 | 核心记录 |
|---|---|---|---|---|
| 6 | [r18_baseline_seed2_seed2](baseline_study/r18_baseline_seed2_seed2/) | `seed=2`（其余同锁定基线） | 与 seed 0 / seed 1 构成完整 **3 种子基准均值** | [验证集诊断](baseline_study/r18_baseline_seed2_seed2/验证集诊断.md) · [输入预检](baseline_study/预检.md) |
| 7 | [r18_baseline_hsv_mild_seed0](baseline_study/r18_baseline_hsv_mild_seed0/) | `hsv_h=0.005, hsv_s=0.2, hsv_v=0.3` | 检验轻度减弱色相/饱和度扰动的影响 | [验证集诊断](baseline_study/r18_baseline_hsv_mild_seed0/验证集诊断.md) |
| 8 | [r18_baseline_hsv_zero_seed0](baseline_study/r18_baseline_hsv_zero_seed0/) | `hsv_h=0.0, hsv_s=0.0, hsv_v=0.3` | 检验完全关闭色相/饱和度抖动、仅保留亮度扰动的影响 | [验证集诊断](baseline_study/r18_baseline_hsv_zero_seed0/验证集诊断.md) |
| 9 | [r18_baseline_letterbox_seed0](baseline_study/r18_baseline_letterbox_seed0/) | 启用 `--letterbox` 替代默认 Stretch | 检验消除 16:9→1:1 几何形变（代价为 44% 填充灰边）的收益 | [验证集诊断](baseline_study/r18_baseline_letterbox_seed0/验证集诊断.md) |

---

## 三、`IA-SFFM` 学习率与退火策略专项排查（`lr_study/`）

| 序号 | 实验目录（点击直跳） | 关键参数变化（均固定 `IA-SFFM`, `seed=0`） | 实验目的 | 核心记录 |
|---|---|---|---|---|
| 10 | [r18_iasffm_lr1_seed0](lr_study/r18_iasffm_lr1_seed0/) | 主干 `1e-5` / 其余 `1e-4`（差分 LR），线性 150 轮 | 验证降低 ResNet-18 主干学习率能否缓解分类过拟合 | [验证集诊断](lr_study/r18_iasffm_lr1_seed0/验证集诊断.md) |
| 11 | [r18_iasffm_lr2_seed0](lr_study/r18_iasffm_lr2_seed0/) | 全网 `5e-5`（减半），线性 150 轮 | 验证全局降学习率能否减缓早早过拟合 | [验证集诊断](lr_study/r18_iasffm_lr2_seed0/验证集诊断.md) |
| 12 | [r18_iasffm_lr3_seed0](lr_study/r18_iasffm_lr3_seed0/) | 全网 `1e-4`，余弦退火 80 轮（`patience=80`） | 验证短周期余弦退火对收尾与高 IoU 定位的作用 | [验证集诊断](lr_study/r18_iasffm_lr3_seed0/验证集诊断.md) |
| 13 | [r18_iasffm_lr4_seed0](lr_study/r18_iasffm_lr4_seed0/) | 全网 `7.5e-5`（温和降幅），线性 150 轮 | 前三组均未达标后的追加验证 | [验证集诊断](lr_study/r18_iasffm_lr4_seed0/验证集诊断.md) |

## 四、数据加载顺序复核（20 轮短程）

| 序号 | 实验目录 | 改动 | 目的 | 记录 |
|---|---|---|---|---|
| 14 | [r18_p1a_seed1](r18_p1a_seed1/) | 仅换训练采样顺序，保留原 worker 种子 | 前20轮低谷诊断 | [逐轮记录](r18_p1a_seed1/results.csv) |
| 15 | [r18_p1b_seed1](r18_p1b_seed1/) | 沿用 A 的采样顺序，同时更换 worker 种子 | 前20轮低谷诊断 | [逐轮记录](r18_p1b_seed1/results.csv) |
