# 第三章：复杂光照与连续成熟阶段的番茄检测算法实验

<!-- coms-risk -->
[全图采摘评估](COMS-Risk.md)　native_conf 在 0/3 个种子达到 97% 目标，成熟果召回为 65.73 ± 3.31%。native_ripe_all 在 0/3 个种子达到 97% 目标，成熟果召回为 65.88 ± 3.44%。calibrated_main_risk 在 0/3 个种子达到 97% 目标，成熟果召回为 49.94 ± 2.34%。calibrated_own_risk 在 0/3 个种子达到 97% 目标，成熟果召回为 49.94 ± 2.34%。尚无充分证据将原生决策替换为 COMS-Risk。仅为图像级视觉决策模拟，未测机械臂实际采摘成功率。
<!-- /coms-risk -->

<!-- ch3-final -->
[收官复核](双口径全量复评总表.md)　已完成 5/5 组。v3 未通过，停止结构搜索，保留 IA-SFFM。 低高频交互量 A/B 为 +0.947/+0.781 个百分点。单种子不证明统计显著性。
<!-- /ch3-final -->

<!-- night -->
[DySample 多种子复核](双口径全量复评总表.md)　阶段 1 未通过，执行分支 B。DySample 未在两个口径同时满足均值领先且至少两次胜出，建议保留 IA-SFFM。 A 相对 IA 的配对 AP 差值为 -0.442 ± 0.677 个百分点，逐种子为 +0.339、-0.805、-0.859。 B 相对 IA 的配对 AP 差值为 -0.276 ± 0.296 个百分点，逐种子为 +0.049、-0.347、-0.530。 IA 三种子平均 AURC 最低的是 frozen_coms_mlp（0.0132），原始归一化分数为 0.0146。该方法相对原始分数的 NLL、成熟果纯度和成熟果召回变化依次为 +0.0838、-0.0113、+0.0276。现有证据不足以直接用离线 COMS 替换原决策，优先保留原检测器。 此离线决策结论仅针对已评的 IA，不能外推到 DySample。测试集仍封存。
<!-- /night -->

<!-- offline -->
[3.3 离线 COMS 与选择性采摘](离线COMS选择性采摘评估.md) · [完整指标](离线COMS选择性采摘评估.json)　IA 三种子平均 AURC 最低的是 frozen_coms_mlp（0.0132），原始归一化分数为 0.0146。该方法相对原始分数的 NLL、成熟果纯度和成熟果召回变化依次为 +0.0838、-0.0113、+0.0276。现有证据不足以直接用离线 COMS 替换原决策，优先保留原检测器。
<!-- /offline -->

<!-- o2m-review -->
[四行消融与配对结果](双口径全量复评总表.md)　阶段 1 未过线，停止阶段 2。建议锁定 IA-SFFM，离线 COMS 另行验证。
<!-- /o2m-review -->

**[双口径全量复评总表](双口径全量复评总表.md)** · [41 组未舍入指标与核查记录](双口径全量复评.json) · 本次只复评已有权重，历史训练表保持原值。

本目录归档第三章全部基于 `U8.0.201_RT-DETR-R18` 的消融与改进实验（统一使用 `tomato_clean_v2` 验证集、锁定 150 轮配方、`seed=0` 初筛，标注 seed 1/2 的行用于复核，严格 `524/533` 预训练权重迁移；`test` 集封存）。

> 核心分析入口：**[跨专题总决选（数据分析.md）](数据分析.md)** · **[全量验证底表（summary_table.md）](summary_table.md)** · **[原生 R18 基线原始目录](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/)** · **[返回总目录](../README.md)**

---

## 一、三大专题分析直达（每篇包含：改进说明 + 统一对比表 + 决策）

| 专题 | 文件入口 | 涵盖内容（共 43 组已归档） | 核心结论一句话 |
|---|---|---|---|
| **01 模型改进** | [01_模型改进.md](专题分析/01_模型改进.md) | 17 组单结构改动（频空光照校准、上下采样、注意力、P4 多尺度） | 三种子 AP50–95 均值为 R18 70.59%、IA-SFFM 71.22%。配对变化 +0.63 ± 0.24 个百分点，3/3 个种子提升，范围 +0.43 至 +0.89。三次重复仅用于判断稳定性，不能证明统计显著或把差异归因于单一机制。 |
| **02 辅助监督与损失机制** | [02_辅助监督与损失机制.md](专题分析/02_辅助监督与损失机制.md) | 10 组监督与损失改动（O2M、MAL、Inner-MPDIoU、WIoU-v3、序数排序、COMS） | 放弃改框损失与成对排序；新方案 **`COMS`**（514 参数累积概率有序辅助监督）单测将中目标 `half AP` 拉升 `+1.77%` 且低熵筛选达 `97.64%` 准确率。 |
| **03 模块组合** | [03_模块组合.md](专题分析/03_模块组合.md) | 16 组双/三模块叠加实验 | IA-SFFM + COMS 低于 IA-SFFM，IA-SFFM + FR-CRR 相对 IA-SFFM 变化 -0.92 个百分点。 |

---

## 二、全部 43 组原始实验顺序目录与改进说明

### 分组 1：单结构模型改进（17 组，详见 [01_模型改进.md](专题分析/01_模型改进.md)）

| 序号 | 原始实验目录（点击直跳） | 变体名 | 改动位置与核心说明 |
|---|---|---|---|
| 1 | [r18_iasffm_baseline_seed0](r18_iasffm_baseline_seed0/) | `iasffm` | 第 20 层（`P3`）插入 **IA-SFFM**：Haar 小波低频仿射去色偏 + 高频双向保边抑噪（`+33.6K` 参数） |
| 2 | [r18_iasffm_magnitude_baseline_seed0](r18_iasffm_magnitude_baseline_seed0/) | `iasffm_magnitude` | `IA-SFFM` 内部消融：高频通道描述改用绝对值均值（保留符号重构） |
| 3 | [r18_dysample_baseline_seed0](r18_dysample_baseline_seed0/) | `dysample` | 第 11、16 层 Top-Down 上采样替换为轻量点采样 **DySample** |
| 4 | [r18_ema_baseline_seed0](r18_ema_baseline_seed0/) | `ema` | Bottom-Up 两次下采样后插入 **EMA** 多尺度跨空间注意力 |
| 5 | [r18_cgd_baseline_seed0](r18_cgd_baseline_seed0/) | `cgd` | 第 20、23 层 Bottom-Up 下采样替换为对比度引导残差下采样 **CGD** |
| 6 | [r18_hilo_aifi_baseline_seed0](r18_hilo_aifi_baseline_seed0/) | `hilo_aifi` | 第 9 层编码器 `AIFI` 替换为高低频解耦注意力 **HiLo-AIFI**（0 增参无损迁移） |
| 7 | [r18_p4_msc_baseline_seed0](r18_p4_msc_baseline_seed0/) | `p4_msc` | `F4 (40×40)` 后插入多尺度条带上下文模块 **P4-MSC**（专攻中目标） |
| 8 | [r18_p4_cgf_baseline_seed0](r18_p4_cgf_baseline_seed0/) | `p4_cgf` | 替换 `F4` 入口 `Concat` 为跨尺度门控融合 **P4-CGF** |
| 9 | [r18_iasffm_baseline_seed1](r18_iasffm_baseline_seed1/) | `iasffm (seed1)` | 仅更换随机种子，与同种子原生 R18 配对 |
| 10 | [r18_iasffm_baseline_seed2](r18_iasffm_baseline_seed2/) | `iasffm (seed2)` | 仅更换随机种子，与同种子原生 R18 配对 |
| 11 | [r18_fr_crr_baseline_seed0](r18_fr_crr_baseline_seed0/) | `fr_crr` | Decoder 末层在 P3 采样中心与环带，残差只送分类头 |
| 12 | [r18_dysample_baseline_seed1](r18_dysample_baseline_seed1/) | dysample (seed1) | 动态点上采样的配对复核 |
| 13 | [r18_dysample_baseline_seed2](r18_dysample_baseline_seed2/) | dysample (seed2) | 动态点上采样的配对复核 |
| 14 | [r18_iasffm_no_hf_baseline_seed0](r18_iasffm_no_hf_baseline_seed0/) | iasffm_no_hf | 仅低频校准，高频原样重构 |
| 15 | [r18_iasffm_no_lf_baseline_seed0](r18_iasffm_no_lf_baseline_seed0/) | iasffm_no_lf | 仅高频调制，原始低频提供空间引导 |
| 16 | [r18_iasffm_std_baseline_seed0](r18_iasffm_std_baseline_seed0/) | iasffm_std | 总体标准差替代 MAD |
| 17 | [r18_iasffm_no_res_baseline_seed0](r18_iasffm_no_res_baseline_seed0/) | iasffm_no_res | 直接输出重构特征，取消残差缩放 |

### 分组 2：辅助监督与损失机制（10 组，详见 [02_辅助监督与损失机制.md](专题分析/02_辅助监督与损失机制.md)）

| 序号 | 原始实验目录（点击直跳） | 变体名 | 改动机制与核心说明（均零推理/ONNX 开销） |
|---|---|---|---|
| 18 | [r18_o2m_t_baseline_seed0](r18_o2m_t_baseline_seed0/) | `o2m_t` | **RT-DETRv3 O2M-T 独立选框头**：训练期增 450 辅助查询、`k=4` 一对多密集监督 |
| 19 | [r18_o2m_t_shared_baseline_seed0](r18_o2m_t_shared_baseline_seed0/) | `o2m_t_shared` | **O2M 共享选框头对照**：主辅分支共用编码器选框打分与回归头 |
| 20 | [r18_o2m_anneal_baseline_seed0](r18_o2m_anneal_baseline_seed0/) | `o2m_anneal` | **退火版 O2M 独立头**：`nq=300, k=2`，权重前 60% 轮次由 `0.5 → 0.0` 余弦关闭 |
| 21 | [r18_mal_baseline_seed0](r18_mal_baseline_seed0/) | `mal` | **DEIM MAL**：替换 VFL 分类损失为可匹配感知软目标分类损失（`gamma=1.5`） |
| 22 | [r18_mal_inner_mpdiou_baseline_seed0](r18_mal_inner_mpdiou_baseline_seed0/) | `mal_inner_mpdiou` | **MAL + Inner-MPDIoU (`ratio=0.8`)**：在 MAL 基础上替换 GIoU 框回归损失 |
| 23 | [r18_wiou_v3_baseline_seed0](r18_wiou_v3_baseline_seed0/) | `wiou_v3` | **WIoU-v3**：保留 VFL，替换 GIoU 为动态非单调聚焦框回归损失 |
| 24 | [r18_ordinal_batch_baseline_seed0](r18_ordinal_batch_baseline_seed0/) | `ordinal_batch` | **B1 批内相邻成熟度排序**：在同批次内随机配对相邻成熟度正样本施加排序约束 |
| 25 | [r18_ordinal_image_baseline_seed0](r18_ordinal_image_baseline_seed0/) | `ordinal_image` | **B2 同图相邻成熟度排序**：仅在同一张图内配对相邻成熟度正样本（与 B1 同配对预算） |
| 26 | **[r18_coms_baseline_seed0](r18_coms_baseline_seed0/)** | **`coms`** | **创新三 COMS**：514 参数独立累积概率有序辅助头（$p_1=\sigma(z_1),\,p_2=p_1\sigma(z_2)$，`w=0.1`），单果独立监督 |
| 27 | [r18_o2m_anneal_v2_baseline_seed0](r18_o2m_anneal_v2_baseline_seed0/) | `o2m_anneal_v2 · seed0` | 独立辅助头 300 查询，k=2，前 20% 轮次权重从 0.4 余弦退火至 0 |

### 分组 3：模块组合与交互验证（16 组，详见 [03_模块组合.md](专题分析/03_模块组合.md)）

| 序号 | 原始实验目录（点击直跳） | 变体名 | 组合内容说明 |
|---|---|---|---|
| 28 | [r18_adcff_baseline_seed0](r18_adcff_baseline_seed0/) | `adcff` | `DySample` + `EMA`（ADCFF v1） |
| 29 | [r18_adcff_v2_baseline_seed0](r18_adcff_v2_baseline_seed0/) | `adcff_v2` | `DySample` + `CGD`（ADCFF v2） |
| 30 | [r18_adcff_iasffm_baseline_seed0](r18_adcff_iasffm_baseline_seed0/) | `adcff_iasffm` | `DySample` + `EMA` + `IA-SFFM`（早期三模块完整体） |
| 31 | [r18_iasffm_dysample_baseline_seed0](r18_iasffm_dysample_baseline_seed0/) | `iasffm_dysample` | `IA-SFFM` + `DySample`（A1） |
| 32 | [r18_iasffm_o2m_t_baseline_seed0](r18_iasffm_o2m_t_baseline_seed0/) | `iasffm_o2m_t` | `IA-SFFM` + `O2M 独立头`（A2） |
| 33 | [r18_iasffm_p4_msc_baseline_seed0](r18_iasffm_p4_msc_baseline_seed0/) | `iasffm_p4_msc` | `IA-SFFM (P3)` + `P4-MSC (P4)` |
| 34 | [r18_iasffm_p4_cgf_baseline_seed0](r18_iasffm_p4_cgf_baseline_seed0/) | `iasffm_p4_cgf` | `IA-SFFM (P3)` + `P4-CGF (F4)` |
| 35 | [r18_iasffm_coms_baseline_seed0](r18_iasffm_coms_baseline_seed0/) | `iasffm_coms` | IA-SFFM + COMS（权重 0.1） |
| 36 | [r18_iasffm_fr_crr_baseline_seed0](r18_iasffm_fr_crr_baseline_seed0/) | `iasffm_fr_crr` | IA-SFFM + FR-CRR |
| 37 | [r18_iasffm_coms_v2_baseline_seed0](r18_iasffm_coms_v2_baseline_seed0/) | `iasffm_coms_v2` | IA-SFFM + 条件成熟度监督 COMS-v2 |
| 38 | [r18_iasffm_p4_msc_v2_baseline_seed0](r18_iasffm_p4_msc_v2_baseline_seed0/) | `iasffm_p4_msc_v2` | IA-SFFM + P4-MSC-v2 独立旁路 |
| 39 | [r18_iasffm_img800_seed0](r18_iasffm_img800_seed0/) | `iasffm_img800` | IA-SFFM，训练与验证均使用 800×800 |
| 40 | [r18_iasffm_o2m_anneal_v2_baseline_seed0](r18_iasffm_o2m_anneal_v2_baseline_seed0/) | `iasffm_o2m_anneal_v2` | IA-SFFM + O2M-Anneal-v2 |
| 41 | [r18_iasffm_o2m_anneal_v2_baseline_seed1](r18_iasffm_o2m_anneal_v2_baseline_seed1/) | `iasffm_o2m_anneal_v2 · seed1` | IA-SFFM + 短程 O2M 辅助监督 |
| 42 | [r18_iasffm_o2m_anneal_v2_baseline_seed2](r18_iasffm_o2m_anneal_v2_baseline_seed2/) | `iasffm_o2m_anneal_v2 · seed2` | IA-SFFM + 短程 O2M 辅助监督 |
| 43 | [r18_iasffm_o2m_v3_baseline_seed0](r18_iasffm_o2m_v3_baseline_seed0/) | iasffm_o2m_v3 | IA + 尺度感知 O2M-v3，前 30 轮 0.4→0 |
