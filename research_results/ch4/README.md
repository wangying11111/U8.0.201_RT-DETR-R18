# 第四章 · 结构化剪枝与知识蒸馏

[实验总表](summary_table.md) · [数据分析](数据分析.md) · [工控机对齐探针报告](01_pruning/ipc_align_probe_report.md) · [源码与复现](../../experiments_ch4/) · [共享配置](00_shared/ch4_run_config.json) · [五轮核验](00_shared/smoke_report.md)

已完成占美工控机四档通道对齐真机测速，**主对齐档位锁定为 `tiered_16_32`**（详见[探针报告](01_pruning/ipc_align_probe_report.md)）。前期验证以 [IA-SFFM 种子 0](../ch3/r18_iasffm_baseline_seed0/) 为代理教师，仅使用 train 和 val，测试集封存；第三章正式教师现已锁定为 `r18_iasffm_o2m_anneal_v2_baseline_seed0`。

| 模块 | 实验目的 | 原始结果 | 实现 |
|---|---|---|---|
| 01 结构化剪枝 | 对比四档 LAMP 对齐（已完成工控机 GPU/CPU 实测），构建 Taylor 学生 | [工控机骨架](../../工控机交付/ch4_align_probe/) · [真机测速报告](01_pruning/ipc_align_probe_report.md) · [GPU CSV](01_pruning/ipc_align_probe_gpu.csv) · [CPU CSV](01_pruning/ipc_align_probe_cpu.csv) · [Taylor 清单](01_pruning/pruned_30_taylor.pruning.json) | [剪枝](../../experiments_ch4/pruner.py) |
| 02 普通微调 | 确定无蒸馏对照 | [验证曲线](02_finetune/results.csv) · [损失与显存](02_finetune/kd_losses.csv) | [训练](../../experiments_ch4/train_ch4.py) |
| 03 特征蒸馏 + D1 | 通过同一真实框匹配师生查询 | [验证曲线](03_distill_d1/results.csv) · [损失与梯度](03_distill_d1/kd_losses.csv) | [蒸馏](../../experiments_ch4/distill.py) |
| 04 特征蒸馏 + D2 | 保留 300 个教师查询，仅监督置信度最高的 100 个位置 | [验证曲线](04_distill_d2/results.csv) · [损失与梯度](04_distill_d2/kd_losses.csv) | [蒸馏](../../experiments_ch4/distill.py) |

各组 CSV 保留原始列名、精度和行序。按 02、03、04 顺序合并并仅保留一次表头，可恢复原始汇总文件。

[S1 五轮校准](00_shared/DECISION_LOG.md) · 权重（特征、响应）{'feat_d1': [3.0, 0.75], 'feat_d2': [3.0, 1.0]}。通过，进入 30% 对齐准则对照。
