# 第四章 · 结构化剪枝与知识蒸馏

[实验总表](summary_table.md) · [数据分析](数据分析.md) · [源码与复现](../../experiments_ch4/) · [共享配置](00_shared/ch4_run_config.json) · [五轮核验](00_shared/smoke_report.md)

以 [IA-SFFM 种子 0](../ch3/r18_iasffm_baseline_seed0/) 为代理教师。三组训练共用同一份 Taylor 学生和 tomato_clean_v2 划分，仅使用 train 和 val。五轮结果用于检查训练流程，测试集封存。

| 模块 | 实验目的 | 原始结果 | 实现 |
|---|---|---|---|
| 01 结构化剪枝 | 对比四档 LAMP 对齐，构建 Taylor 学生 | [工控机骨架](../../工控机交付/ch4_align_probe/) · [逐层剪枝清单](01_pruning/pruned_30_taylor.pruning.json) | [剪枝](../../experiments_ch4/pruner.py) |
| 02 普通微调 | 确定无蒸馏对照 | [验证曲线](02_finetune/results.csv) · [损失与显存](02_finetune/kd_losses.csv) | [训练](../../experiments_ch4/train_ch4.py) |
| 03 特征蒸馏 + D1 | 通过同一真实框匹配师生查询 | [验证曲线](03_distill_d1/results.csv) · [损失与梯度](03_distill_d1/kd_losses.csv) | [蒸馏](../../experiments_ch4/distill.py) |
| 04 特征蒸馏 + D2 | 保留 300 个教师查询，仅监督置信度最高的 100 个位置 | [验证曲线](04_distill_d2/results.csv) · [损失与梯度](04_distill_d2/kd_losses.csv) | [蒸馏](../../experiments_ch4/distill.py) |

各组 CSV 保留原始列名、精度和行序。按 02、03、04 顺序合并并仅保留一次表头，可恢复原始汇总文件。
