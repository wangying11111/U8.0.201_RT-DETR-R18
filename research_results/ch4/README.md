# 第四章 · 结构化剪枝与知识蒸馏

[实验总表](summary_table.md) · [数据分析](数据分析.md) · [方法与复现](../../experiments_ch4/README_CH4_4070TI.md)

本阶段使用 [IA-SFFM 种子 0](../ch3/r18_iasffm_baseline_seed0/) 验证压缩流程。检测器输入为 640×640，使用 tomato_clean_v2。训练和校验仅使用 train、val，测试集封存。

| 顺序 | 模块 | 实验问题与入口 |
|---|---|---|
| 01 | 结构化剪枝与通道对齐 | [四档 LAMP 骨架及未剪枝参照](../../工控机交付/ch4_align_probe/)用于检查同等计算量下降时的硬件速度差异。 |
