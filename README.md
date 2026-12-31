# 第三章 · 复杂光照下番茄成熟度检测与可靠采摘决策

[基线与安装](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/main) · [第三章](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3) · [第四章](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch4) · [工控机交付](工控机交付/README.md)

| 需要查看的内容 | 入口 |
|---|---|
| IA-SFFM 结构、辅助监督、COMS-Risk 流程与复现命令 | [技术手册](experiments_ch3/) |
| 原始实验、专题分析和模型权重 | [第三章归档](research_results/ch3/) |
| 检测结果与多种子消融 | [双口径复评](research_results/ch3/双口径全量复评总表.md) |
| 冻结模型的全图误采和漏采 | [采摘评估](research_results/ch3/COMS-Risk.md) |
| 数据集与训练参数 | [实验总览](research_results/) |

冻结验证集上，IA-SFFM 将 R18 三种子平均单框 AP 从 70.59% 提高至 71.22%。加入 O2M-v2 后为 71.19%。检测精度与采摘纯度分别评价。测试集保持封存。

[基线差异](BASELINE_CHANGES.md) · [原始清单](BASELINE_MANIFEST.json) · [许可](LICENSE)
