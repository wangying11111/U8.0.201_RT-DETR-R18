# 第四章 · RT-DETR-R18 结构化剪枝与知识蒸馏

[基线与安装](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/main) · [第三章](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3) · [第四章](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch4) · [工控机交付](工控机交付/README.md)

| 模块 | 实现 | 结果 |
|---|---|---|
| 通道剪枝与对齐 | [pruner.py](experiments_ch4/pruner.py) | [Taylor 清单](research_results/ch4/01_pruning/) · [工控机骨架](工控机交付/ch4_align_probe/) · [真机测速报告](research_results/ch4/01_pruning/ipc_align_probe_report.md) |
| 普通微调 | [train_ch4.py](experiments_ch4/train_ch4.py) | [无蒸馏对照](research_results/ch4/02_finetune/) |
| 特征与响应蒸馏 | [distill.py](experiments_ch4/distill.py) | [D1 匹配](research_results/ch4/03_distill_d1/) · [D2 查询注入](research_results/ch4/04_distill_d2/) |
| 数值与导出检查 | [verify_ch4.py](experiments_ch4/verify_ch4.py) | [共享配置与核验](research_results/ch4/00_shared/) |

[方法与复现](experiments_ch4/) · [第四章目录](research_results/ch4/) · [实验总表](research_results/ch4/summary_table.md) · [数据分析](research_results/ch4/数据分析.md)

已完成占美工控机四档通道对齐探针真机测速并锁定 `tiered_16_32`（详见[真机测速报告](research_results/ch4/01_pruning/ipc_align_probe_report.md)）；五轮短程实验用于验证流程与梯度量级。第三章的最新代码和结论请查阅[第三章技术手册](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3/experiments_ch3)与[实验结果](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3/research_results/ch3)。

[基线差异](BASELINE_CHANGES.md) · [原始清单](BASELINE_MANIFEST.json) · [许可](LICENSE)
