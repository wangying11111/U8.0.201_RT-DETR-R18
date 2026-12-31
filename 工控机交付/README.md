# 工控机交付

此目录顶层保留第一阶段旧随机划分 RT-DETR-R18 的静态 ONNX、剪枝权重与验收记录（已在占美工控机完成 TensorRT `8.6.1.6` 与 ONNXRuntime `1.19.2` 基准测速）。v1 的 Ward 200 轮实验和当前 v2 基线另行归档；旧数据划分存在场景重叠，不能视作独立场景泛化评价。

- 第一阶段基线说明：[交付说明](交付说明.md)（两份顶层 ONNX 均为 batch 1、640×640、FP32、opset 17；剪枝后未微调）
- 第四章通道对齐探针（已完成真机测速，锁定 `tiered_16_32`）：[ch4_align_probe/](ch4_align_probe/README.md) · [真机测速报告](../research_results/ch4/01_pruning/ipc_align_probe_report.md)

本目录只含模型和记录，不含原始数据集或测试集。
