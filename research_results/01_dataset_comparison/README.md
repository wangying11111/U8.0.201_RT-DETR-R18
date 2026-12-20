# 01 数据集划分演进与跨模型基准对比

本目录归档数据集防泄露重构前后的历史基线记录，以及在同一 `tomato_clean_v2` 验证集上与主流检测器（`YOLOv8m`、`YOLOv10m`）的跨模型对照。

> 完整数据对比表、误报/波动核查与最终选型结论见：[数据分析.md](数据分析.md) · [返回总目录](../README.md)

---

## 一、本目录实验顺序列表与说明

| 序号 | 实验目录（点击直跳） | 数据集划分 | 模型与训练设置 | 改动与研究目的 | 核心记录 |
|---|---|---|---|---|---|
| 1 | [r18_original_tomato_300_seed0](r18_original_tomato_300_seed0/) | 源随机划分（3200 / 400 / 400） | RT-DETR-R18，300 轮，seed 0 | **历史起跑线**：源数据集原始随机划分；已证实存在相邻帧与同果串跨集泄露，仅作划分演进追溯，不参与第三章排名。 | [说明](r18_original_tomato_300_seed0/README.md) |
| 2 | [r18_tomato_clean_ward_200_seed0](r18_tomato_clean_ward_200_seed0/) | `tomato_clean` v1（Ward 聚类：3203 / 321 / 347，隔离 129） | RT-DETR-R18，200 轮，seed 0 | **首版防泄露划分**：按场景聚类隔离近重复帧，消除随机划分带来的虚高验证精度。 | [说明](r18_tomato_clean_ward_200_seed0/README.md) · [数据集说明](r18_tomato_clean_ward_200_seed0/数据集说明.md) · [验证集诊断](r18_tomato_clean_ward_200_seed0/验证集诊断.md) |
| 3 | [r18_tomato_clean_v2_e150_p40_seed0](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/) | `tomato_clean_v2`（3105 / 385 / 347，隔离 163） | RT-DETR-R18，150 轮，patience 40，seed 0 | **最终锁定论文基线**（原始目录归在 `02_training_parameters/`）：零跨集哈希泄露，均衡覆盖 4 种光照与 3 级成熟度。 | [划分说明](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/番茄数据集来源与场景划分说明.md) · [验证集诊断](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) |
| 4 | [yolov8m_tomato_clean_v2_e150_p40_seed0](yolov8m_tomato_clean_v2_e150_p40_seed0/) | `tomato_clean_v2` | YOLOv8m（NMS，一对多），150 轮，patience 40，seed 0 | **跨架构外部对照 1**：参数量相仿的经典单阶段 NMS 检测器，检验 R18 基线的相对强弱与短板定位。 | [验证集诊断](yolov8m_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) · [上传约定](yolov8m_tomato_clean_v2_e150_p40_seed0/论文实验记录与上传约定.md) |
| 5 | [yolov10m_tomato_clean_v2_e150_p40_seed0](yolov10m_tomato_clean_v2_e150_p40_seed0/) | `tomato_clean_v2` | YOLOv10m（NMS-Free，一对一），150 轮，patience 40，seed 0 | **跨架构外部对照 2**：同属端到端无 NMS 范式的最新 YOLO 检测器，用于同范式横向对照。 | [验证集诊断](yolov10m_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) |
