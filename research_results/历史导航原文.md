# 论文实验导航

**[第三章消融索引 → 按编号找模型、配置、曲线和权重](ch3/README.md)**

本轮执行顺序为 A1 → A3 → B1 → B2 → A2。先查 [五组对照分析](ch3/第一阶段五组消融分析.md)，再看[全量指标表](ch3/summary_table.md)。训练中的轮次只在训练机显示。

## 论文主对照

下列结果来自 tomato_clean_v2 的同一验证集。使用各自的最佳权重，由 pycocotools 统一计算。这里只列验证结果，最终测试集仍封存。

|用途|模型|AP50|AP50–95|结果|
|---|---|---:|---:|---|
|第三章唯一基线|[RT-DETR-R18](r18_tomato_clean_v2_e150_p40_seed0/)|83.43%|71.02%|[诊断](r18_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) · [曲线](r18_tomato_clean_v2_e150_p40_seed0/results.png)|
|跨模型对照|[YOLOv8m](yolov8m_tomato_clean_v2_e150_p40_seed0/)|86.54%|72.76%|[诊断](yolov8m_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) · [曲线](yolov8m_tomato_clean_v2_e150_p40_seed0/results.png)|
|跨模型对照|[YOLOv10m](yolov10m_tomato_clean_v2_e150_p40_seed0/)|85.31%|71.66%|[诊断](yolov10m_tomato_clean_v2_e150_p40_seed0/验证集诊断.md) · [曲线](yolov10m_tomato_clean_v2_e150_p40_seed0/results.png)|

[数据来源与划分](r18_tomato_clean_v2_e150_p40_seed0/番茄数据集来源与场景划分说明.md) · [基线参数选择](r18_tomato_clean_v2_e150_p40_seed0/基线轮数与参数选择.md) · [训练配方](../configs/train-r18-v2-e150-p40.yaml)

## 参数选择与历史记录

这些实验用于追溯训练方案和数据集的变更。旧划分的精度不参加第三章排名。

|问题|相关记录|
|---|---|
|为什么选 150 轮|[100 轮](r18_tomato_clean_v2_e100_p40_seed0/) · [150 轮](r18_tomato_clean_v2_e150_p40_seed0/) · [200 轮](r18_tomato_clean_v2_e200_p40_seed0/)|
|换种子或加强正则化有何影响|[seed 1](r18_tomato_clean_v2_e150_p40_seed1/) · [抗过拟合配方](r18_tomato_clean_v2_regularized_e150_p40_seed0/) · [五组参数与曲线](r18_tomato_clean_v2_regularized_e150_p40_seed0/R18五组训练对比.md)|
|验证损失和误报如何解释|[损失波动与背景误报核查](验证损失波动与背景误报核查.md)|
|更换数据划分前跑过什么|[原随机划分 300 轮](r18_original_tomato_300_seed0/) · [旧 Ward v1 200 轮](r18_tomato_clean_ward_200_seed0/)|

[返回仓库首页](../README.md) · [工控机交付](../工控机交付/README.md)
