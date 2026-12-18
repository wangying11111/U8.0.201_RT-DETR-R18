# 数据集与模型对比

原始 tomato 的 300 轮记录和 Ward v1 的 200 轮记录用于追溯划分历史。训练预算与评估样本同时变化，跨划分差值无法单独量化去泄露收益。[划分说明](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/番茄数据集来源与场景划分说明.md)

|tomato_clean_v2 验证集|AP50|AP50–95|
|---|---:|---:|
|[R18](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/)|83.43%|71.02%|
|[YOLOv8m](yolov8m_tomato_clean_v2_e150_p40_seed0/)|86.54%|72.76%|
|[YOLOv10m](yolov10m_tomato_clean_v2_e150_p40_seed0/)|85.31%|71.66%|

- [r18_original_tomato_300_seed0](r18_original_tomato_300_seed0/)
- [r18_tomato_clean_ward_200_seed0](r18_tomato_clean_ward_200_seed0/)
- [yolov10m_tomato_clean_v2_e150_p40_seed0](yolov10m_tomato_clean_v2_e150_p40_seed0/)
- [yolov8m_tomato_clean_v2_e150_p40_seed0](yolov8m_tomato_clean_v2_e150_p40_seed0/)
- [验证损失波动与背景误报核查.md](验证损失波动与背景误报核查.md)
