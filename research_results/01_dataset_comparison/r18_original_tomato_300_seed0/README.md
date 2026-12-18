# RT-DETR-R18：源 tomato 随机划分，300轮历史实验

本记录使用源随机划分（3200 / 400 / 400 张）。当前论文采用 `tomato_clean_v2`，训练 3105 张、验证 385 张、测试 347 张，另隔离 163 张。

基线 `U8.0.201_RT-DETR-R18`（代码提交 `e4cfdd0`），源数据集的原随机划分，300轮，batch 8，640输入，FP32，AdamW，seed 0。实际参数见 [args.yaml](args.yaml)。

**此数据划分已确认相邻帧及相同果串跨集，验证精度不能视为独立场景泛化结果。** 本实验作为历史记录，与 `tomato_clean` 场景聚类划分实验分开比较。两份数据集划分不同，不能据此直接归因模型差异。

- `results.csv` / `results.png`：逐轮结果与曲线；`best.pt` / `last.pt`：训练权重。
- CSV 按验证集 mAP50–95 的最高点推算 best 在第162轮，0.83896。训练后加载 best 的验证结果见 `best_validation_summary.txt`（各项四舍五入）。
- `val_coco_diagnosis_aggregate.json`：后续仅在原 val 上做的 COCO 汇总；固定阈值 P/R 与训练时框架指标口径不同。
- `dataset_split_audit_aggregate.json`：各划分数量及近重复候选统计，哈希候选不等于逐对人工确认泄露数量。
- 训练耗时日志为7.318小时；训练参数、权重来源和文件哈希见 `provenance.json`。

未上传原图、原始标注、测试集预测或逐图诊断数据。数据集 YAML 哈希不等同于数据内容快照。
