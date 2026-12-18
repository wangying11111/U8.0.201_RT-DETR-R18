# 第三章 · RT-DETR-R18 消融实验索引

已列入计划的 17 组消融中，**17 组验证结果、17 份最佳权重**已归档。训练中的指标不参与排名。

[① R18 唯一基线 · 71.02%](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/) · [YOLO 对照与历史实验](../README.md) · [完整指标表](summary_table.md) · [同召回误报](同召回误报复核.md)

评估使用 tomato_clean_v2 验证集的 385 张图、3,582 个标注框。AP50–95 由 best.pt 按 COCOeval 复评。变化以百分点计，使用未舍入的 AP 计算。所有组均为 seed=0，测试集封存。

**本轮顺序为 A1 → A3 → B1 → B2 → A2。** 编号代表方案。B1、B2 都从原生 R18 出发。A2 在 IA-SFFM 上增加训练期独立辅助分支，没有 DySample。

## 本轮五组 · 按执行顺序

[查看这组的对照分析](第一阶段五组消融分析.md)

|实验与归档|训练参数 `--variant`|主要改动|直接对照|最佳轮 / 停止轮|AP50–95|较①变化|查看文件|
|---|---|---|---|---:|---:|---:|---|
|[A1 IA-SFFM + DySample](r18_iasffm_dysample_baseline_seed0/)|`iasffm_dysample`|只替换两处上采样，保留原下采样|②、③|32 / 72|70.14%|-0.89|[诊断](r18_iasffm_dysample_baseline_seed0/验证集诊断.md) · [分析](r18_iasffm_dysample_baseline_seed0/消融分析.md) · [曲线](r18_iasffm_dysample_baseline_seed0/results.png) · [配置](r18_iasffm_dysample_baseline_seed0/weight_remap_report.json) · [权重](r18_iasffm_dysample_baseline_seed0/best.pt)|
|[A3 IA-SFFM 高频幅值](r18_iasffm_magnitude_baseline_seed0/)|`iasffm_magnitude`|通道描述改用高频绝对值均值|②|64 / 104|70.68%|-0.34|[诊断](r18_iasffm_magnitude_baseline_seed0/验证集诊断.md) · [分析](r18_iasffm_magnitude_baseline_seed0/消融分析.md) · [曲线](r18_iasffm_magnitude_baseline_seed0/results.png) · [配置](r18_iasffm_magnitude_baseline_seed0/weight_remap_report.json) · [权重](r18_iasffm_magnitude_baseline_seed0/best.pt)|
|[B1 批内成熟度排序](r18_ordinal_batch_baseline_seed0/)|`ordinal_batch`|在同一批中抽取相邻成熟度对|①|52 / 92|70.68%|-0.34|[诊断](r18_ordinal_batch_baseline_seed0/验证集诊断.md) · [分析](r18_ordinal_batch_baseline_seed0/消融分析.md) · [曲线](r18_ordinal_batch_baseline_seed0/results.png) · [配置](r18_ordinal_batch_baseline_seed0/weight_remap_report.json) · [权重](r18_ordinal_batch_baseline_seed0/best.pt)|
|[B2 同图成熟度排序](r18_ordinal_image_baseline_seed0/)|`ordinal_image`|只在同一张图中配对|B1、①|33 / 73|70.93%|-0.09|[诊断](r18_ordinal_image_baseline_seed0/验证集诊断.md) · [分析](r18_ordinal_image_baseline_seed0/消融分析.md) · [曲线](r18_ordinal_image_baseline_seed0/results.png) · [配置](r18_ordinal_image_baseline_seed0/weight_remap_report.json) · [权重](r18_ordinal_image_baseline_seed0/best.pt)|
|[A2 IA-SFFM + O2M 独立头](r18_iasffm_o2m_t_baseline_seed0/)|`iasffm_o2m_t`|训练时加 450 个辅助查询，k=4|②、独立头|76 / 116|70.59%|-0.43|[诊断](r18_iasffm_o2m_t_baseline_seed0/验证集诊断.md) · [分析](r18_iasffm_o2m_t_baseline_seed0/消融分析.md) · [曲线](r18_iasffm_o2m_t_baseline_seed0/results.png) · [配置](r18_iasffm_o2m_t_baseline_seed0/weight_remap_report.json) · [权重](r18_iasffm_o2m_t_baseline_seed0/best.pt)|

## 初轮 · 光照校准与采样

[查看这组的对照分析](五组消融分析.md)

|实验与归档|训练参数 `--variant`|主要改动|直接对照|最佳轮 / 停止轮|AP50–95|较①变化|查看文件|
|---|---|---|---|---:|---:|---:|---|
|[② IA-SFFM](r18_iasffm_baseline_seed0/)|`iasffm`|第 20 层频空校准|①|31 / 71|71.45%|+0.43|[诊断](r18_iasffm_baseline_seed0/验证集诊断.md) · [曲线](r18_iasffm_baseline_seed0/results.png) · [配置](r18_iasffm_baseline_seed0/weight_remap_report.json) · [权重](r18_iasffm_baseline_seed0/best.pt)|
|[③ DySample](r18_dysample_baseline_seed0/)|`dysample`|两处动态上采样|①|38 / 78|71.49%|+0.47|[诊断](r18_dysample_baseline_seed0/验证集诊断.md) · [曲线](r18_dysample_baseline_seed0/results.png) · [配置](r18_dysample_baseline_seed0/weight_remap_report.json) · [权重](r18_dysample_baseline_seed0/best.pt)|
|[④ EMA 注意力](r18_ema_baseline_seed0/)|`ema`|两处下采样后重标定|①|55 / 95|70.91%|-0.11|[诊断](r18_ema_baseline_seed0/验证集诊断.md) · [曲线](r18_ema_baseline_seed0/results.png) · [配置](r18_ema_baseline_seed0/weight_remap_report.json) · [权重](r18_ema_baseline_seed0/best.pt)|
|[⑤ ADCFF v1](r18_adcff_baseline_seed0/)|`adcff`|DySample + EMA|③、④|55 / 95|70.15%|-0.87|[诊断](r18_adcff_baseline_seed0/验证集诊断.md) · [曲线](r18_adcff_baseline_seed0/results.png) · [配置](r18_adcff_baseline_seed0/weight_remap_report.json) · [权重](r18_adcff_baseline_seed0/best.pt)|
|[⑥ ADCFF v1 + IA-SFFM](r18_adcff_iasffm_baseline_seed0/)|`adcff_iasffm`|校准与两条采样路径共同启用|②、⑤|77 / 117|71.26%|+0.24|[诊断](r18_adcff_iasffm_baseline_seed0/验证集诊断.md) · [曲线](r18_adcff_iasffm_baseline_seed0/results.png) · [配置](r18_adcff_iasffm_baseline_seed0/weight_remap_report.json) · [权重](r18_adcff_iasffm_baseline_seed0/best.pt)|

## 下采样复核 · CGD

[查看这组的对照分析](CGD与ADCFF-v2消融分析.md)

|实验与归档|训练参数 `--variant`|主要改动|直接对照|最佳轮 / 停止轮|AP50–95|较①变化|查看文件|
|---|---|---|---|---:|---:|---:|---|
|[CGD](r18_cgd_baseline_seed0/)|`cgd`|对比度引导残差下采样|①|23 / 63|70.70%|-0.32|[诊断](r18_cgd_baseline_seed0/验证集诊断.md) · [曲线](r18_cgd_baseline_seed0/results.png) · [配置](r18_cgd_baseline_seed0/weight_remap_report.json) · [权重](r18_cgd_baseline_seed0/best.pt)|
|[ADCFF v2](r18_adcff_v2_baseline_seed0/)|`adcff_v2`|DySample + CGD|③、CGD|63 / 103|70.34%|-0.69|[诊断](r18_adcff_v2_baseline_seed0/验证集诊断.md) · [曲线](r18_adcff_v2_baseline_seed0/results.png) · [配置](r18_adcff_v2_baseline_seed0/weight_remap_report.json) · [权重](r18_adcff_v2_baseline_seed0/best.pt)|

## 单项筛选 · 辅助监督、损失与注意力

[查看这组的对照分析](3.1候选对照.md)

|实验与归档|训练参数 `--variant`|主要改动|直接对照|最佳轮 / 停止轮|AP50–95|较①变化|查看文件|
|---|---|---|---|---:|---:|---:|---|
|[O2M 独立头](r18_o2m_t_baseline_seed0/)|`o2m_t`|辅助选框独立，解码器共享|①、共享头|35 / 75|71.27%|+0.24|[诊断](r18_o2m_t_baseline_seed0/验证集诊断.md) · [曲线](r18_o2m_t_baseline_seed0/results.png) · [配置](r18_o2m_t_baseline_seed0/weight_remap_report.json) · [权重](r18_o2m_t_baseline_seed0/best.pt)|
|[O2M 共享头](r18_o2m_t_shared_baseline_seed0/)|`o2m_t_shared`|主、辅分支共享选框头|①、独立头|31 / 71|69.92%|-1.11|[诊断](r18_o2m_t_shared_baseline_seed0/验证集诊断.md) · [曲线](r18_o2m_t_shared_baseline_seed0/results.png) · [配置](r18_o2m_t_shared_baseline_seed0/weight_remap_report.json) · [权重](r18_o2m_t_shared_baseline_seed0/best.pt)|
|[MAL](r18_mal_baseline_seed0/)|`mal`|替换分类损失|①|65 / 105|71.02%|-0.01|[诊断](r18_mal_baseline_seed0/验证集诊断.md) · [曲线](r18_mal_baseline_seed0/results.png) · [配置](r18_mal_baseline_seed0/weight_remap_report.json) · [权重](r18_mal_baseline_seed0/best.pt)|
|[MAL + Inner-MPDIoU](r18_mal_inner_mpdiou_baseline_seed0/)|`mal_inner_mpdiou`|替换回归损失，缩尺比 0.8|MAL|47 / 87|70.66%|-0.37|[诊断](r18_mal_inner_mpdiou_baseline_seed0/验证集诊断.md) · [曲线](r18_mal_inner_mpdiou_baseline_seed0/results.png) · [配置](r18_mal_inner_mpdiou_baseline_seed0/weight_remap_report.json) · [权重](r18_mal_inner_mpdiou_baseline_seed0/best.pt)|
|[HiLo-AIFI](r18_hilo_aifi_baseline_seed0/)|`hilo_aifi`|替换第 9 层特征交互模块|①|35 / 75|69.70%|-1.32|[诊断](r18_hilo_aifi_baseline_seed0/验证集诊断.md) · [曲线](r18_hilo_aifi_baseline_seed0/results.png) · [配置](r18_hilo_aifi_baseline_seed0/weight_remap_report.json) · [权重](r18_hilo_aifi_baseline_seed0/best.pt)|

## 怎样核对一次实验

- 点击实验名进入原始目录。先看验证诊断和曲线，再用 `results.csv` 复核逐轮记录。
- `args.yaml` 记录网络 YAML 和训练超参数。多个训练方案可以共用同一个网络 YAML。点击表内“配置”查看 `variant` 与 `ch3_training_config`。早期纯结构实验可直接查看 `yaml`。
- `baseline_seed0` 表示采用统一训练配方和种子。只有表头的 ① 是原生基线。每个 `summary.json` 记录代码版本、配方、预训练权重和数据清单指纹。

[训练配方](../../configs/train-r18-v2-e150-p40.yaml) · [变体注册表](../../tools/ch3_weight_remap.py) · [预检记录](../../experiments_ch3/preflight_phase1.txt) · [训练说明](../../README_CH3_4070TI.md)
