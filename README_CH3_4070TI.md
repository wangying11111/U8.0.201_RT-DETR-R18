# 第三章 R18 消融实验

唯一基线为 `r18_tomato_clean_v2_e150_p40_seed0`。共同配方为 `configs/train-r18-v2-e150-p40.yaml`，mosaic=0、seed=0、150 轮上限、patience=40。抗过拟合配置仅供追溯。训练使用本地可信预训练权重，评估只使用 tomato_clean_v2 的 385 张验证图。

在 ch3-code 工作树和 RTdetr 环境中执行：

```bash
python -u tools/verify_chapter3.py --weights weights/rtdetr-r18.pt --check-onnx
python -u experiments_ch3/run_ch3_queue.py --recipe baseline --variants iasffm adcff_iasffm --device 0 --seed 0 --publish
```

先运行 ② IA-SFFM、⑥ ADCFF + IA-SFFM；复核前两组验证结果后，按 ⑤ ADCFF、③ DySample、④ EMA 的顺序运行。总表为 `runs_ch3/summary_table.md`。传入 `--publish` 将每组权重、实际参数、验证报告和分析归档到 thesis 远端 ch3-code 分支。数据、权重和配置指纹见每组 summary.json。

完整模型在第 20 层校准 X3，在第 11、16 层动态上采样，在第 22、26 层进行下采样后的重标定。Haar 按空间频率分解特征；低频仍含果实颜色，高频也含纹理与噪声。0.5–1.5 约束的是乘数；平移 beta 与外层可学习 lambda 未硬限幅。初始化近似恒等的验证适用于 IA-SFFM；DySample 的零偏移参照为双线性插值，EMA 会改变初始特征。照明鲁棒性与成熟度保持须由实验检验。

锁定 R18 的验证 AP50–95 为 71.02%，small AP 为 39.99%，钠黄光 AP 为 58.70%，钠黄光 ripe AP 为 53.32%。YOLOv8m 为 72.76%。自检中的 GFLOPs 为框架估算，静态 ONNX 图检查覆盖完整模型的批量 1、640×640、opset 16。
