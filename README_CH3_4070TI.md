# 第三章 R18 消融实验

唯一基线为 `r18_tomato_clean_v2_e150_p40_seed0`。共同配方为 `configs/train-r18-v2-e150-p40.yaml`，mosaic=0、seed=0、150 轮上限、patience=40。抗过拟合配置仅供追溯。训练使用本地可信预训练权重，评估只使用 tomato_clean_v2 的 385 张验证图。

## 查看实验

[按方案编号查结果](research_results/ch3/README.md) · [论文主对照与历史记录](research_results/README.md)

在训练机的 `U8-ch3-code` 目录运行以下命令。第一条显示当前进程、模型和已完成轮数，第二条仅显示最近的模型配置。

```bash
python3 -m experiments_ch3.status
grep -a '^\[Ch3Config:' runs_ch3/queue_phase1.log | tail -1
```

本轮队列顺序为 A1、A3、B1、B2、A2。总日志会追加到同一文件，开头保留 A1。A1 使用 `rtdetr-r18-iasffm-dysample.yaml`。A2 使用 `rtdetr-r18-iasffm.yaml`，额外的 O2M 独立头由训练器启用。核对 `--variant`、`weight_remap_report.json` 和 `args.yaml` 即可区分。

## 早期五组消融复现

以下为首批实验的复现命令。

```bash
python -u tools/verify_chapter3.py --weights weights/rtdetr-r18.pt --check-onnx
python -u experiments_ch3/run_ch3_queue.py --recipe baseline --variants iasffm adcff_iasffm --device 0 --seed 0 --publish
```

先运行 ② IA-SFFM、⑥ ADCFF + IA-SFFM；复核前两组验证结果后，按 ⑤ ADCFF、③ DySample、④ EMA 的顺序运行。总表为 `runs_ch3/summary_table.md`。传入 `--publish` 将每组权重、实际参数、验证报告和分析归档到 thesis 远端 ch3-code 分支。数据、权重和配置指纹见每组 summary.json。

首批的 ⑥ ADCFF v1 + IA-SFFM 在第 20 层校准 X3，在第 11、16 层动态上采样，在第 22、26 层进行下采样后的重标定。Haar 按空间频率分解特征；低频仍含果实颜色，高频也含纹理与噪声。0.5–1.5 约束的是乘数；平移 beta 与外层可学习 lambda 未硬限幅。初始化近似恒等的验证适用于 IA-SFFM；DySample 的零偏移参照为双线性插值，EMA 会改变初始特征。照明鲁棒性与成熟度保持须由实验检验。

锁定 R18 的验证 AP50–95 为 71.02%，small AP 为 39.99%，钠黄光 AP 为 58.70%，钠黄光 ripe AP 为 53.32%。YOLOv8m 为 72.76%。自检中的 GFLOPs 为框架估算，静态 ONNX 图检查覆盖完整模型的批量 1、640×640、opset 16。

## CGD 下采样对照（v2）

```bash
python -u experiments_ch3/run_ch3_queue.py --recipe baseline --variants cgd adcff_v2 --device 0 --seed 0 --publish
```

CGD 保留第 20、23 层的预训练卷积，初始化时两条新增支路对输出的改变量为零。池化差值表征局部特征变化，果实边缘、叶脉或高光都可能形成响应。静态 ONNX 自检覆盖注册的九种模型，目标工控机的 TensorRT INT8 需另行实测。

旧实验在相同召回率下，EMA 单独使用时的总 FP 在 80% 档与基线相同，在 85%、87% 档低于基线；旧 ADCFF 在三档均高于基线。现有数据不能把这些差异单独归因于归一化或绿叶背景。

每组完成后生成 `CGD验证对照.md`。比较单支路时使用 CGD 相对基线的变化。组合模型同时优于两条单支路且加法交互项为正，才支持本次验证中出现超加性收益。各光照、成熟度、尺度和相同召回率下的 FP 分开报告。
