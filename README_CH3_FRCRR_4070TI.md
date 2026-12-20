# FR-CRR 验证与复现

开发统一在 ch3-code，保留 WIoU-v3 续训和验证均值同步。实验结果归入 `ch3-code` 的原有专题。使用与 COMS 相同的工程父目录、可信预训练权重和 RTdetr 环境。

## 方法与局限

在 Decoder 末层以脱离梯度的预测框为坐标，从 P3 的 48 通道投影采 5 个中心点和 8 个环带点。以中心均值、环带均值及其差作为分类残差输入。输出投影零初始化，残差系数初值 0.1。框回归不直接读取残差，但训练期间共享特征会改变，仍需比较高 IoU 指标。中心与环带可能同时采到遮挡物，不能把采样点直接视为果肉真值。

单独加入 FR-CRR 实测增加 49,793 个参数。平均池化对照仅增加 25,025 个参数，因此差异同时包含参数量影响。静态 ONNX Runtime 一致性不能替代目标设备 TensorRT 实测。

## 执行

在独立工作树根目录执行。使用可访问 thesis 远端的 Git 环境。核实父目录下的历史 R18、IA-SFFM、YOLOv8m 和两组 COMS 诊断路径。只评估 val，保持 test 封存。

```bash
set -e
mkdir -p runs_ch3/seed_fr
python -u tools/verify_chapter3.py --weights weights/rtdetr-r18.pt --check-onnx > runs_ch3/seed_fr/verify.log 2>&1
touch runs_ch3/seed_fr/.verified
python -u -m experiments_ch3.run_fr_study >> runs_ch3/seed_fr/queue.log 2>&1
```

本轮仅依次运行 IA-SFFM seed 1、IA-SFFM seed 2、FR-CRR seed 0、IA-SFFM + FR-CRR seed 0。锁定 baseline、150 轮上限和 patience 40。禁止启动其他组合与平均池化对照。历史 COMS、YOLOv8m 和原生 R18 只复用已有验证集预测。

三种子采用配对差和样本标准差，专题 01 记录完整对照。FR-CRR 同时报告中目标分成熟度、分类落差和高 IoU 定位。只有 IA-SFFM 平均增益为正且至少两个种子提升，组合 AP 超过两个单模块，相对 IA 的 AP_M 提高、分类落差缩小、FP@R85 不增加且分类损失最低轮晚于 10，才建议后续复核。这是探索性筛选规则，不能替代显著性检验或自动触发下一轮训练。
