# FR-CRR 验证与复现

本分支从独立 COMS 工作树派生，保留 WIoU-v3 续训和验证均值同步。实验结果归入 `ch3-code` 的原有专题。使用与 COMS 相同的工程父目录、可信预训练权重和 RTdetr 环境。

## 方法与局限

在 Decoder 末层以脱离梯度的预测框为坐标，从 P3 的 48 通道投影采 5 个中心点和 8 个环带点。以中心均值、环带均值及其差作为分类残差输入。输出投影零初始化，残差系数初值 0.1。框回归不直接读取残差，但训练期间共享特征会改变，仍需比较高 IoU 指标。中心与环带可能同时采到遮挡物，不能把采样点直接视为果肉真值。

单独加入 FR-CRR 实测增加 49,793 个参数。平均池化对照仅增加 25,025 个参数，因此差异同时包含参数量影响。静态 ONNX Runtime 一致性不能替代目标设备 TensorRT 实测。

## 执行

在独立工作树根目录执行。使用可访问 thesis 远端的 Git 环境。核实父目录下的历史 R18、IA-SFFM、YOLOv8m 和两组 COMS 诊断路径。只评估 val，保持 test 封存。

```bash
set -e
mkdir -p runs_ch3
python -u tools/verify_chapter3.py --weights weights/rtdetr-r18.pt --check-onnx > runs_ch3/verify.log 2>&1
touch runs_ch3/.verified
python -u -m experiments_ch3.run_fr_study >> runs_ch3/queue.log 2>&1
```

第一阶段依次运行 `fr_crr` 和 `iasffm_fr_crr`。锁定 baseline、seed 0、150 轮上限、patience 40。以验证 AP50–95 超过直接对照且验证分类损失最低轮晚于第 10 轮作为探索性晋级条件，单种子筛选不能证明显著性。

若 IA-SFFM 组合达标，继续三模块与 IA-SFFM 平均池化对照，COMS 权重保留 0.1 以控制变量。仅单独 FR-CRR 达标时只补原生 R18 平均池化对照。均未达标时停止。新增诊断保存在各实验目录内的 maturity.json，统一主表与结论由 topic_rows.py 增量更新。发布后检查远端权重、指标、目录与表行。
