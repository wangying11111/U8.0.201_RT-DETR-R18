# 第四章｜面向工控机的 RT-DETR-R18 结构化剪枝与协同蒸馏

正式教师为 IA-SFFM + A-O2M。前期用 [IA-SFFM seed 0](../research_results/ch3/r18_iasffm_baseline_seed0/) 做代理模型。先用未微调骨架测试目标机速度，再用短程训练验证剪枝学生能否稳定学习。代理实验不决定最终架构或正式精度。训练只使用 train，开发评估只使用 val，test 封存。

## 按模块查看代码和结果

| 模块 | 源码 | 对应记录 |
|---|---|---|
| 01 结构化剪枝 | [pruner.py](pruner.py) | [剪枝对比](../research_results/ch4/01_结构化剪枝/) · [LAMP 对齐骨架](../工控机交付/ch4_align_probe/) |
| 02 普通微调 | [train_ch4.py](train_ch4.py) | [无蒸馏对照](../research_results/ch4/01_结构化剪枝/) |
| 03 特征蒸馏与 GT 匹配 | [distill.py](distill.py) | [D1](../research_results/ch4/02_知识蒸馏/) |
| 04 特征蒸馏与教师查询注入 | [distill.py](distill.py) | [D2](../research_results/ch4/02_知识蒸馏/) |
| 共用验证 | [verify_ch4.py](verify_ch4.py) | [配置与五轮核验](../research_results/ch4/02_知识蒸馏/smoke_report.md) |

D1、D2 共用训练入口，可单独启用或分别叠加特征监督。运行命令见第 4 节。[返回第四章实验总表](../research_results/ch4/summary_table.md)

## 1. 推理时运行的模型

```mermaid
flowchart TD
 A[RGB 输入] --> B[Stem 和 ResNet-18 残差阶段 G1–G3]
 B --> C[多尺度投影和 AIFI]
 C --> D[特征金字塔与 RepC3 内部剪枝 G4]
 D --> E[P3 上的 IA-SFFM 校准]
 E --> F[自底向上融合生成 P4 与 P5]
 E --> G[三个尺度各 256 通道]
 F --> G
 G --> H[Encoder Memory 和候选框选择]
 H --> I[300 查询的 RT-DETR Decoder]
 I --> J[归一化框与三类成熟度概率]
```

640 输入下 P3、P4、P5 分别为 80²、40²、20²，800 输入下为 100²、50²、25²。输入按 RGB 直接缩放为正方形并除以 255。静态导出使用 FP32、batch 1、opset 16。每个输出行依次是归一化中心坐标、宽高、immature、half、ripe 概率。教师、蒸馏分支和训练专用辅助预测不参与部署。

## 2. 通道如何裁剪

[pruner.py](pruner.py) 从实际模块建立通道依赖组，删除卷积核和下游对应输入列，同步 BN 参数与统计量。残差相加的两条路径必须保留相同索引，拼接按输入偏移处理。

| 组 | 处理位置 | 约束 |
|---|---|---|
| G1 | Stem 连续卷积 | 与后继卷积输入联动 |
| G2 | BasicBlock 内部 | branch2a 输出对应 branch2b 输入 |
| G3 | 同一阶段残差外环 | 联动 shortcut、主支输出、下一阶段及 Neck 投影输入 |
| G4 | RepC3 隐层 | 同步双分支、RepConv 元数据及最终投影输入 |
| G5 | 额外 Neck 卷积 | 默认关闭 |

AIFI、IA-SFFM 和 Decoder 的公共接口保持 256 维。L1 按权重幅值排序，LAMP 使用组内累计能量归一化，Taylor 在训练批次上估计权重乘损失梯度的绝对值。全局阈值二分后按组取整，实际降幅见同名 pruning.json。none 不强制倍数，align8、align16 分别按 8、16 对齐，tiered_16_32 对原宽度不超过 64 的组按 16 对齐，其余按 32 对齐。

融合计算量按执行到的卷积、转置卷积和线性层估算，RepConv 合并后不重复计入旁支，1 MAC 计 2 FLOPs。注意力矩阵运算、采样和访存未完整计入。请依据[工控机探针](../工控机交付/ch4_align_probe/)的实测延迟分别选择 CPU、GPU 档位。

## 3. 训练时怎样传递知识

[distill.py](distill.py) 使用冻结的 eval 教师。学生总损失为检测损失加权叠加特征损失和响应损失，单独调用时两个系数默认均为 0.5。正式队列按校准结果显式设置特征 3.0、D1 响应 0.75、D2 响应 1.0，关闭项为零。none 仅微调，feat、d1、d2 分别启用单项，feat_d1 和 feat_d2 使用特征与响应联合监督。

**特征监督**取实际送入 Decoder 的三尺度特征，层权重为 1.5、1、0.5。每层师生共享停止梯度的分母，即两者均方值的平均数开方，下界 0.25。先对归一化差值求通道均方，再对框内、框外分别加权平均。框内按投影面积倒数分配权重，重叠处取最大值。前景与背景都存在时系数为 0.95 和 0.05，实际损失占比随误差变化。空标注批次只保留弱背景约束。

**D1 以真实果实为锚点。** 教师末层和学生各层分别与同一组 GT 作匈牙利匹配。只对同一 GT 对应的预测蒸馏，排除 DN 与 O2M。教师 IoU 至少 0.30、真实类概率至少 0.10，权重为二者乘积。无有效配对时响应损失为零。

**D2 共享查询上下文。** 教师提供完整 300 个初始查询及参考框。学生通过原生 Decoder 的前置钩子复用带梯度的 Memory，在独立的辅助解码中保留 300 个查询的自注意力。按每张图教师末层最大类别概率选出 100 个索引，所有层仅对这些行计算响应损失。其余查询参与上下文计算，仍可能通过注意力收到间接梯度。投影 BN 每批仅更新一次，FR-CRR 辅助路径使用批统计量并暂停写入运行统计。原生检测查询与蒸馏查询互不参加对方的自注意力。

响应项由温度 2 的软分类 BCE、L1 和 GIoU 组成，系数分别为 1、5、2。D2 按对应层教师置信度加权。[train_ch4.py](train_ch4.py) 直接加载可信完整学生模型，按轮挂载训练钩子，验证与保存前卸载。只保存 FP32 的 best.pt、last.pt。kd_losses.csv 在共享 Neck 参数上抽样记录加权蒸馏梯度范数与检测梯度范数的比值，峰值显存按 PyTorch 已分配字节除以 10⁹ 记录。

## 4. 复现

在仓库根目录执行。教师路径须为可信的未融合权重。

```bash
T=research_results/ch3/r18_iasffm_baseline_seed0/best.pt
CUDA_VISIBLE_DEVICES="" python -m experiments_ch4.verify_ch4 --weights "$T" --check-onnx
for a in none align8 align16 tiered_16_32; do
  CUDA_VISIBLE_DEVICES="" python -m experiments_ch4.pruner --device cpu --weights "$T" --output "runs_ch4/$a.pt" --criterion lamp --align-mode "$a" --target-flops-drop 0.35 --imgsz 640 --export-skeleton-onnx
done
```

[verify_ch4.py](verify_ch4.py) 覆盖剪枝、融合、FP32 重载、梯度与 BN 隔离。真实权重在 640 和 800 分别剪枝、导出并用 ORT CPU 对照。输出必须为有限的 [1,300,7]，最大绝对差小于 0.001。若查询顺序变化，按全部七维一对一匹配后再次执行同一阈值检查。

GPU 空闲后才执行下列五轮冒烟。三组共用同一份 Taylor 学生，禁止将短程指标用作正式精度结论。

```bash
D=../dataset/tomato_clean_v2/tomato_clean_v2.yaml
S=runs_ch4/pruned_30_taylor.pt
python -m experiments_ch4.pruner --weights "$T" --output "$S" --data "$D" --device 0 --criterion taylor --taylor-batches 64 --batch 8 --align-mode tiered_16_32 --target-flops-drop 0.30
for m in none feat_d1 feat_d2; do
  python -m experiments_ch4.train_ch4 --student "$S" --teacher "$T" --data "$D" --distill-mode "$m" --name "$m" --device 0 --batch 8 --seed 0 --epochs 5 --topk-k 100
done
```

## 正式实验与验证口径

上面的五轮冒烟使用早期 IA-SFFM 代理。正式教师为第三章 `r18_iasffm_o2m_anneal_v2_baseline_seed0`。从历史提交只读提取，校验 SHA256 后保存在工作树外。

```bash
export NVIDIA_TF32_OVERRIDE=0
T=../teacher.pt
git show 4843ab9:research_results/ch3/r18_iasffm_o2m_anneal_v2_baseline_seed0/best.pt > "$T"
echo "3304b368a0d58484c1de3e0d11c31fc2992212205749f11219549dfed3a0e9f1  $T" | sha256sum -c -
CUDA_VISIBLE_DEVICES="" python -m experiments_ch4.verify_ch4 --weights "$T" --check-onnx
```

剪枝 CLI 默认启用 `--strip-train-aux`，在 Taylor 梯度采样前对独立学生副本移除 O2M、COMS 及缓存损失对象。COMS 用属性存在性判断，必须删除属性。O2M 同时关闭激活位、查询数与辅助损失，保留推理路径及 FR-CRR。直接调用底层剪枝函数时须先对私有副本调用 `strip_train_aux`。蒸馏训练默认关闭学生辅助头，教师仅提供冻结输出。

[双口径验证](evaluate.py)固定读取 385 幅验证图，原始查询按全局类别排名取 300 项（A）或按框取最高类别再排序（B），分数下限 0.001。沿用第三章 COCO 评测与等召回误报实现。环境变量 DATA 指向冻结划分根目录，GT 指向原始验证标注 JSON。

```bash
python -m experiments_ch4.evaluate --weights "$T" --data "$DATA" --gt "$GT" --out teacher_val.json
```

### 阶段调度与止损

[formal.py](formal.py) 读取已有校准记录，先检查五轮曲线、FP32 权重和实际抽样梯度，再分别回测锁定教师和各校准学生。以共享 Neck 的加权梯度相对检测梯度的中位数判断，特征目标 5%–12%，响应目标 7%–12%。最多对一个未达标的分支追加一次调整。若两分支无法共用同一特征权重或校准不通过，保存诊断并停止。五轮结果不用于决定 D1 或 D2 胜负。

[launch.sh](launch.sh) 需在 ch4 工作树根目录执行。外部运行目录 H 存放 teacher.pt、verify.log、pruned_30_taylor_o2mv2.pt、同名剪枝 JSON、feat_d1 和 feat_d2 运行目录与各自同名日志。两组都成功退出后由校准队列写入 calib.done。指定 GT4 为冻结 val_gt.json，DATA4 为只含训练和验证路径的 YAML。脚本通过 [gpu.sh](gpu.sh) 串行调用 GPU，独立检查计算进程和剩余显存。归档适配器 H/commit 接收阶段名、提交说明两项，在本地核验后提交暂存文件。远端网络重试由设备端独立管理，公开代码不携带凭据。

完整训练使用锁定的 150 轮上限与 40 轮耐心。表 4-1 比较相同对齐下的三种准则。表 4-2 复用主档结果并补齐其他三档与无对齐组。表 4-3 固定同一学生做五种蒸馏，优先 B AP，再看 A AP、小目标、成熟果与误报。选出最佳蒸馏配置后仅更换训练种子，交付使用事先指定的 seed 0。工控机上的真实速度需另行测量。

## 结果维护

在仓库根目录运行 `python -m experiments_ch4.refresh_results`，从两专题的正式 summary.json 重算表格及当前结论。手写分析放在自动区域之外。普通微调按起始学生 SHA256 与种子关联，原始 CSV 只保存一份。
