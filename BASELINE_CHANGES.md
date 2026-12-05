**U8.0.201_RT-DETR-R18 修复与验收范围**

基于原提取版建立独立目录，框架恢复参考为审计目录中已核验的官方 v8.0.201 源码。论文比较目标为 YOLO 等模型，不追求与其他 RT-DETR 变体做“只换骨干”的比较。此文件列出冻结基线相对官方的必要差异；不以“所有代码零差异”代替明确的模型定义和实验规则。

**保留的模型结构**

- ResNet18 的 ConvNormLayer、BasicBlock、Blocks 及必要注册、解析、融合分支。
- 四个内部128通道的 RepC3 与3层 Decoder；保持所有实际使用的预训练参数名称及维度。
- RepC3 的 `cv1/cv2` 使用隐藏通道 `c_`，修正旧官方在 `e=0.5` 时的通道错误。
- Decoder 内原有输入投影、主损失增益、8.0.201 VFL参数与每query最大类别输出方式。

去噪嵌入恢复为官方 `Embedding(nc, hd)`。转换时裁去原权重未使用的最后一行，533个状态项严格加载，160输入上转换前后预测最大绝对差为0；参数减少256个，不是提出了压缩算法。三类迁移仍需重新初始化分类相关的9个状态项，不能称作分类头完整复用。

**按官方8.0.201恢复的框架内容**

| 内容 | 改动 |
|---|---|
| 全局配置 | `cfg/default.yaml` 恢复官方；r18训练方案放在独立YAML中 |
| 优化器与累积 | 恢复名义batch、累积、weight decay缩放、官方优化器构造；不再强制`nbs=batch` |
| warmup | 恢复epoch单位及官方迭代数公式，不再把同名参数当成iteration |
| 梯度处理 | 裁剪上限恢复10，恢复非显式冻结参数的解冻逻辑 |
| DDP | 恢复官方默认DDP设置；通过保留空GT计算图解决根因，而不是用`find_unused_parameters=True`掩盖 |
| 权重保存 | 恢复官方的FP16副本保存与结束后精简流程；额外保存基线名称 |
| resume | 恢复与当前checkpoint绑定的语义；命令行要求明确路径；真实中断恢复已验收 |
| 异常 | 删除教程提示包装、宽泛的二次加载重试，保留原始错误 |
| 导出与后端 | exporter与格式接口成套回到旧官方；去掉fork的大量后期导出改动 |
| 工具与资源 | 去掉无关改进模块测试、热力图等实验脚本；恢复官方内置数据集与YOLO配置；可视化、检查辅助函数回到旧官方 |

**实际缺陷修复与必要兼容**

| 位置 | 修复 | 审计编号 |
|---|---|---|
| `models/utils/ops.py` | DN正索引按正负成对分组；负样本扰动采用同样布局；允许无batch时不生成DN | D04/D05/D06 |
| `models/utils/loss.py`、`nn/modules/head.py` | 全空GT时保留回归头与DN嵌入的零值计算图；各参数梯度存在 | D07 |
| `models/utils/ops.py` | Hungarian成本预测转FP32，避免在AMP半精度下计算成本 | D03 |
| `nn/tasks.py` | 删除zoo探测前向，构造器不再吞异常或遗留混合训练模式 | C12 |
| `nn/autobackend.py` | 在后端复制传入的内存模型后再融合和冻结；同时覆盖predict与独立val | F11 |
| `models/yolo/detect/val.py` | 恢复标准COCO数字图片ID转换 | F06 |
| `models/rtdetr/predict.py`、`val.py` | 接受tuple或裸Tensor，落实conf/classes/max_det并排序；不修改调用方原预测Tensor | F04/F05 |
| `models/rtdetr/model.py` | 允许公共RTDETR接口加载已导出的模型，实际ONNX预测与val已验收 | F05 |
| `nn/modules/transformer.py`、`head.py` | 修正非方形位置编码排列和锚点宽高归一化；特征数不足时限制query数量 | C08/C09 |
| `models/rtdetr/train.py`、`val.py` | 转发classes/single_cls/fraction等已有数据参数，验证保持完整集合 | F02 |
| `engine/validator.py` | 训练内验证精度跟随AMP；固定研究方案amp=False时使用FP32 | E10 |
| `nn/tasks.py`、`utils/torch_utils.py` | 显式加载可信本地模块checkpoint，兼容torch的weights_only默认值变化 | E13 |
| `engine/exporter.py` | r18量化校准使用RTDETR拉伸数据集；动态形状明确拒绝，保留可验证的固定形状入口 | G02/G03 |
| `utils/torch_utils.py` | 使用实际输入尺寸统计THOP FLOPs，不按面积外推Transformer模型 | G05 |
| 根脚本 | 真实CLI、显式数据路径、按ap_class_index映射报表、规范前向测速 | G09/G11/G12 |

新版DN的GT采样上限和`dn_gt_idx`协议没有整套移植；保留8.0.201的去噪数量定义，只修正分组监督。`num_denoising=100`不表示每张图最终DN query数严格为100，密集GT场景可能产生更多DN query。这不是遗漏了已证明的索引修复。

**为论文比较明确统一的评估规则**

内部AP使用COCO式101点precision-envelope均值，`fitness`仅采用mAP50-95，避免旧插值和混合权重造成模型选择口径不同。这两处是有意的官方后续修复移植，不谎称与8.0.201逐行相同。VFL仍冻结为该版本的alpha0.75、gamma2.0，不把其他RT-DETR版本的训练参数混入。

论文最终结果使用固定的COCO bbox评估器。各模型读取同一份GT JSON，各自输出相同类别映射的预测JSON，统一`pycocotools==2.0.10`、IoU0.50—0.95、maxDets=[1,10,100]。共同评估器严格校验原始图片ID和类别，再做内部整数ID映射，兼容数字与文本文件名混用。输入文件SHA256随结果保存。

内部mAP和共同COCO AP可能仍因匹配、面积筛选等流程不同而出现差别。论文主表以共同评估结果为准，不能混用两个数值，也不能把两者之差当作模型改进量。

**训练方案与基线重建**

[训练配置](configs/train-r18.yaml) 明确保留适用于本基线的AdamW、1e-4初始学习率、FP32、不使用mosaic等设置，并使用已恢复的官方累积、warmup与裁剪语义。这是独立、可重现的研究方案，不是宣称官方最佳配方。学习率、增强、保存周期和比较预算均在配置中可见。

修复前的结果仍是旧方案结果。正式论文基线应从本版本和明确预训练权重重新训练；后续r18改进组共用这套方案，仅对所研究模块做受控变化。不同架构可公开各自优化器方案，但数据划分、预训练条件、调参预算、最终评分与速度测试条件必须明确。

**验收记录**

- COCO80类r18：533项状态匹配，640输入前向有限；卷积融合可重复调用。
- 空GT、部分空GT及不同目标数：损失与全部参数梯度有限。
- 两个CPU gloo进程：在不同rank使用不同GT分布，连续完成反向；不启用未使用参数扫描。
- 本机CUDA：AMP反向；另验收固定FP32方案的完整短训练与训练内验证。
- 预测和独立验证不再就地改变原模型参数、结构和冻结状态。
- 真实中断后从`last.pt`恢复第二轮，优化器状态与基线标识保留。
- 自建标注转换、混合类型文件名、完美预测、空预测及错误ID拒绝。
- 固定形状ONNX实际导出、ONNX Runtime数值对照及公共预测/验证API。
- 所有根CLI及共同COCO评分实际调用。

测试输入是隔离合成数据，短训练不证明论文数据精度。TensorRT、OpenVINO、INT8及多GPU NCCL未实测。CUDA grid_sample存在框架层面的非确定性限制；不承诺逐位重现。

详细结果以 [validation/regression-tests.log](validation/regression-tests.log)、[validation/gpu-workflow.log](validation/gpu-workflow.log) 和验收摘要为准。原始70项审计的处置记录见 [audit_resolution.csv](validation/audit_resolution.csv)。
