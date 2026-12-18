"""Render the chapter 3 navigation from archived validation results, never live epoch metrics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'r18_tomato_clean_v2_e150_p40_seed0'
# Keep the labels used in the experiment notes. Display this phase in actual queue order.
PHASE = [
    ('A1', 'iasffm_dysample', 'IA-SFFM + DySample', '②、③', '只替换两处上采样，保留原下采样'),
    ('A3', 'iasffm_magnitude', 'IA-SFFM 高频幅值', '②', '通道描述改用高频绝对值均值'),
    ('B1', 'ordinal_batch', '批内成熟度排序', '①', '在同一批中抽取相邻成熟度对'),
    ('B2', 'ordinal_image', '同图成熟度排序', 'B1、①', '只在同一张图中配对'),
    ('A2', 'iasffm_o2m_t', 'IA-SFFM + O2M 独立头', '②、独立头', '训练时加 450 个辅助查询，k=4'),
]
GROUPS = [
    ('本轮五组 · 按执行顺序', '第一阶段五组消融分析.md', PHASE),
    ('初轮 · 光照校准与采样', '五组消融分析.md', [
        ('②', 'iasffm', 'IA-SFFM', '①', '第 20 层频空校准'),
        ('③', 'dysample', 'DySample', '①', '两处动态上采样'),
        ('④', 'ema', 'EMA 注意力', '①', '两处下采样后重标定'),
        ('⑤', 'adcff', 'ADCFF v1', '③、④', 'DySample + EMA'),
        ('⑥', 'adcff_iasffm', 'ADCFF v1 + IA-SFFM', '②、⑤', '校准与两条采样路径共同启用'),
    ]),
    ('下采样复核 · CGD', 'CGD与ADCFF-v2消融分析.md', [
        ('', 'cgd', 'CGD', '①', '对比度引导残差下采样'),
        ('', 'adcff_v2', 'ADCFF v2', '③、CGD', 'DySample + CGD'),
    ]),
    ('单项筛选 · 辅助监督、损失与注意力', '3.1候选对照.md', [
        ('', 'o2m_t', 'O2M 独立头', '①、共享头', '辅助选框独立，解码器共享'),
        ('', 'o2m_t_shared', 'O2M 共享头', '①、独立头', '主、辅分支共享选框头'),
        ('', 'mal', 'MAL', '①', '替换分类损失'),
        ('', 'mal_inner_mpdiou', 'MAL + Inner-MPDIoU', 'MAL', '替换回归损失，缩尺比 0.8'),
        ('', 'hilo_aifi', 'HiLo-AIFI', '①', '替换第 9 层特征交互模块'),
    ]),
]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def render(root=ROOT):
    """Return the three-topic chapter index."""
    return '# 第三章模型实验\n\n统一参照为原生 R18（seed0），COCO AP50–95 为 71.02%。[全量指标表](summary_table.md) · [基线原始记录](../02_training_parameters/r18_tomato_clean_v2_e150_p40_seed0/)\n\n- [01 模型改进](专题分析/01_模型改进.md)\n- [02 辅助监督与损失机制](专题分析/02_辅助监督与损失机制.md)\n- [03 模块组合](专题分析/03_模块组合.md)\n\n[历史报告与预检记录](历史报告/README.md) · [论文实验总览](../README.md)\n'


def write_index(root=ROOT):
    (root / 'research_results/ch3/README.md').write_text(render(root), encoding='utf-8')


if __name__ == '__main__':
    write_index()
