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
    folder = root / 'research_results/ch3'
    ref = read(folder.parent / '02_training_parameters' / BASE / 'diagnosis.json')['whole_coco']['AP']
    sections = []
    indexed = set()
    done = weights = total = 0
    for title, report, variants in GROUPS:
        sections.extend([f'## {title}', '', f'[查看这组的对照分析]({report})', '',
                         '|实验与归档|训练参数 `--variant`|主要改动|直接对照|最佳轮 / 停止轮|AP50–95|较①变化|查看文件|',
                         '|---|---|---|---|---:|---:|---:|---|'])
        for tag, key, label, control, change in variants:
            total += 1
            name = f'r18_{key}_baseline_seed0'
            path = folder / name
            indexed.add(name)
            title = (tag + ' ' + label).strip()
            if not (path / 'summary.json').exists():
                sections.append(f'|{title}|`{key}`|{change}|{control}|—|—|—|等待验证归档|')
                continue
            summary = read(path / 'summary.json')
            config = read(path / 'weight_remap_report.json')
            if (summary['variant'], summary['experiment'], summary['recipe'], summary['seed'],
                summary['evaluated'], config['variant']) != (key, name, 'baseline', 0, 'val only', key):
                raise ValueError(f'Unexpected archive inputs in {name}')
            if abs(summary['AP'] - read(path / 'diagnosis.json')['whole_coco']['AP']) > 1e-8:
                raise ValueError(f'Inconsistent AP in {name}')
            done += 1
            ap = summary['AP']
            links = []
            for file, caption in [('验证集诊断.md', '诊断'), ('消融分析.md', '分析'), ('results.png', '曲线'),
                                  ('weight_remap_report.json', '配置'), ('best.pt', '权重')]:
                if (path / file).is_file():
                    links.append(f'[{caption}]({name}/{file})')
                    weights += int(file == 'best.pt')
                elif file == 'best.pt':
                    links.append('权重待传')
                elif file != '消融分析.md':
                    raise FileNotFoundError(path / file)
            sections.append(f'|[{title}]({name}/)|`{key}`|{change}|{control}|'
                            f'{summary["best_epoch"]} / {summary["epochs_completed"]}|{100*ap:.2f}%|'
                            f'{100*(ap-ref):+.2f}|{" · ".join(links)}|')
        sections.append('')
    if (folder / '学习率诊断总表.md').is_file():
        sections += ['## IA-SFFM 学习率排查', '', '[五组诊断、逐 IoU AP 与判定](学习率诊断总表.md)', '']
    unknown = sorted(p.parent.name for p in folder.glob('*/summary.json') if p.parent.name not in indexed)
    if unknown:
        sections.extend(['## 其他归档', '', *[f'- [{name}]({name}/)' for name in unknown], ''])
    return '\n'.join([
        '# 第三章 · RT-DETR-R18 消融实验索引', '',
        f'已列入计划的 {total} 组消融中，**{done} 组验证结果、{weights} 份最佳权重**已归档。'
        '训练中的指标不参与排名。', '',
        f'[① R18 唯一基线 · {ref*100:.2f}%](../02_training_parameters/{BASE}/) · [YOLO 对照与历史实验](../README.md) · '
        '[完整指标表](summary_table.md) · [同召回误报](同召回误报复核.md)', '',
        '评估使用 tomato_clean_v2 验证集的 385 张图、3,582 个标注框。AP50–95 由 best.pt 按 COCOeval 复评。'
        '变化以百分点计，使用未舍入的 AP 计算。所有组均为 seed=0，测试集封存。', '',
        '**本轮顺序为 A1 → A3 → B1 → B2 → A2。** 编号代表方案。B1、B2 都从原生 R18 出发。'
        'A2 在 IA-SFFM 上增加训练期独立辅助分支，没有 DySample。', '',
        *sections,
        '## 怎样核对一次实验', '',
        '- 点击实验名进入原始目录。先看验证诊断和曲线，再用 `results.csv` 复核逐轮记录。',
        '- `args.yaml` 记录网络 YAML 和训练超参数。多个训练方案可以共用同一个网络 YAML。'
        '点击表内“配置”查看 `variant` 与 `ch3_training_config`。早期纯结构实验可直接查看 `yaml`。',
        '- `baseline_seed0` 表示采用统一训练配方和种子。只有表头的 ① 是原生基线。'
        '每个 `summary.json` 记录代码版本、配方、预训练权重和数据清单指纹。', '',
        '[训练配方](../../configs/train-r18-v2-e150-p40.yaml) · [变体注册表](../../tools/ch3_weight_remap.py) · '
        '[预检记录](../../experiments_ch3/preflight_phase1.txt) · [训练说明](../../README_CH3_4070TI.md)', ''
    ])


def write_index(root=ROOT):
    (root / 'research_results/ch3/README.md').write_text(render(root), encoding='utf-8')


if __name__ == '__main__':
    write_index()
