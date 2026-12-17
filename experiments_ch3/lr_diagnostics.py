"""Learning-rate study on archived best-weight validation predictions."""
import json
from pathlib import Path
from statistics import mean

from experiments_ch3.compare_val_thresholds import BASE, evaluate
from experiments_ch3.common_eval import parse_results_csv, sha256_file

PROBES = ('lr1', 'lr2', 'lr3')
REPORT = '学习率诊断总表.md'


def measure(path, csv_file, digest):
    points, _, _, ap = evaluate(path, digest)
    diag = json.loads((path / 'diagnosis.json').read_text())
    rows = [{k: float(v) for k, v in row.items()} for row in parse_results_csv(csv_file)]
    assert [r['epoch'] for r in rows] == list(range(1, len(rows) + 1))
    peak = max(rows, key=lambda r: (r['metrics/mAP50-95(B)'], r['epoch']))
    cls, giou, l1 = (min(rows, key=lambda r: r[key]) for key in ('val/cls_loss', 'val/giou_loss', 'val/l1_loss'))
    tail = mean(r['val/cls_loss'] for r in rows[-10:])
    ep = lambda r: int(r['epoch'])
    gap = mean([abs(ep(giou)-ep(cls)), abs(ep(l1)-ep(cls))])
    rebound = 100 * (tail / cls['val/cls_loss'] - 1)
    score = diag['whole_coco']['AP'] * 100
    high = mean(ap[-2:]) * 100
    lrkeys = [k for k in peak if k.startswith('lr/pg')]
    assert len(lrkeys) == (6 if '_lr1_' in path.name else 3)
    for r in rows:
        for k in lrkeys:
            expected = r['lr/pg0'] * (0.1 if int(k[5:]) >= 3 else 1.)
            assert abs(r[k]-expected) < max(1e-12, expected*0.0002)
    metrics = {
        '峰值轮 / 停止轮': f'{ep(peak)} / {len(rows)}',
        '峰值 LR（头 / 主干）': f'{peak[lrkeys[0]]:.5g} / {peak[lrkeys[-1]]:.5g}',
        '末轮 LR（头 / 主干）': f'{rows[-1][lrkeys[0]]:.5g} / {rows[-1][lrkeys[-1]]:.5g}',
        'val/cls 最低值 @ 轮': f"{cls['val/cls_loss']:.5f} @ {ep(cls)}",
        '末10轮 cls 均值 / 较最低回升': f'{tail:.5f} / {rebound:+.2f}%',
        'val/giou 最低值 @ 轮': f"{giou['val/giou_loss']:.5f} @ {ep(giou)}",
        'val/l1 最低值 @ 轮': f"{l1['val/l1_loss']:.5f} @ {ep(l1)}",
        '分类与定位最低轮平均间距': f'{gap:.1f}',
        'AP50–95': f'{score:.2f}%',
    }
    for i, val in enumerate(ap):
        metrics[f'AP{50+5*i}'] = f'{100*val:.2f}%'
    for light in ('人工光', '微弱光', '自然光', '钠黄光'):
        metrics[light] = f"{100*diag['lights'][light]['coco']['AP']:.2f}%"
    metrics['small AP'] = f"{100*diag['whole_coco']['AP_S']:.2f}%"
    metrics['最佳 F1'] = f"{100*points['最佳 F1'][3]:.2f}%"
    metrics['R≥85% 总 FP'] = str(points['R≥85%'][5]) if 'R≥85%' in points else '未达到'
    return metrics, (score, high, gap, rebound)


def write_report(out_root, recipe):
    controls = out_root.parent if out_root.name == 'lr_study' else out_root
    base = controls.parent.parent / 'experiments' / BASE
    digest = sha256_file(base / 'val_gt.json')
    table = {'① R18': measure(base, base/'runs/train'/BASE/'results.csv', digest)}
    completed = PROBES[:PROBES.index(recipe)+1] if recipe in PROBES else ()
    for key in ['baseline', *completed]:
        folder = (controls if key == 'baseline' else out_root) / f'r18_iasffm_{key}_seed0'
        table['② IA-SFFM' if key == 'baseline' else key.upper()] = measure(
            folder, folder/'train'/folder.name/'results.csv', digest)
    lines = ['# IA-SFFM 学习率诊断', '',
             'tomato_clean_v2，385 张验证图、3582 个框，seed=0。AP 使用各自 best.pt 的 COCO 结果。'
             '峰值取训练 CSV 的验证 mAP50–95 最高轮，并列取末轮。分类回升为末 10 轮均值相对全程最低值的百分比。'
             '错位间距为分类最低轮分别与 GIoU、L1 最低轮的绝对距离取平均，最低值并列取首轮。', '',
             '|指标|'+'|'.join(table)+'|', '|---|'+'---:|'*len(table)]
    for metric in table['① R18'][0]:
        lines.append('|'+metric+'|'+'|'.join(v[0][metric] for v in table.values())+'|')
    lines.extend(['', '## 对照解释', '',
                  'LR-1 只降主干 LR，LR-2 全网 LR 减半，两者分别与②对照。LR-3 为 80 轮原生余弦，'
                  '同时更改训练预算和早停窗口。AdamW 每步收缩依赖 LR 与衰减系数的乘积。'])
    lines.extend(['', '各组固定数据增强和 seed=0，预热 3 轮，warmup_bias_lr=0。LR-1 的 pg0–2 对应颈部与检测头，'
                  'pg3–5 对应第 0–7 层主干。两侧均按 bias、衰减权重、归一化权重分组。'
                  'LR-1、LR-2 的早停窗口为 40。LR-3 上限和 patience 均为 80。'])
    ref_ap, ref_hi, ref_gap, ref_rebound = table['② IA-SFFM'][1]
    eligible = []
    for name, (_, (score, high, gap, rebound)) in list(table.items())[2:]:
        aligned = gap < ref_gap and rebound < ref_rebound
        lines.extend(['', f'{name} 相对②的总体 AP 变化 {score-ref_ap:+.3f} 个百分点，'
                      f'AP90/95 均值变化 {high-ref_hi:+.3f} 个百分点。'
                      f'错位间距变化 {gap-ref_gap:+.1f} 轮，分类回升幅度变化 {rebound-ref_rebound:+.2f} 个百分点。'
                      + ('两个错位诊断量均改善。' if aligned else '两个错位诊断量未同时改善。')])
        if score > ref_ap and high > ref_hi:
            eligible.append((score,name))
    if recipe == 'lr3':
        lines += ['', ('建议用 '+max(eligible)[1]+' 原样作为 LR-Best 候选，在基线、独立 O2M 和 A2 做相同配方复核。'
                       if eligible else '三个探针均未同时改善总体 AP 与 AP90/95 均值，优先转入多种子复核，再单独排查增强。'),
                  '单种子用于筛选。三个探针不能排除其他学习率设置，也没有验证几个改动叠加后的效果。']
    if not completed:
        return '\n'.join(lines) + '\n'
    # Per-run snapshot avoids changing a report while a slow remote push is retried.
    report = out_root / f'r18_iasffm_{recipe}_seed0' / REPORT
    temporary = report.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n')
    temporary.replace(report)
    (out_root / REPORT).write_bytes(report.read_bytes())
    return report
