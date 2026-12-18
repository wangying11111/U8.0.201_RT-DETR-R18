"""Compare operating points and IoU slices on the frozen tomato_clean_v2 validation split."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import mean

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from experiments_ch3.common_eval import _iou_xywh, _sodium_ripe_ap, parse_results_csv, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = 'r18_tomato_clean_v2_e150_p40_seed0'
VARIANTS = ['iasffm', 'dysample', 'ema', 'adcff', 'adcff_iasffm']
S31 = ('o2m_t', 'o2m_t_shared', 'mal', 'mal_inner_mpdiou', 'hilo_aifi')
PHASE1 = ('iasffm_dysample', 'iasffm_magnitude', 'ordinal_batch', 'ordinal_image', 'iasffm_o2m_t')
LABELS = {'baseline': '① R18', 'iasffm': '② IA-SFFM', 'dysample': '③ DySample',
          'iasffm_dysample': 'A1 IA-SFFM + DySample', 'iasffm_magnitude': 'A3 IA-SFFM 高频幅值',
          'ordinal_batch': 'B1 批内排序', 'ordinal_image': 'B2 同图排序', 'iasffm_o2m_t': 'A2 IA-SFFM + O2M 独立头',
          'o2m_t': 'O2M 独立头', 'o2m_t_shared': 'O2M 共享头', 'mal': 'MAL',
          'mal_inner_mpdiou': 'MAL + Inner-MPDIoU', 'hilo_aifi': 'HiLo-AIFI', 'yolov8m': 'YOLOv8m',
          'ema': '④ EMA', 'adcff': '⑤ ADCFF (EMA)', 'adcff_iasffm': '⑥ ADCFF + IA-SFFM',
          'cgd': 'CGD', 'adcff_v2': 'ADCFF v2', 'adcff_v2_iasffm': 'ADCFF v2 + IA-SFFM'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def score_arrays(gt, preds):
    images = {row['id']: i for i, row in enumerate(gt['images'], 1)}
    categories = {row['name']: row['id'] for row in gt['categories']}
    valid_categories = set(categories.values())
    annotations = defaultdict(list)
    detections = defaultdict(list)
    for row in gt['annotations']:
        annotations[row['image_id']].append(row)
    for pred in preds:
        if pred['image_id'] not in images or pred['category_id'] not in valid_categories or not 0 <= pred['score'] <= 1:
            raise ValueError(f'Invalid prediction: {pred}')
        detections[pred['image_id']].append(pred)

    # Same class-agnostic matching and stable score ordering as the archived confusion matrix.
    bg, immature = [], []
    for image_id, group in detections.items():
        truth = annotations[image_id]
        available = set(range(len(truth)))
        for det in sorted(group, key=lambda d: -d['score'])[:100]:
            overlaps = [(_iou_xywh(truth[i]['bbox'], det['bbox']), i) for i in available]
            overlap, index = max(overlaps, key=lambda pair: pair[0], default=(0, None))
            if overlap >= 0.5:
                available.remove(index)
            else:
                bg.append(det['score'])
                if det['category_id'] == categories['immature']:
                    immature.append(det['score'])

    with redirect_stdout(StringIO()):
        coco = COCO()
        coco.dataset = {**gt, 'images': [{**i, 'id': images[i['id']]} for i in gt['images']],
                        'annotations': [{**a, 'image_id': images[a['image_id']]} for a in gt['annotations']]}
        coco.createIndex()
        dt = coco.loadRes([{**p, 'image_id': images[p['image_id']]} for p in preds])
        ev = COCOeval(coco, dt, 'bbox')
        ev.params.areaRng = [ev.params.areaRng[0]]
        ev.params.areaRngLbl = ['all']
        ev.params.maxDets = [100]
        ev.evaluate()
        ev.accumulate()
        precision = ev.eval['precision'][:, :, :, 0, 0]
        if precision.shape != (10, 101, 3) or np.any(precision < 0):
            raise ValueError('Missing classes or invalid IoU grid in validation COCOeval')
        ap_iou = precision.mean(axis=(1, 2))

    tp, fp, n_gt = [], [], 0
    for item in ev.evalImgs:
        if item is None:
            continue
        valid = ~item['dtIgnore'][0].astype(bool)
        scores = np.asarray(item['dtScores'])
        matched = item['dtMatches'][0] > 0
        tp.extend(scores[valid & matched])
        fp.extend(scores[valid & ~matched])
        n_gt += np.count_nonzero(~item['gtIgnore'].astype(bool))
    return [np.sort(a) for a in (tp, fp, bg, immature)], n_gt, ap_iou


def predictions(folder):
    rows = load(folder/'inference/r18_val/predictions.json')
    if folder.name == 'yolov10m':
        assert load(folder/'diagnosis.json')['protocol']['prediction_category_id_offset'] == 1
        for row in rows:
            row['category_id'] -= 1
    return rows


def evaluate(folder, digest):
    if sha256_file(folder / 'val_gt.json') != digest:
        raise ValueError(f'Validation ground truth mismatch: {folder}')
    val = folder / 'inference/r18_val'
    diag = load(folder / 'diagnosis.json')
    if diag['protocol']['split'] != 'val only':
        raise ValueError(f'Unexpected split: {folder}')
    if (folder.name not in ('yolov8m','yolov10m') or (val / 'metrics.json').exists()) and load(val / 'metrics.json')['split'] != 'val':
        raise ValueError(f'Unexpected split: {val}')
    truth = load(folder / 'val_gt.json')
    if len(truth['images']) != 385 or len(truth['annotations']) != 3582:
        raise ValueError(f'Unexpected validation set: {folder}')
    arrays, gt, ap_iou = score_arrays(truth, predictions(folder))
    if not np.allclose([ap_iou.mean(), ap_iou[0]], [diag['whole_coco'][k] for k in ('AP', 'AP50')],
                       rtol=0, atol=1e-8):
        raise ValueError(f'IoU grid and archived validation AP disagree: {folder}')
    tp_scores, fp_scores, bg_scores, _ = arrays
    # Evaluate every distinct saved class-aware score; tied predictions always enter together.
    thresholds = np.unique(np.concatenate(([0.25], tp_scores, fp_scores)))
    tp, fp, bg, imm = [len(a) - np.searchsorted(a, thresholds, side='left') for a in arrays]
    recall = tp / gt
    precision = np.divide(tp, tp + fp, out=np.zeros_like(recall), where=tp + fp > 0)
    f1 = 2 * tp / (gt + tp + fp)
    idx = int(np.searchsorted(thresholds, 0.25))
    micro = diag['overall_point_counts']['micro']
    matrix = diag['confusion']
    bg_row = matrix['matrix'][matrix['labels'].index('background')]
    observed = (gt, tp[idx], fp[idx], bg[idx], imm[idx])
    expected = (micro['GT'], micro['TP'], micro['FP'], sum(bg_row), bg_row[matrix['labels'].index('immature')])
    if observed != expected:
        raise ValueError(f'{folder.name} fixed-point mismatch: {observed} != {expected}')

    points = {}
    def record(key, i):
        points[key] = (thresholds[i], precision[i], recall[i], f1[i], tp[i], fp[i], bg[i], imm[i])

    record('conf=0.25', idx)
    record('最佳 F1', np.flatnonzero(f1 == f1.max())[-1])
    for pct in (80, 85, 87):
        valid = np.flatnonzero(100 * tp >= pct * gt)
        if len(valid):
            record(f'R≥{pct}%', valid[-1])

    bins = np.histogram(bg_scores, bins=[0.25, 0.35, 0.45, 0.60, 1.0])[0]
    if bins.sum() != bg[idx]:
        raise ValueError(f'{folder.name} score bins do not sum to fixed-point unmatched count')
    medians = [np.median(a[a >= 0.25]) if np.any(a >= 0.25) else np.nan for a in (tp_scores, bg_scores)]
    return points, bins, medians, ap_iou


def print_diagnostic_comparison(variants, folders):
    """Summarize the archived diagnostics and the two convergence windows."""
    rows = {}
    convergence = {}
    for variant, folder in zip(variants, folders):
        diag = load(folder / 'diagnosis.json')
        train = folder / {'baseline': 'runs/train', 'yolov8m': 'runs'}.get(variant, 'train')
        history = parse_results_csv(train / folder.name / 'results.csv')
        map_key = 'metrics/mAP50-95(B)'
        best = max(range(len(history)), key=lambda i: (float(history[i][map_key]), i))
        early = history[max(0, best - 9):best + 1]
        late = history[-10:]
        windows = [mean(float(row[key]) for row in window) for key in ('val/cls_loss', map_key)
                   for window in (early, late)]
        convergence[variant] = (history[best]['epoch'], history[-1]['epoch'], *windows)
        whole = diag['whole_coco']
        micro = diag['overall_point_counts']['micro']
        values = {'P@0.25': micro['P'], 'R@0.25': micro['R'], 'AP50': whole['AP50'], 'AP50–95': whole['AP']}
        for light in ('人工光', '微弱光', '自然光', '钠黄光'):
            values[light] = diag['lights'][light]['coco']['AP']
        if 'sodium_ripe_ap' in diag:
            values['钠黄光 ripe'] = diag['sodium_ripe_ap']
        else:
            values['钠黄光 ripe'] = _sodium_ripe_ap(load(folder / 'val_gt.json'),
                                                 load(folder / 'inference/r18_val/predictions.json'))
        for cls in ('immature', 'half', 'ripe'):
            values[cls] = diag['categories'][cls]['AP']
        for size in ('S', 'M', 'L'):
            values['AP_' + size] = whole['AP_' + size]
        rows[variant] = values

    print('\n## 总体与子集指标（%）\n')
    print('|指标|' + '|'.join(LABELS[v] for v in variants) + '|')
    print('|---|' + '---:|' * len(variants))
    for k in rows['baseline']:
        print('|' + k + '|' + '|'.join(f'{100 * rows[v][k]:.2f}' for v in variants) + '|')
    print('\n## 收敛窗口\n')
    print('以训练 CSV 中验证 mAP50–95 的峰值定位最佳轮（同分取末轮）。窗口截至最佳轮，包含该轮。'
          '曲线取训练器原始值，汇总 AP 由 best.pt 的 val 预测按 COCOeval 计算。各损失定义不同，只比较组内趋势。\n')
    print('|模型|峰值轮 / 停止轮|val/cls_loss 截至峰值10轮 → 末10轮|验证 mAP50–95 同窗口 (%)|')
    print('|---|---:|---:|---:|')
    for v, (best, last, c1, c2, a1, a2) in convergence.items():
        print(f'|{LABELS[v]}|{best} / {last}|{c1:.4f} → {c2:.4f}|{100*a1:.2f} → {100*a2:.2f}|')

    if 'cgd' in rows:
        delta = rows['cgd']['AP50–95'] - rows['baseline']['AP50–95']
        print(f'\nCGD 相对固定基线的总体 AP 变化为 {delta*100:+.2f} 个百分点。')
    if {'dysample', 'cgd', 'adcff_v2'} <= rows.keys():
        joint, top, bottom, base = [rows[v]['AP50–95'] for v in ('adcff_v2', 'dysample', 'cgd', 'baseline')]
        interaction = joint - top - bottom + base
        print(f'组合相对 DySample 为 {100*(joint-top):+.2f} 个百分点，相对 CGD 为 {100*(joint-bottom):+.2f} 个百分点。'
              f'加法交互项为 {100*interaction:+.2f} 个百分点。')
        higher = [k for k in rows['dysample'] if rows['adcff_v2'][k] > rows['dysample'][k]]
        others = [k for k in rows['dysample'] if k not in higher]
        print('相对 DySample 提高的指标：' + ('、'.join(higher) or '无') + '。'
              '持平或下降的指标：' + ('、'.join(others) or '无') + '。以上为单种子验证结果。')
    return rows, convergence


def print_s31(rows, convergence, results):
    """Compare each complete run with R18, plus the two within-family contrasts."""
    completed = [v for v in S31 if v in rows]
    print('\n## 3.1 候选分析\n')
    print(f'已完成 {len(completed)}/{len(S31)} 组。仅用 seed=0 的验证集结果筛选。'
          '以总体 AP50–95 排序，同时核查高 IoU 定位、钠黄光、误报和后期回落。'
          '下表 AP 和 F1 变化单位为百分点，FP 为个数，负值表示减少。\n')
    print('|实验减参照|ΔAP|ΔAP85|ΔAP90|ΔAP95|Δ钠黄光 ripe|Δsmall|Δ最佳 F1|ΔFP@R85|')
    print('|---|' + '---:|' * 8)
    pairs = [(v, 'baseline') for v in completed]
    for a, b in (('o2m_t', 'o2m_t_shared'), ('mal_inner_mpdiou', 'mal')):
        if a in rows and b in rows:
            pairs.append((a, b))
    for a, b in pairs:
        pa, pb = results[a][0], results[b][0]
        fp = f"{pa['R≥85%'][5]-pb['R≥85%'][5]:+d}" if 'R≥85%' in pa and 'R≥85%' in pb else '未达标'
        values = [rows[a]['AP50–95'] - rows[b]['AP50–95'], *(results[a][3] - results[b][3])[-3:],
                  rows[a]['钠黄光 ripe'] - rows[b]['钠黄光 ripe'], rows[a]['AP_S'] - rows[b]['AP_S'],
                  pa['最佳 F1'][3] - pb['最佳 F1'][3]]
        print(f'|{LABELS[a]} − {LABELS[b]}|' + '|'.join(f'{100*x:+.2f}' for x in values) + f'|{fp}|')
    print('\n峰值至末段的变化采用上述两个 10 轮窗口。分类损失上升并伴随验证 AP 下降提示后期泛化回落。'
          '早停更晚或分类损失更低，单独看都不能证明过拟合缓解。\n')
    for v in ['baseline', *completed]:
        best, last, c1, c2, a1, a2 = convergence[v]
        change = '两项同时恶化' if c2 > c1 and a2 < a1 else '没有同时恶化'
        print(f'- {LABELS[v]} 第 {best} 轮达峰，第 {last} 轮结束，分类损失变化 {100*(c2/c1-1):+.1f}%，'
              f'验证 AP 变化 {100*(a2-a1):+.2f} 个百分点，{change}。')
    for a, b in pairs:
        if a not in ('o2m_t', 'o2m_t_shared', 'mal_inner_mpdiou'):
            continue
        high = (results[a][3] - results[b][3])[-3:]
        outcome = '均提升' if np.all(high > 0) else '均未提升' if np.all(high <= 0) else '有升有降'
        print(f'\n{LABELS[a]} 相对 {LABELS[b]} 在 IoU 0.85、0.90、0.95 三档{outcome}。')
    if len(completed) < len(S31):
        print('\n其余组完成后再作最终筛选。')
        return
    ranked = sorted(completed, key=lambda v: rows[v]['AP50–95'], reverse=True)
    winner = ranked[0]
    print('\n按总体 AP 排名为 ' + '、'.join(f"{LABELS[v]}（{100*rows[v]['AP50–95']:.2f}%）" for v in ranked) + '。')
    if rows[winner]['AP50–95'] > rows['baseline']['AP50–95']:
        print(f'\n首选 {LABELS[winner]} 做第二种子复核，稳定后再与 IA-SFFM 组合。'
              '组合增益仍须独立实验验证。')
    else:
        print('\n五组均未超过 R18，本轮不推荐直接叠加 IA-SFFM。')
    rejected = [LABELS[v] for v in ranked if rows[v]['AP50–95'] <= rows['baseline']['AP50–95']]
    if rejected:
        print('\n按总体 AP 目标暂不进入组合阶段的方案为' + '、'.join(rejected) + '。')
    print('\n以上为单种子筛选，未估计随机种子间的方差。两种 O2M 同时改变候选选择及内容映射，'
          '差异不能单独归因于监督冲突。')


def print_phase1(rows, convergence, results, folders):
    """Compare each change to its own controls. Preserve fixed-threshold errors alongside matched recall."""
    completed = [v for v in PHASE1 if v in rows]
    notes = {
        'iasffm_dysample': '只替换第 11、16 层上采样，保留原下采样。检验 IA-SFFM 与 DySample 对小目标的互补性。',
        'iasffm_magnitude': '只把通道描述量改为高频系数绝对值的均值，重构保留符号。检验正负响应抵消的影响。',
        'ordinal_batch': '对最后一层匹配的正样本做批内相邻成熟度排序，检验额外顺序监督。',
        'ordinal_image': '限同图配对，与 B1 比较，检验共享光照和背景时的相邻成熟度排序。',
        'iasffm_o2m_t': '在 IA-SFFM 上增加独立选框的 O2M 辅助分支，450 查询、k=4，仅训练时启用。',
    }
    controls = {'iasffm_dysample': ['iasffm', 'dysample'], 'iasffm_magnitude': ['iasffm'],
                'ordinal_batch': [], 'ordinal_image': ['ordinal_batch'], 'iasffm_o2m_t': ['iasffm', 'o2m_t']}
    matrices = {v: np.asarray(load(f / 'diagnosis.json')['confusion']['matrix']) for v, f in folders.items()}
    def errors(v):
        m = matrices[v]
        return np.array([m[0, 1] + m[1, 0], m[1, 2] + m[2, 1], m[:3, 3].sum()])
    print(f'\n## 第一阶段消融分析（已完成 {len(completed)}/{len(PHASE1)}）\n')
    print('仅用 seed=0 进行初筛。AP 变化以百分点计，错误变化以框计。相邻误判为两个方向之和，'
          '漏检取混淆矩阵背景列，均使用 conf≥0.25，需同时检查召回和同召回误报。'
          '组合交互量为组合 AP 减两个单模块 AP 再加基线 AP，单次正值不能证明稳定协同。')
    print('\n验证集按原图框面积划分，小、中、大目标分别有 383、3119、80 个。大目标中有 67 个来自钠黄光，'
          '应结合钠黄光 AP 解读 AP_L，不能从大目标一项推断普遍的尺度收益。')
    for v in completed:
        print(f'\n### {LABELS[v]}\n\n{notes[v]}')
        if v.startswith('ordinal_'):
            print('权重 0.1，间隔 0.5。两个相邻类别边界分别使用同图有效对数作预算，'
                  'B1 从全批对应边界中无放回取样，允许同图。B2 使用所有同图对。无同图对时均跳过该边界。')
        print('\n|参照|ΔAP|Δ小目标|Δ自然光|Δ钠黄光|Δ钠黄光 ripe|Δhalf|Δripe|ΔAP90|Δ误判 未熟↔半熟|Δ误判 半熟↔成熟|Δ漏检|ΔFP@R85|')
        print('|---|' + '---:|' * 12)
        for ref in ['baseline', *controls[v], 'yolov8m']:
            if ref not in rows:
                continue
            diffs = [rows[v][k] - rows[ref][k] for k in ('AP50–95', 'AP_S', '自然光', '钠黄光', '钠黄光 ripe', 'half', 'ripe')]
            diffs.append(results[v][3][-2] - results[ref][3][-2])
            p, q = results[v][0].get('R≥85%'), results[ref][0].get('R≥85%')
            fp = f'{p[5]-q[5]:+d}' if p and q else '未达标'
            print(f'|{LABELS[ref]}|' + '|'.join(f'{100*d:+.2f}' for d in diffs) + '|' +
                  '|'.join(f'{d:+d}' for d in errors(v) - errors(ref)) + f'|{fp}|')
        if len(controls[v]) == 2 and set(controls[v]) <= rows.keys():
            a, b = controls[v]
            ap = [rows[k]['AP50–95'] for k in (v, a, b, 'baseline')]
            print(f'\n组合交互量 {100*(ap[0]-ap[1]-ap[2]+ap[3]):+.2f} 个百分点，'
                  f'相对较强单模块 {100*(ap[0]-max(ap[1:3])):+.2f} 个百分点。')
        best, last, c1, c2, a1, a2 = convergence[v]
        flag = '两项同时恶化，提示后期泛化回落。' if c2 > c1 and a2 < a1 else '未见两项同时恶化。'
        print(f'\n第 {best} 轮达峰，第 {last} 轮结束。两个窗口间验证分类损失变化 {100*(c2/c1-1):+.1f}%，'
              f'训练器验证 mAP50–95 变化 {100*(a2-a1):+.2f} 个百分点。{flag}')
        primary = next((k for k in controls[v] if k in rows), 'baseline')
        delta = errors(v) - errors(primary)
        outcome = '提高' if rows[v]['AP50–95'] > rows[primary]['AP50–95'] else '未提高'
        print(f'\n相对 {LABELS[primary]}，总体 AP {outcome}，相邻误判总数变化 {sum(delta[:2]):+d}，'
              f'漏检变化 {delta[2]:+d}。单次验证的差值可能受场景构成和随机训练波动影响。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT.parent / 'experiments' / BASE)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs_ch3')
    parser.add_argument('--variants', nargs='+', choices=[k for k in LABELS if k != 'baseline'], default=VARIANTS)
    parser.add_argument('--details', action='store_true', help='Include convergence, subgroup AP, and CGD interaction')
    args = parser.parse_args()
    variants = ['baseline', *args.variants]
    labels = [LABELS[v] for v in variants]
    folders = [args.baseline] + [args.baseline.parent / 'yolo_comparison_v2/yolov8m' if v == 'yolov8m'
                                 else args.runs / f'r18_{v}_baseline_seed0' for v in args.variants]
    digest = sha256_file(args.baseline / 'val_gt.json')
    results = [evaluate(folder, digest) for folder in folders]
    print('# R18 验证集置信度与误报复核\n')
    print(f'tomato_clean_v2，385 张、3582 个框。各组 val_gt.json 的 SHA256 一致（{digest}），'
          '各组固定阈值计数均通过归档自检。\n')
    options = ' --variants ' + ' '.join(args.variants) + (' --details' if args.details else '')
    print(f'从仓库根目录运行 `python -m experiments_ch3.compare_val_thresholds{options}`。P、R、F1 为三类 micro。'
          '同类别 TP/FP 使用 COCOeval，IoU=0.50，每图每类最多 100 个预测。未匹配预测使用原混淆矩阵的'
          '跨类别贪心匹配，每图最多 100 个。两种 FP 分别计数。\n')
    print('比较使用已保存的不同预测分数，同分同时纳入。最佳 F1 并列取较高阈值。'
          '给定召回目标取仍达标的最高阈值，以实际 R 核对可比性。判定时先比较同召回总 FP 和未匹配数，'
          '再用固定 0.25 下的分箱差值定位额外预测的分数区间。阈值在同一验证集选择，结论为描述性。')
    if args.details:
        rows, convergence = print_diagnostic_comparison(variants, folders)
        print('\n## 分 IoU 的 COCO AP（%）\n\n|模型|' + '|'.join(f'{i / 100:.2f}' for i in range(50, 100, 5)) + '|')
        print('|---|' + '---:|' * 10)
        for label, result in zip(labels, results):
            print('|' + label + '|' + '|'.join(f'{a*100:.2f}' for a in result[3]) + '|')
    for key in ('conf=0.25', '最佳 F1', 'R≥80%', 'R≥85%', 'R≥87%'):
        print(f'\n## {key}\n\n|组别|conf|P (%)|R (%)|F1 (%)|TP|总 FP|未匹配|其中报 immature|')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for name, (points, _, _, _) in zip(labels, results):
            if key not in points:
                print(f'|{name}|未达标|—|—|—|—|—|—|—|')
                continue
            conf, p, r, f1, tp, fp, bg, imm = points[key]
            print(f'|{name}|{conf:.5f}|{100*p:.2f}|{100*r:.2f}|{100*f1:.2f}|{tp}|{fp}|{bg}|{imm}|')
    print('\n## 未匹配预测的分数分布\n\n|组别|[0.25,0.35)|[0.35,0.45)|[0.45,0.60)|[0.60,1.00]|TP 中位分|未匹配中位分|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name, (_, bins, medians, _) in zip(labels, results):
        cells = [name, *map(str, bins), *(f'{v:.3f}' for v in medians)]
        print('|' + '|'.join(cells) + '|')
    print('\n两类中位数均仅使用分数 ≥0.25 的预测。')
    if args.details and set(PHASE1).intersection(variants):
        print_phase1(rows, convergence, dict(zip(variants, results)), dict(zip(variants, folders)))
    elif args.details and set(S31).intersection(variants):
        print_s31(rows, convergence, dict(zip(variants, results)))


if __name__ == '__main__':
    main()
