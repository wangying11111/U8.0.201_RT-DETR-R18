"""Compare operating points from the six frozen tomato_clean_v2 validation runs."""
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
LABELS = {'baseline': '① R18', 'iasffm': '② IA-SFFM', 'dysample': '③ DySample',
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
        ev.params.iouThrs = np.array([0.5])
        ev.params.areaRng = [ev.params.areaRng[0]]
        ev.params.areaRngLbl = ['all']
        ev.params.maxDets = [100]
        ev.evaluate()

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
    return [np.sort(a) for a in (tp, fp, bg, immature)], n_gt


def evaluate(folder, digest):
    if sha256_file(folder / 'val_gt.json') != digest:
        raise ValueError(f'Validation ground truth mismatch: {folder}')
    val = folder / 'inference/r18_val'
    if load(val / 'metrics.json')['split'] != 'val':
        raise ValueError(f'Unexpected split: {val}')
    truth = load(folder / 'val_gt.json')
    if len(truth['images']) != 385 or len(truth['annotations']) != 3582:
        raise ValueError(f'Unexpected validation set: {folder}')
    arrays, gt = score_arrays(truth, load(val / 'predictions.json'))
    tp_scores, fp_scores, bg_scores, _ = arrays
    # Evaluate every distinct saved class-aware score; tied predictions always enter together.
    thresholds = np.unique(np.concatenate(([0.25], tp_scores, fp_scores)))
    tp, fp, bg, imm = [len(a) - np.searchsorted(a, thresholds, side='left') for a in arrays]
    recall = tp / gt
    precision = np.divide(tp, tp + fp, out=np.zeros_like(recall), where=tp + fp > 0)
    f1 = 2 * tp / (gt + tp + fp)
    idx = int(np.searchsorted(thresholds, 0.25))
    diag = load(folder / 'diagnosis.json')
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
    return points, bins, medians


def print_diagnostic_comparison(variants, folders):
    """Summarize the archived diagnostics and the two convergence windows."""
    rows = {}
    convergence = {}
    for variant, folder in zip(variants, folders):
        diag = load(folder / 'diagnosis.json')
        train = folder / 'runs/train' if variant == 'baseline' else folder / 'train'
        history = parse_results_csv(train / folder.name / 'results.csv')
        map_key = 'metrics/mAP50-95(B)'
        best = max(range(len(history)), key=lambda i: float(history[i][map_key]))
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
    print('|模型|最佳轮 / 停止轮|val/cls_loss 最佳前10轮 → 末10轮|验证 mAP50–95 同窗口 (%)|')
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT.parent / 'experiments' / BASE)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs_ch3')
    parser.add_argument('--variants', nargs='+', choices=[k for k in LABELS if k != 'baseline'], default=VARIANTS)
    parser.add_argument('--details', action='store_true', help='Include convergence, subgroup AP, and CGD interaction')
    args = parser.parse_args()
    variants = ['baseline', *args.variants]
    labels = [LABELS[v] for v in variants]
    folders = [args.baseline] + [args.runs / f'r18_{v}_baseline_seed0' for v in args.variants]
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
        print_diagnostic_comparison(variants, folders)
    for key in ('conf=0.25', '最佳 F1', 'R≥80%', 'R≥85%', 'R≥87%'):
        print(f'\n## {key}\n\n|组别|conf|P (%)|R (%)|F1 (%)|TP|总 FP|未匹配|其中报 immature|')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for name, (points, _, _) in zip(labels, results):
            if key not in points:
                print(f'|{name}|未达标|—|—|—|—|—|—|—|')
                continue
            conf, p, r, f1, tp, fp, bg, imm = points[key]
            print(f'|{name}|{conf:.5f}|{100*p:.2f}|{100*r:.2f}|{100*f1:.2f}|{tp}|{fp}|{bg}|{imm}|')
    print('\n## 未匹配预测的分数分布\n\n|组别|[0.25,0.35)|[0.35,0.45)|[0.45,0.60)|[0.60,1.00]|TP 中位分|未匹配中位分|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name, (_, bins, medians) in zip(labels, results):
        cells = [name, *map(str, bins), *(f'{v:.3f}' for v in medians)]
        print('|' + '|'.join(cells) + '|')
    print('\n两类中位数均仅使用分数 ≥0.25 的预测。')


if __name__ == '__main__':
    main()
