"""Shared val-only COCO evaluation, diagnosis reporting, and provenance helpers for tomato_clean_v2.

Strict data discipline: this module ONLY evaluates the validation split (`val`).
The test split (`test`) remains sealed until all Chapter 3 design decisions are frozen.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset_v2(dataset_dir: Path, data_yaml: Path) -> dict:
    """Assert frozen tomato_clean_v2 manifest integrity and zero cross-split hash leakage."""
    verify_path = dataset_dir / 'verification.json'
    if not verify_path.is_file():
        raise FileNotFoundError(f'Missing dataset verification.json: {verify_path}')
    verify = json.loads(verify_path.read_text(encoding='utf-8'))
    manifest_path = dataset_dir / 'manifest.csv'
    if manifest_path.is_file() and 'manifest_sha256' in verify:
        actual_manifest = sha256_file(manifest_path)
        if actual_manifest != verify['manifest_sha256']:
            raise AssertionError(f'manifest.csv SHA256 mismatch: {actual_manifest} != {verify["manifest_sha256"]}')
    if 'yaml_sha256' in verify:
        actual_yaml = sha256_file(data_yaml)
        if actual_yaml != verify['yaml_sha256']:
            raise AssertionError(f'dataset yaml SHA256 mismatch: {actual_yaml} != {verify["yaml_sha256"]}')
    cross_split = verify.get('cross_split', {})
    if not cross_split or any(x != {'strict': 0, 'loose': 0} for x in cross_split.values()):
        raise AssertionError(f'Cross-split hash check failed: {cross_split}')
    return verify


def _iou_xywh(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return inter / (aw * ah + bw * bh - inter + 1e-12)


def _sodium_ripe_ap(gt_raw: dict, preds_raw: list[dict]) -> float | None:
    image_ids = {
        img['id']: idx
        for idx, img in enumerate(gt_raw['images'], 1)
        if Path(img['file_name']).stem.startswith('钠黄光_')
    }
    ripe_id = next(cat['id'] for cat in gt_raw['categories'] if cat['name'] == 'ripe')
    sub_gt = {
        'info': gt_raw.get('info', {}),
        'images': [{**img, 'id': image_ids[img['id']]} for img in gt_raw['images'] if img['id'] in image_ids],
        'categories': gt_raw['categories'],
        'annotations': [
            {**row, 'image_id': image_ids[row['image_id']]}
            for row in gt_raw['annotations']
            if row['image_id'] in image_ids and row['category_id'] == ripe_id
        ],
    }
    sub_preds = [
        {**row, 'image_id': image_ids[row['image_id']]}
        for row in preds_raw
        if row['image_id'] in image_ids and row['category_id'] == ripe_id
    ]
    if not sub_gt['annotations']:
        return None
    if not sub_preds:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = sub_gt
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(sub_preds), 'bbox')
        ev.params.catIds = [ripe_id]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    val = float(ev.stats[0])
    return None if val < 0 else val


def evaluate_val_predictions(gt_json_path: Path, pred_json_path: Path, out_json_path: Path) -> dict:
    """Replicate exact pycocotools + lighting + maturity + scale + confusion diagnosis protocol."""
    gt_raw = json.loads(Path(gt_json_path).read_text(encoding='utf-8'))
    preds_raw = json.loads(Path(pred_json_path).read_text(encoding='utf-8'))
    sodium_ripe = _sodium_ripe_ap(gt_raw, preds_raw)

    g = json.loads(json.dumps(gt_raw))
    predictions = json.loads(json.dumps(preds_raw))
    mapping = {x['id']: i + 1 for i, x in enumerate(g['images'])}
    for r in predictions:
        if r['image_id'] not in mapping:
            raise ValueError(f'prediction ID mismatch: {r["image_id"]}')
    for x in g['images']:
        x['original_id'] = x['id']
        x['id'] = mapping[x['id']]
    for x in g['annotations']:
        x['image_id'] = mapping[x['image_id']]
    for x in predictions:
        x['image_id'] = mapping[x['image_id']]

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = g
        coco.createIndex()
        if predictions:
            dt = coco.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**g, 'annotations': []}
            dt.createIndex()
        names = {c['id']: c['name'] for c in g['categories']}
        imgs = {x['id']: x for x in g['images']}

        def run(img_ids):
            ev = COCOeval(coco, dt, 'bbox')
            ev.params.imgIds = img_ids
            ev.params.maxDets = [1, 10, 100]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            return ev

        def mean_valid(arr):
            arr = np.asarray(arr)
            arr = arr[arr >= 0]
            return float(arr.mean()) if arr.size else None

        def extract(ev):
            keys = ['AP', 'AP50', 'AP75', 'AP_S', 'AP_M', 'AP_L', 'AR1', 'AR10', 'AR100', 'AR_S', 'AR_M', 'AR_L']
            return {k: (None if v < 0 else float(v)) for k, v in zip(keys, ev.stats)}

        ids = list(imgs)
        all_ev = run(ids)
        whole = extract(all_ev)
        lights = {}
        groups = defaultdict(list)
        for im in imgs.values():
            groups[Path(im['file_name']).stem.rsplit('_', 1)[0]].append(im['id'])
        for light, subset in sorted(groups.items()):
            lights[light] = {'images': len(subset), 'coco': extract(run(subset))}

        categories = {}
        for i, c in enumerate(all_ev.params.catIds):
            pr = all_ev.eval['precision']
            categories[names[c]] = {
                'gt': sum(a['category_id'] == c for a in g['annotations']),
                'AP': mean_valid(pr[:, :, i, 0, 2]),
                'AP50': mean_valid(pr[0, :, i, 0, 2]),
            }

        def counts(ev):
            out_c = defaultdict(Counter)
            for e in ev.evalImgs:
                if e is None or e['aRng'] != ev.params.areaRng[0] or e['maxDet'] != 100:
                    continue
                cname = names[e['category_id']]
                scores = np.asarray(e['dtScores'])
                valid = (scores >= 0.25) & (~np.asarray(e['dtIgnore'][0], dtype=bool))
                tp = int(((np.asarray(e['dtMatches'][0]) > 0) & valid).sum())
                fp = int(((np.asarray(e['dtMatches'][0]) == 0) & valid).sum())
                gt_n = int((~np.asarray(e['gtIgnore'], dtype=bool)).sum())
                out_c[cname].update(tp=tp, fp=fp, gt=gt_n)

            def pack(c):
                tp, fp, gt_n = c['tp'], c['fp'], c['gt']
                return {
                    'TP': tp,
                    'FP': fp,
                    'FN': gt_n - tp,
                    'GT': gt_n,
                    'P': tp / (tp + fp) if (tp + fp) else None,
                    'R': tp / gt_n if gt_n else None,
                }

            packed = {k: pack(v) for k, v in out_c.items()}
            tot = Counter()
            for v in packed.values():
                tot.update(tp=v['TP'], fp=v['FP'], gt=v['GT'])
            return {'micro': pack(tot), 'per_class': packed}

        class_counts = counts(all_ev)
        for cname in categories:
            categories[cname].update(class_counts['per_class'][cname])
        for light, subset in sorted(groups.items()):
            lights[light]['point_counts'] = counts(run(subset))

    # Class-agnostic greedy IoU matching for confusion matrix (exact match with baseline evaluate.py)
    annotations = defaultdict(list)
    dets = defaultdict(list)
    for a in g['annotations']:
        annotations[a['image_id']].append(a)
    for d in predictions:
        if d['score'] >= 0.25:
            dets[d['image_id']].append(d)

    mat = np.zeros((4, 4), dtype=int)
    miss = defaultdict(Counter)
    errors = []
    for image_id in ids:
        gt_list = annotations[image_id]
        ds = sorted(dets[image_id], key=lambda x: -x['score'])[:100]
        avail = set(range(len(gt_list)))
        light = Path(imgs[image_id]['file_name']).stem.rsplit('_', 1)[0]
        for d in ds:
            best = max(avail, key=lambda idx: _iou_xywh(gt_list[idx]['bbox'], d['bbox'])) if avail else None
            if best is not None and _iou_xywh(gt_list[best]['bbox'], d['bbox']) >= 0.5:
                a = gt_list[best]
                avail.remove(best)
                mat[a['category_id'], d['category_id']] += 1
                if a['category_id'] != d['category_id']:
                    errors.append({
                        'image': imgs[image_id]['file_name'],
                        'type': 'misclassification',
                        'true': names[a['category_id']],
                        'pred': names[d['category_id']],
                        'iou': _iou_xywh(a['bbox'], d['bbox']),
                        'score': d['score'],
                        'gt_bbox': a['bbox'],
                    })
            else:
                mat[3, d['category_id']] += 1
        for idx in avail:
            a = gt_list[idx]
            mat[a['category_id'], 3] += 1
            area = a['area']
            size = 'small' if area < 32 ** 2 else 'medium' if area < 96 ** 2 else 'large'
            miss[light][names[a['category_id']] + '_' + size] += 1
            errors.append({
                'image': imgs[image_id]['file_name'],
                'type': 'unmatched_gt',
                'true': names[a['category_id']],
                'size': size,
                'gt_bbox': a['bbox'],
            })

    out = {
        'protocol': {
            'split': 'val only',
            'predictions_floor': 0.001,
            'report_confidence': 0.25,
            'iou': 0.5,
            'max_dets': 100,
            'pr': 'COCOeval class-aware matches, fixed threshold; micro aggregated across classes',
            'confusion': 'class-agnostic score-ordered greedy IoU >= 0.5; rows GT, columns prediction',
            'scale': 'COCO original image bbox area <32^2, 32^2..96^2, >=96^2 pixels',
        },
        'whole_coco': whole,
        'sodium_ripe_ap': sodium_ripe,
        'overall_point_counts': class_counts,
        'lights': lights,
        'categories': categories,
        'confusion': {'labels': list(names.values()) + ['background'], 'matrix': mat.tolist()},
        'unmatched_gt_by_light_class_size': {k: dict(v) for k, v in miss.items()},
        'errors': errors,
    }
    Path(out_json_path).write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n',
        encoding='utf-8',
    )
    return out


def parse_results_csv(csv_path: Path) -> list[dict]:
    with Path(csv_path).open(encoding='utf-8') as f:
        rows = [{k.strip(): v.strip() for k, v in row.items() if k} for row in csv.DictReader(f)]
    return rows


def write_diagnosis_markdown(
    exp_name: str,
    diag: dict,
    results_csv: Path,
    out_md: Path,
    baseline_ref: dict | None = None,
) -> None:
    """Write a concise thesis-ready validation diagnosis markdown file."""
    def pct(v):
        return '—' if v is None else f'{v * 100:.2f}%'

    history = parse_results_csv(results_csv)
    best_row = max(history, key=lambda r: (float(r['metrics/mAP50-95(B)']), int(float(r['epoch']))))
    best_ep = int(float(best_row['epoch']))
    last_row = history[-1]
    last_ep = int(float(last_row['epoch']))

    # 10-epoch windows ending at best_ep and last_ep
    best_idx = max(0, best_ep - 1)
    win_best = history[max(0, best_idx - 9): best_idx + 1]
    win_last = history[max(0, len(history) - 10):]
    cls_best10 = mean(float(r['val/cls_loss']) for r in win_best)
    cls_last10 = mean(float(r['val/cls_loss']) for r in win_last)
    map_best10 = mean(float(r['metrics/mAP50-95(B)']) for r in win_best)
    map_last10 = mean(float(r['metrics/mAP50-95(B)']) for r in win_last)

    whole = diag['whole_coco']
    micro = diag['overall_point_counts']['micro']
    sodium_ripe_r = diag['lights'].get('钠黄光', {}).get('point_counts', {}).get('per_class', {}).get('ripe', {}).get('R')

    lines = [
        f'# {exp_name} 验证集诊断（tomato_clean_v2）',
        '',
        '仅评估 `val`（385 幅 / 3 582 框）；`test` 严格封存未推理。AP/AR 使用 `pycocotools` COCOeval；P/R 为 `conf≥0.25, IoU=0.5` 固定点统计。',
        '',
        '## 总体与收敛概览',
        '',
        '|指标|数值|',
        '|---|---:|',
        f'|完成轮数 / 最佳轮|{last_ep} / {best_ep}|',
        f'|COCO AP50|{pct(whole["AP50"])}|',
        f'|COCO AP50–95|{pct(whole["AP"])}|',
        f'|钠黄光 AP50–95|{pct(diag["lights"].get("钠黄光", {}).get("coco", {}).get("AP"))}|',
        f'|钠黄光 ripe AP50–95 / R|{pct(diag.get("sodium_ripe_ap"))} / {pct(sodium_ripe_r)}|',
        f'|固定点 P / R (@0.25)|{pct(micro["P"])} / {pct(micro["R"])}|',
        f'|总背景误报 FP|{sum(diag["confusion"]["matrix"][3])}|',
        f'|最佳前10轮 → 末10轮 val/cls_loss|{cls_best10:.4f} → {cls_last10:.4f}|',
        f'|最佳前10轮 → 末10轮 mAP50–95|{pct(map_best10)} → {pct(map_last10)}|',
        '',
    ]

    if baseline_ref:
        lines += [
            '## 与固定 R18 基线对照（`r18_tomato_clean_v2_e150_p40_seed0`）',
            '',
            '|模型|AP50|AP50–95|钠黄光 AP50–95|small AP|ripe AP50–95|',
            '|---|---:|---:|---:|---:|---:|',
            f'|Baseline R18 (e150_p40_seed0)|{baseline_ref["AP50"]}|{baseline_ref["AP"]}|{baseline_ref["sodium_AP"]}|{baseline_ref["AP_S"]}|{baseline_ref["ripe_AP"]}|',
            f'|{exp_name}|{pct(whole["AP50"])}|{pct(whole["AP"])}|{pct(diag["lights"].get("钠黄光", {}).get("coco", {}).get("AP"))}|{pct(whole["AP_S"])}|{pct(diag["categories"]["ripe"]["AP"])}|',
            '',
        ]

    lines += [
        '## 分光照',
        '',
        '|光照|图片|GT|P|R|AP50|AP50–95|FN|',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for k, v in diag['lights'].items():
        c = v['point_counts']['micro']
        a = v['coco']
        lines.append(f"|{k}|{v['images']}|{c['GT']}|{pct(c['P'])}|{pct(c['R'])}|{pct(a['AP50'])}|{pct(a['AP'])}|{c['FN']}|")

    lines += [
        '',
        '## 分成熟度',
        '',
        '|类别|GT|P|R|AP50|AP50–95|FN|',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for k, v in diag['categories'].items():
        lines.append(f"|{k}|{v['GT']}|{pct(v['P'])}|{pct(v['R'])}|{pct(v['AP50'])}|{pct(v['AP'])}|{v['FN']}|")

    lines += [
        '',
        '## 混淆矩阵（行真值，列预测）',
        '',
        '|真值\\预测|immature|half|ripe|background|',
        '|---|---:|---:|---:|---:|',
    ]
    for label, row in zip(diag['confusion']['labels'], diag['confusion']['matrix']):
        lines.append('|' + label + '|' + '|'.join(str(x) for x in row) + '|')

    lines += [
        '',
        '## COCO 原图尺度',
        '',
        '|尺度|AP50–95|AR100|',
        '|---|---:|---:|',
    ]
    for label, key in [('small', 'S'), ('medium', 'M'), ('large', 'L')]:
        lines.append(f"|{label}|{pct(whole['AP_' + key])}|{pct(whole['AR_' + key])}|")

    matrix = diag['confusion']['matrix']
    lines.extend([
        '', '## 简要分析', '',
        f"同一验证集上，总体 AP 相对 R18 基线变化 {100*whole['AP']-71.02:+.2f} 个百分点，相对 YOLOv8m 变化 {100*whole['AP']-72.76:+.2f} 个百分点。",
        f"钠黄光 AP 为 {pct(diag['lights']['钠黄光']['coco']['AP'])}（基线 58.70%），钠黄光 ripe AP 为 {pct(diag['sodium_ripe_ap'])}（基线 53.32%）。",
        f"half 判为 ripe 有 {matrix[1][2]} 个（基线 55），ripe 判为 half 有 {matrix[2][1]} 个（基线 74）。",
        f"small AP 为 {pct(whole['AP_S'])}（基线 39.99%），自然光漏检 {diag['lights']['自然光']['point_counts']['micro']['FN']} 个（基线 216）。",
        f"类无关混淆矩阵的 background 行共有 {sum(matrix[3])} 个预测（基线 1167）。该行表示未匹配到真值的预测，含定位和标注因素。",
        '以上为固定验证集上的单种子比较。自然光统计覆盖全部自然光图像，未单独定义密集子集。'
    ])

    Path(out_md).write_text('\n'.join(lines) + '\n', encoding='utf-8')
