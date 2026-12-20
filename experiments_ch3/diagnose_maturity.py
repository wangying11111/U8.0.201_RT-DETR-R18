"""Val-only deep maturity & medium-target diagnostic script for Chapter 3 (COMS / FR-CRR).

Strictly evaluates the frozen `tomato_clean_v2` validation split (385 images / 3,582 GT boxes).
Never touches the sealed `test` split.

Reports for each experiment directory:
  1. Overall COCO AP50, AP50-95, AP_S, AP_M, AP_L, sodium-light AP, sodium-light ripe AP
  2. Medium-target (32^2 <= area < 96^2) per-class AP (immature / half / ripe)
  3. Medium-target IoU breakdown (AP_M@50, AP_M@75, AP_M@90, AP_M@95)
  4. Class-agnostic Medium AP (`useCats=0`) and classification gap (`useCats=0` minus `useCats=1`)
  5. Medium-target class-agnostic greedy 1-to-1 confusion matrix (conf>=0.25, IoU>=0.50):
     adjacent errors (immature<->half, half<->ripe), non-adjacent errors (immature<->ripe),
     and discrete ordinal maturity MAE on matched positives (immature=0.0, half=0.5, ripe=1.0)
  6. Equal-recall operating points (Best F1, FP@R80%, FP@R85%, FP@R87%) matching compare_val_thresholds.py
  7. Training convergence metrics from results.csv (best_epoch/total, cls_min_epoch, cls_rebound_pct)
  8. Optional (--eval-coms-ckpt): offline evaluation of the saved COMS head on val images to measure
     continuous visual maturity MAE and entropy-filtered selective-harvesting accuracy/precision.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments_ch3.common_eval import _iou_xywh, _sodium_ripe_ap, parse_results_csv
from experiments_ch3.compare_val_thresholds import score_arrays

VAL_IMAGES_EXPECTED = 385
VAL_BOXES_EXPECTED = 3582
CLASS_NAMES = ('immature', 'half', 'ripe')


def _remap_coco(gt_raw: dict, preds_raw: list[dict]) -> tuple[COCO, COCO, dict[int, int]]:
    mapping = {row['id']: idx for idx, row in enumerate(gt_raw['images'], 1)}
    g = {
        **gt_raw,
        'images': [{**img, 'id': mapping[img['id']]} for img in gt_raw['images']],
        'annotations': [{**ann, 'image_id': mapping[ann['image_id']]} for ann in gt_raw['annotations']],
    }
    p = [{**pred, 'image_id': mapping[pred['image_id']]} for pred in preds_raw]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = g
        coco.createIndex()
        if p:
            dt = coco.loadRes(p)
        else:
            dt = COCO()
            dt.dataset = {**g, 'annotations': []}
            dt.createIndex()
    return coco, dt, mapping


def _mean_valid(arr: np.ndarray) -> float | None:
    arr = np.asarray(arr)
    arr = arr[arr >= 0]
    return float(arr.mean()) if arr.size else None


def _medium_coco_breakdown(gt_raw: dict, preds_raw: list[dict]) -> dict:
    coco, dt, _ = _remap_coco(gt_raw, preds_raw)
    names = {c['id']: c['name'] for c in gt_raw['categories']}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco, dt, 'bbox')
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

        # Standard COCO areaRng indices: 0=all, 1=small, 2=medium, 3=large; maxDets index 2 => 100
        pr = ev.eval['precision']  # [T=10, R=101, K=3, A=4, M=3]
        med_per_class = {}
        for k_idx, cid in enumerate(ev.params.catIds):
            med_per_class[names[cid]] = _mean_valid(pr[:, :, k_idx, 2, 2])

        # IoU thresholds: [0.50, 0.55, ..., 0.95] -> indices 0=50, 5=75, 8=90, 9=95
        med_iou = {
            'AP_M50': _mean_valid(pr[0, :, :, 2, 2]),
            'AP_M75': _mean_valid(pr[5, :, :, 2, 2]),
            'AP_M90': _mean_valid(pr[8, :, :, 2, 2]),
            'AP_M95': _mean_valid(pr[9, :, :, 2, 2]),
        }

        # Class-agnostic evaluation (useCats=0)
        ev_agn = COCOeval(coco, dt, 'bbox')
        ev_agn.params.useCats = 0
        ev_agn.params.maxDets = [1, 10, 100]
        ev_agn.evaluate()
        ev_agn.accumulate()
        ev_agn.summarize()
        ap_all_agnostic = float(ev_agn.stats[0]) if ev_agn.stats[0] >= 0 else None
        ap_m_agnostic = float(ev_agn.stats[4]) if ev_agn.stats[4] >= 0 else None

        # Lighting breakdown (specifically sodium light)
        sodium_ids = [
            img['id'] for img in coco.dataset['images']
            if Path(img['file_name']).stem.startswith('钠黄光_')
        ]
        ev_sod = COCOeval(coco, dt, 'bbox')
        ev_sod.params.imgIds = sodium_ids
        ev_sod.params.maxDets = [1, 10, 100]
        ev_sod.evaluate()
        ev_sod.accumulate()
        ev_sod.summarize()
        sodium_ap = float(ev_sod.stats[0]) if ev_sod.stats[0] >= 0 else None

    ap_m = float(ev.stats[4]) if ev.stats[4] >= 0 else None
    return {
        'AP': float(ev.stats[0]),
        'AP50': float(ev.stats[1]),
        'AP75': float(ev.stats[2]),
        'AP_S': float(ev.stats[3]),
        'AP_M': ap_m,
        'AP_L': float(ev.stats[5]),
        'sodium_AP': sodium_ap,
        'sodium_ripe_AP': _sodium_ripe_ap(gt_raw, preds_raw),
        'med_per_class': med_per_class,
        'med_iou': med_iou,
        'AP_all_agnostic': ap_all_agnostic,
        'AP_M_agnostic': ap_m_agnostic,
        'AP_M_cls_gap': (ap_m_agnostic - ap_m) if (ap_m_agnostic is not None and ap_m is not None) else None,
    }


def _medium_confusion_and_mae(gt_raw: dict, preds_raw: list[dict], conf_thr: float = 0.25, iou_thr: float = 0.50) -> dict:
    """Class-agnostic score-ordered greedy 1-to-1 match; summarize medium-target confusion & discrete ordinal MAE."""
    annotations = defaultdict(list)
    dets = defaultdict(list)
    for ann in gt_raw['annotations']:
        annotations[ann['image_id']].append(ann)
    for pred in preds_raw:
        if pred['score'] >= conf_thr:
            dets[pred['image_id']].append(pred)

    med_mat = np.zeros((3, 3), dtype=int)
    med_unmatched_gt = 0
    all_mae_vals = []
    med_mae_vals = []

    for img in gt_raw['images']:
        img_id = img['id']
        gt_list = annotations[img_id]
        ds = sorted(dets[img_id], key=lambda x: -x['score'])[:100]
        avail = set(range(len(gt_list)))
        for d in ds:
            best = max(avail, key=lambda idx: _iou_xywh(gt_list[idx]['bbox'], d['bbox'])) if avail else None
            if best is not None and _iou_xywh(gt_list[best]['bbox'], d['bbox']) >= iou_thr:
                a = gt_list[best]
                avail.remove(best)
                gt_c = int(a['category_id'])
                pr_c = int(d['category_id'])
                err = abs(gt_c - pr_c) * 0.5
                all_mae_vals.append(err)
                area = float(a['area'])
                if 32 ** 2 <= area < 96 ** 2:
                    med_mat[gt_c, pr_c] += 1
                    med_mae_vals.append(err)
        for idx in avail:
            area = float(gt_list[idx]['area'])
            if 32 ** 2 <= area < 96 ** 2:
                med_unmatched_gt += 1

    imm_half = int(med_mat[0, 1] + med_mat[1, 0])
    half_ripe = int(med_mat[1, 2] + med_mat[2, 1])
    non_adj = int(med_mat[0, 2] + med_mat[2, 0])
    return {
        'med_matrix': med_mat.tolist(),
        'med_correct': int(np.trace(med_mat)),
        'med_imm_half': imm_half,
        'med_half_ripe': half_ripe,
        'med_ripe_to_half': int(med_mat[2, 1]),
        'med_half_to_ripe': int(med_mat[1, 2]),
        'med_adjacent_total': imm_half + half_ripe,
        'med_non_adjacent': non_adj,
        'med_unmatched_gt': int(med_unmatched_gt),
        'matched_discrete_mae_all': float(np.mean(all_mae_vals)) if all_mae_vals else None,
        'matched_discrete_mae_med': float(np.mean(med_mae_vals)) if med_mae_vals else None,
    }


def _equal_recall_metrics(gt_raw: dict, preds_raw: list[dict]) -> dict:
    arrays, n_gt, _ = score_arrays(gt_raw, preds_raw)
    tp_scores, fp_scores = arrays[0], arrays[1]
    thresholds = np.unique(np.concatenate(([0.25], tp_scores, fp_scores)))
    tp = len(tp_scores) - np.searchsorted(tp_scores, thresholds, side='left')
    fp = len(fp_scores) - np.searchsorted(fp_scores, thresholds, side='left')
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = tp / max(n_gt, 1)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    best_idx = int(np.argmax(f1))

    out = {
        'best_f1': float(f1[best_idx]),
        'best_f1_thr': float(thresholds[best_idx]),
    }
    for target_r, key in ((0.80, 'FP_R80'), (0.85, 'FP_R85'), (0.87, 'FP_R87')):
        valid = np.where(rec >= target_r)[0]
        if valid.size:
            pick = int(valid[-1])  # highest threshold still reaching target recall
            out[key] = int(fp[pick])
            out[key + '_thr'] = float(thresholds[pick])
        else:
            out[key] = None
            out[key + '_thr'] = None
    return out


def _training_convergence(exp_dir: Path) -> dict:
    csv_candidates = list((exp_dir / 'train').glob('*/results.csv')) if (exp_dir / 'train').is_dir() else []
    if not csv_candidates:
        csv_candidates = list((exp_dir / 'runs').rglob('results.csv'))
    if not csv_candidates and (exp_dir / 'results.csv').is_file():
        csv_candidates = [exp_dir / 'results.csv']
    if not csv_candidates:
        return {}
    rows = parse_results_csv(csv_candidates[0])
    if not rows:
        return {}
    best_row = max(rows, key=lambda r: (float(r['metrics/mAP50-95(B)']), int(float(r['epoch']))))
    out = {
        'best_epoch': int(float(best_row['epoch'])),
        'total_epochs': len(rows),
    }
    if 'val/cls_loss' in rows[0]:
        cls_vals = [float(r['val/cls_loss']) for r in rows]
        min_idx = int(np.argmin(cls_vals))
        min_val = cls_vals[min_idx]
        last10 = mean(cls_vals[-10:])
        out['cls_min_epoch'] = int(float(rows[min_idx]['epoch']))
        out['cls_min_val'] = min_val
        out['cls_rebound_pct'] = ((last10 - min_val) / max(min_val, 1e-9)) * 100.0
    return out


def _load_predictions_for_dir(exp_dir: Path) -> tuple[dict, list[dict]]:
    gt_path = exp_dir / 'val_gt.json'
    pred_path = exp_dir / 'inference/r18_val/predictions.json'
    if not gt_path.is_file() or not pred_path.is_file():
        raise FileNotFoundError(f'Missing val_gt.json or predictions.json under {exp_dir}')
    gt_raw = json.loads(gt_path.read_text(encoding='utf-8'))
    if len(gt_raw['images']) != VAL_IMAGES_EXPECTED or len(gt_raw['annotations']) != VAL_BOXES_EXPECTED:
        raise ValueError(
            f'Refusing non-val split in {gt_path}: images={len(gt_raw["images"])}, boxes={len(gt_raw["annotations"])}'
        )
    preds_raw = json.loads(pred_path.read_text(encoding='utf-8'))
    diag_path = exp_dir / 'diagnosis.json'
    if diag_path.is_file():
        diag = json.loads(diag_path.read_text(encoding='utf-8'))
        offset = diag.get('protocol', {}).get('prediction_category_id_offset', 0)
        if offset:
            for row in preds_raw:
                row['category_id'] -= int(offset)
    return gt_raw, preds_raw


def evaluate_coms_checkpoint(
    ckpt_path: Path,
    data_yaml: Path,
    val_gt_path: Path,
    device: str = '0',
    imgsz: int = 640,
    conf_thr: float = 0.25,
    iou_thr: float = 0.50,
) -> dict:
    """Offline val-only evaluation of the saved COMS branch: continuous maturity MAE & uncertainty filtering."""
    import cv2
    import torch
    from ultralytics.models.utils.loss import cumulative_ordinal_probs
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils import yaml_load

    gt_raw = json.loads(val_gt_path.read_text(encoding='utf-8'))
    if len(gt_raw['images']) != VAL_IMAGES_EXPECTED or len(gt_raw['annotations']) != VAL_BOXES_EXPECTED:
        raise ValueError('COMS offline check is strictly val-only (385 images / 3582 boxes).')

    data_cfg = yaml_load(str(data_yaml))
    ds_root = Path(data_cfg.get('path', data_yaml.parent))
    val_img_dir = ds_root / data_cfg['val']
    if not val_img_dir.is_dir():
        val_img_dir = data_yaml.parent / data_cfg['val']

    dev = torch.device(f'cuda:{device}' if (device != 'cpu' and torch.cuda.is_available()) else 'cpu')
    model, _ = attempt_load_one_weight(str(ckpt_path), device=dev, fuse=False)
    model.eval()
    decoder = model.model[-1]
    if not hasattr(decoder, 'coms'):
        raise ValueError(f'Checkpoint {ckpt_path} does not contain a trained COMS head (decoder.coms).')

    annotations = defaultdict(list)
    for ann in gt_raw['annotations']:
        annotations[ann['image_id']].append(ann)

    decoder.return_coms_eval = True
    records = []
    try:
        with torch.no_grad():
            for img_info in gt_raw['images']:
                img_path = val_img_dir / img_info['file_name']
                raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
                bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f'Missing or unreadable val image: {img_path}')
                oh, ow = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
                tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)

                y, _ = model(tensor)
                coms_logits = decoder._last_eval_coms_logits[0]  # [300, 2]
                coms_stats = cumulative_ordinal_probs(coms_logits)

                pred = y[0].detach().cpu().numpy()  # [300, 7]: cx, cy, w, h (norm), s0, s1, s2
                scores = pred[:, 4:]
                main_cls = scores.argmax(axis=1)
                main_conf = scores.max(axis=1)
                coms_cls = coms_stats['class_probs'].cpu().numpy().argmax(axis=1)
                coms_m = coms_stats['expected_maturity'].cpu().numpy()
                coms_ent = coms_stats['entropy'].cpu().numpy()

                keep = np.where(main_conf >= conf_thr)[0]
                order = keep[np.argsort(-main_conf[keep])][:100]
                gt_list = annotations[img_info['id']]
                avail = set(range(len(gt_list)))

                for qi in order:
                    cx, cy, bw, bh = pred[qi, :4]
                    box_xywh = [(cx - bw * 0.5) * ow, (cy - bh * 0.5) * oh, bw * ow, bh * oh]
                    best = max(avail, key=lambda idx: _iou_xywh(gt_list[idx]['bbox'], box_xywh)) if avail else None
                    if best is not None and _iou_xywh(gt_list[best]['bbox'], box_xywh) >= iou_thr:
                        a = gt_list[best]
                        avail.remove(best)
                        gt_c = int(a['category_id'])
                        records.append({
                            'gt': gt_c,
                            'gt_m': gt_c * 0.5,
                            'main_cls': int(main_cls[qi]),
                            'coms_cls': int(coms_cls[qi]),
                            'coms_m': float(coms_m[qi]),
                            'entropy': float(coms_ent[qi]),
                            'is_medium': bool(32 ** 2 <= float(a['area']) < 96 ** 2),
                        })
    finally:
        decoder.return_coms_eval = False

    if not records:
        return {'matched': 0}

    gt_arr = np.array([r['gt'] for r in records])
    gt_m = np.array([r['gt_m'] for r in records])
    main_arr = np.array([r['main_cls'] for r in records])
    coms_arr = np.array([r['coms_cls'] for r in records])
    coms_m = np.array([r['coms_m'] for r in records])
    ent = np.array([r['entropy'] for r in records])
    med_mask = np.array([r['is_medium'] for r in records])

    # Selective-harvesting uncertainty filtering: keep lowest-entropy fractions
    ent_order = np.argsort(ent)
    selective = {}
    for frac in (1.0, 0.9, 0.8, 0.7):
        k = max(1, int(round(len(records) * frac)))
        sub = ent_order[:k]
        ripe_pred = main_arr[sub] == 2
        ripe_prec = float((gt_arr[sub][ripe_pred] == 2).mean()) if ripe_pred.any() else None
        selective[f'keep_{int(frac * 100)}pct'] = {
            'count': int(k),
            'max_entropy': float(ent[sub[-1]]),
            'main_cls_acc': float((main_arr[sub] == gt_arr[sub]).mean()),
            'coms_cls_acc': float((coms_arr[sub] == gt_arr[sub]).mean()),
            'coms_continuous_mae': float(np.abs(coms_m[sub] - gt_m[sub]).mean()),
            'ripe_harvest_precision': ripe_prec,
        }

    return {
        'matched': len(records),
        'main_cls_acc_all': float((main_arr == gt_arr).mean()),
        'coms_cls_acc_all': float((coms_arr == gt_arr).mean()),
        'coms_continuous_mae_all': float(np.abs(coms_m - gt_m).mean()),
        'coms_continuous_mae_med': float(np.abs(coms_m[med_mask] - gt_m[med_mask]).mean()) if med_mask.any() else None,
        'mean_entropy_correct': float(ent[main_arr == gt_arr].mean()) if (main_arr == gt_arr).any() else None,
        'mean_entropy_wrong': float(ent[main_arr != gt_arr].mean()) if (main_arr != gt_arr).any() else None,
        'selective_harvesting': selective,
    }


def render_markdown(results: list[tuple[str, dict]], coms_offline: dict | None = None) -> str:
    def pct(v):
        return '—' if v is None else f'{v * 100:.2f}%'

    def flt(v, nd=4):
        return '—' if v is None else f'{v:.{nd}f}'

    lines = [
        '# 第三章中目标成熟度与定位/分类拆解诊断（tomato_clean_v2, val only）',
        '',
        '统一基于 `val`（385 图 / 3,582 框，中目标 3,119 框）的 `best.pt` 预测复算，`test` 集严格封存未接触。',
        '',
        '## 1. 总指标与中目标分成熟度拆解',
        '',
        '|模型|AP50|AP50–95|AP_M|中 immature|中 half|中 ripe|中 useCats=0|分类落差↓|钠黄光|钠黄光 ripe|AP_S|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for label, d in results:
        c = d['coco']
        mc = c['med_per_class']
        lines.append(
            f"|{label}|{pct(c['AP50'])}|{pct(c['AP'])}|{pct(c['AP_M'])}|"
            f"{pct(mc.get('immature'))}|{pct(mc.get('half'))}|{pct(mc.get('ripe'))}|"
            f"{pct(c['AP_M_agnostic'])}|{pct(c['AP_M_cls_gap'])}|"
            f"{pct(c['sodium_AP'])}|{pct(c['sodium_ripe_AP'])}|{pct(c['AP_S'])}|"
        )

    lines += [
        '',
        '## 2. 中目标 IoU 剖面、相邻混淆、同召回误报与收敛监控',
        '',
        '|模型|AP_M50|AP_M75|AP_M90|AP_M95|中相邻错分↓|half↔ripe↓|ripe→half↓|离散 MAE↓|最佳 F1|FP@R85%↓|cls最低轮|末10轮回升%|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for label, d in results:
        mi = d['coco']['med_iou']
        cm = d['confusion_med']
        eq = d['equal_recall']
        tr = d['train']
        cls_ep = str(tr['cls_min_epoch']) if 'cls_min_epoch' in tr else '—'
        cls_reb = f"{tr['cls_rebound_pct']:+.2f}%" if 'cls_rebound_pct' in tr else '—'
        fp85 = '—' if eq['FP_R85'] is None else str(eq['FP_R85'])
        lines.append(
            f"|{label}|{pct(mi['AP_M50'])}|{pct(mi['AP_M75'])}|{pct(mi['AP_M90'])}|{pct(mi['AP_M95'])}|"
            f"{cm['med_adjacent_total']}|{cm['med_half_ripe']}|{cm['med_ripe_to_half']}|"
            f"{flt(cm['matched_discrete_mae_med'])}|{pct(eq['best_f1'])}|{fp85}|{cls_ep}|{cls_reb}|"
        )

    if coms_offline:
        lines += [
            '',
            '## 3. COMS 连续视觉成熟度与不确定度筛选（面向第五章选择性采摘）',
            '',
            f"- 匹配正样本数：`{coms_offline.get('matched', 0)}`",
            f"- 连续视觉成熟度 MAE（全目标 / 中目标）：`{flt(coms_offline.get('coms_continuous_mae_all'))}` / `{flt(coms_offline.get('coms_continuous_mae_med'))}`",
            f"- 分类正确样本平均熵 vs 分类错误样本平均熵：`{flt(coms_offline.get('mean_entropy_correct'))}` vs `{flt(coms_offline.get('mean_entropy_wrong'))}`",
            '',
            '|保留低熵比例|样本数|最大熵阈值|主头成熟度准确率|COMS 连续 MAE↓|成熟果采摘精确率 (ripe)|',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for k, row in coms_offline.get('selective_harvesting', {}).items():
            lines.append(
                f"|{k}|{row['count']}|{flt(row['max_entropy'])}|{pct(row['main_cls_acc'])}|"
                f"{flt(row['coms_continuous_mae'])}|{pct(row['ripe_harvest_precision'])}|"
            )
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description='Deep val-only medium-target & maturity diagnostic for Chapter 3.')
    parser.add_argument('--exp-dirs', nargs='+', required=True,
                        help='Experiment directories containing val_gt.json & inference/r18_val/predictions.json')
    parser.add_argument('--labels', nargs='+', default=None, help='Optional display labels matching --exp-dirs')
    parser.add_argument('--out-md', default=None, help='Optional output Markdown report path')
    parser.add_argument('--out-json', default=None, help='Optional output JSON path')
    parser.add_argument('--eval-coms-ckpt', default=None, help='Optional COMS best.pt for offline maturity/entropy stats')
    parser.add_argument('--data', default=None, help='Dataset YAML required when --eval-coms-ckpt is set')
    parser.add_argument('--device', default='0')
    args = parser.parse_args()

    exp_paths = [Path(p).resolve() for p in args.exp_dirs]
    labels = args.labels if args.labels else [p.name for p in exp_paths]
    if len(labels) != len(exp_paths):
        raise ValueError('--labels length must match --exp-dirs length')

    results = []
    first_gt_path = None
    for label, exp_dir in zip(labels, exp_paths):
        if first_gt_path is None:
            first_gt_path = exp_dir / 'val_gt.json'
        gt_raw, preds_raw = _load_predictions_for_dir(exp_dir)
        entry = {
            'exp_dir': str(exp_dir),
            'coco': _medium_coco_breakdown(gt_raw, preds_raw),
            'confusion_med': _medium_confusion_and_mae(gt_raw, preds_raw),
            'equal_recall': _equal_recall_metrics(gt_raw, preds_raw),
            'train': _training_convergence(exp_dir),
        }
        results.append((label, entry))

    coms_offline = None
    if args.eval_coms_ckpt:
        if not args.data:
            raise ValueError('--data is required when --eval-coms-ckpt is provided')
        coms_offline = evaluate_coms_checkpoint(
            Path(args.eval_coms_ckpt).resolve(),
            Path(args.data).resolve(),
            first_gt_path,
            device=args.device,
        )

    md = render_markdown(results, coms_offline=coms_offline)
    print(md)
    if args.out_md:
        out_md = Path(args.out_md).resolve()
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding='utf-8')
    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {'models': dict(results), 'coms_offline': coms_offline}
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
