"""Frozen SC-Tomato v2 validation only. A ranks query/class pairs; B ranks queries."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_convert

from experiments_ch3.diagnose_maturity import _equal_recall_metrics, _remap_coco
from experiments_ch4.pruner import strict_fp32

TEACHER = '3304b368a0d58484c1de3e0d11c31fc2992212205749f11219549dfed3a0e9f1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(gt, pred):
    with contextlib.redirect_stdout(io.StringIO()):
        coco, det, _ = _remap_coco(gt, pred)

        def calc(ids=None):
            ev = COCOeval(coco, det, 'bbox')
            if ids is not None:
                ev.params.imgIds = ids
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            return ev

        ev = calc()
        out = dict(zip(('AP', 'AP50', 'AP75', 'AP_S', 'AP_M', 'AP_L'), ev.stats[:6].tolist()))
        for i, cid in enumerate(ev.params.catIds):
            a = ev.eval['precision'][:, :, i, 0, -1]
            out[coco.cats[cid]['name']] = float(a[a >= 0].mean())
        sodium = [i for i, v in coco.imgs.items() if Path(v['file_name']).stem.startswith('钠黄光_')]
        assert sodium
        out['sodium'] = float(calc(sodium).stats[0])
        out.update(_equal_recall_metrics(gt, pred))
        return out


@torch.inference_mode()
def evaluate(weights, data, gt_path):
    strict_fp32()
    cv2.setNumThreads(0)
    assert digest(data / 'manifest.csv') == '9a80c754648ab0a5b39dcf43c91907fbe28d3dc26d4989dd12a82575e24d3628'
    assert digest(gt_path) == 'cce128858f5dd6036b12e23987cc13054f17e616e6572e5c158324d05d21f51d'
    gt = json.loads(gt_path.read_text())
    images = gt['images']
    assert len(images) == 385 and len(gt['annotations']) == 3582
    sha = digest(weights)
    ckpt = torch.load(weights, map_location='cpu')
    model = ckpt.get('ema') or ckpt['model']
    if sha != TEACHER:
        assert all(t.dtype == torch.float32 for t in model.state_dict().values() if t.is_floating_point())
        assert not any(s in name for name in model.state_dict() for s in ('.coms.', '.o2m.', 'teacher', 'kd_'))
    model.float().eval().cuda()
    assert list(model.names.values()) == ['immature', 'half', 'ripe']
    preds = {'A': [], 'B': []}
    for start in range(0, len(images), 4):
        chunk = images[start:start + 4]
        frames = []
        for im in chunk:
            img = cv2.imread(str(data / 'images/val' / Path(im['file_name']).name))
            assert img.shape[:2] == (720, 1280)
            frames.append(cv2.resize(img, (640, 640))[:, :, ::-1])
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().cuda().float() / 255
        _, aux = model(x)
        for im, box, sc in zip(chunk, aux[0][-1].cpu(), aux[1][-1].sigmoid().cpu()):
            assert sc.shape == (300, 3) and torch.isfinite(sc).all() and torch.isfinite(box).all()
            xy = box_convert(box, 'cxcywh', 'xyxy') * torch.tensor([1280, 720, 1280, 720])
            for mode, rows in preds.items():
                if mode == 'A':
                    prob, idx = sc.flatten().topk(300)
                    q, cat = idx // 3, idx % 3
                else:
                    best, cls = sc.max(1)
                    prob, q = best.topk(300)
                    cat = cls[q]
                keep = prob >= 0.001
                boxes = box_convert(xy[q[keep]], 'xyxy', 'xywh')
                rows.extend(dict(image_id=im['id'], bbox=b, score=s, category_id=c)
                            for b, s, c in zip(boxes.tolist(), prob[keep].tolist(), cat[keep].tolist())
                            if min(b[2:]) > 0)
    del model, ckpt
    torch.cuda.empty_cache()
    result = {k: metrics(gt, v) for k, v in preds.items()}
    if sha == TEACHER:
        for k, ap, ap50, f1, fp in [('A', .7392, .8738, .8151, 906), ('B', .7158, .8428, .8145, 938)]:
            m = result[k]
            assert max(abs(m['AP'] - ap), abs(m['AP50'] - ap50), abs(m['best_f1'] - f1)) < .0005, result
            assert m['FP_R85'] == fp, result
    return dict(sha256=sha, gt_sha256=digest(gt_path), **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('weights', 'data', 'gt', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.weights, args.data, args.gt)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(report)
