"""Inspect train-only encoder matches at initialization, without updating any weights."""
from collections import Counter
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from train_ch3 import Ch3RTDETRTrainer, RTDETRDetectionModel, VARIANT_REGISTRY, load_remapped_r18_weights

ROOT = Path(__file__).resolve().parents[1]


def train_batch(device):
    ds = ROOT.parent / 'dataset/tomato_clean_v2'
    rng = random.Random(0)
    files = [f for light in ('人工光', '微弱光', '自然光', '钠黄光')
             for f in rng.sample(sorted((ds / 'images/train').glob(light + '_*.png')), 2)]
    x = np.stack([cv2.resize(cv2.imread(str(f)), (640, 640)) for f in files])
    x = torch.as_tensor(x[..., ::-1].copy(), device=device).permute(0, 3, 1, 2).contiguous().float() / 255
    labels = [np.loadtxt(ds / 'labels/train' / (f.stem + '.txt'), dtype=np.float32).reshape(-1, 5) for f in files]
    groups = [len(a) for a in labels]
    gt = torch.as_tensor(np.concatenate(labels), device=device)
    return x, dict(gt_groups=groups, bboxes=gt[:, 1:], cls=gt[:, 0].long(),
                   batch_idx=torch.arange(len(files), device=device).repeat_interleave(torch.tensor(groups, device=device)))


@torch.no_grad()
def probe(variant, images, batch):
    torch.manual_seed(0)
    m = RTDETRDetectionModel(str(VARIANT_REGISTRY[variant].yaml_path), nc=3, verbose=False)
    m.nc = 3
    trainer = object.__new__(Ch3RTDETRTrainer)
    trainer.ch3_variant, trainer.ch3_training_overrides = variant, {}
    trainer._apply_ch3_training_config(m)
    load_remapped_r18_weights(m, ROOT / 'weights/rtdetr-r18.pt', variant, verbose=False)
    m.to(images.device).train()
    head = m.model[-1]
    scores = []
    for h in ([head] if head.o2m_shared else [head, head.o2m]):
        h.enc_score_head.register_forward_hook(lambda mod, args, out: scores.append(out))
    pred = m.predict(images, batch=batch)
    aux = pred[4]['o2m_aux']
    matcher = m.init_criterion().matcher
    groups = batch['gt_groups']
    assert max(groups) * 4 <= head.o2m_num_queries

    def matched(scores, boxes, logits, k):
        idx = scores.max(-1).values.topk(boxes.shape[1], dim=1).indices
        assert torch.equal(scores[torch.arange(len(groups), device=images.device)[:, None], idx], logits)
        gt = torch.cat([b.repeat(k, 1) for b in batch['bboxes'].split(groups)])
        cls = torch.cat([c.repeat(k) for c in batch['cls'].split(groups)])
        pairs = matcher(boxes, logits, gt, cls, [k * n for n in groups])
        return [(set(loc.tolist()), dict(zip(loc[p].tolist(), cls[t].tolist())))
                for loc, (p, t) in zip(idx.cpu(), pairs)]

    main = matched(scores[0], pred[2], pred[3], 1)
    extra = matched(scores[-1], aux[2], aux[3], 4)
    counts = Counter()
    for (a, p), (b, q) in zip(main, extra):
        shared = a & b
        counts.update(main=len(a), overlap=len(shared), main_pos=len(p), aux_pos=len(q),
                      main_only=len((shared & p.keys()) - q.keys()), aux_only=len((shared & q.keys()) - p.keys()),
                      both_pos=len(p.keys() & q.keys()), different_class=sum(p[i] != q[i] for i in p.keys() & q.keys()))
    print(variant, json.dumps(counts))


if __name__ == '__main__':
    images, batch = train_batch('cuda:0')
    for variant in ('o2m_t', 'o2m_t_shared'):
        probe(variant, images, batch)
