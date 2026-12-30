"""CPU checks for full-frame accounting, tied scores, temperature and scene grouping."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from experiments_ch3 import eval_coms_risk as r


def test_policy():
    d = dict(labels=np.array([2, 0, 1, 2]), links=[(0,), (0,), (), (1,), (2,)],
             gt_light=np.repeat('人工光', 4), light=np.repeat('人工光', 5))
    scores = np.array([.9, .8, .7, .6, .5])
    ids, y, th = r.curve(d, scores)
    assert y.tolist() == [2, -2, -1, 0, 1]
    assert th == {'95': .9, '97': .9, '98': .9}
    m = r.metrics(y, 2)
    assert m['purity'] == .2 and m['recall'] == .5 and m['missed'] == 1
    assert r.curve(d, np.ones(5))[2]['95'] is None
    assert r.curve(d, np.full(5, -np.inf))[2]['98'] is None
    assert r.metrics(np.array([]), 2)['purity'] is None
    assert r.curve(d, np.array([-np.inf, .7, .6, .5, .4]))[1][0] == 2
    z = np.array([[4., -1.], [-4., 1.], [2., 2.], [-2., -2.]])
    truth = np.array([0, 1, 2, 0])
    t = r.calibrate(z, truth)
    z[truth == 0, 1] += 500
    assert np.allclose(t, r.calibrate(z, truth))
    assert r.nll(r.old.conditional_ordinal_probs_np(z / t), truth) <= r.nll(r.old.conditional_ordinal_probs_np(z), truth)


def smoke(data, weights, gt):
    r.cv2.setNumThreads(0)
    torch.set_num_threads(1)
    assignments, groups = r.partition(data)
    assert set(groups.values()) == set(r.ROLES)
    assert r.digest(gt) == r.GT
    train = r.old._load_yolo_split_annotations(data / 'images/train')
    val = r.old._load_coco_val_items(gt, data / 'images/val')
    assert not set(assignments).intersection(it['file_name'] for it in val)
    small = []
    for role in r.ROLES:
        part = [it for it in train if assignments[it['file_name']] == role]
        hist = np.bincount([a['category_id'] for it in part for a in it['annotations']], minlength=3)
        assert hist.min() > 0
        print(role, len(part), hist)
        small.extend(part[i] for i in np.linspace(0, len(part) - 1, 12, dtype=int))
    dev = torch.device('cpu')
    model, _ = r.attempt_load_one_weight(str(weights), device=dev, fuse=False)
    model.eval().requires_grad_(False)
    before = r.old._model_param_sha256(model)
    with TemporaryDirectory() as tmp:
        # Held-out train frames only for this wiring check.
        check = [it for it in train if it not in small][:5]
        results = r.evaluate(model, small, check, assignments, Path(tmp), dev)
        json.dumps(results, allow_nan=False)
        assert results['queries'] == 1500
        assert results['deploy']['onnx_opset16_ok']
        for rows in results['val'].values():
            for m in rows.values():
                assert m['attempts'] == sum(m[k] for k in ('tp', 'background', 'duplicate', 'immature', 'half'))
                assert m['tp'] + m['missed'] == m['ripe_gt']
                assert m['attempts'] == sum(a['attempts'] for a in m['by_light'].values())
        assert before == r.old._model_param_sha256(model)
        print('PASS full-frame smoke', len(results['val']), results['deploy']['ort_max_abs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('data', 'weights', 'val-gt'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    test_policy()
    smoke(args.data, args.weights, args.val_gt)
