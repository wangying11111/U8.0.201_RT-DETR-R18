"""Frozen tomato detectors: train-only grouped calibration, policy-specific full-image val."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from scipy.optimize import minimize
from torch import nn
from ultralytics.nn.tasks import attempt_load_one_weight
from experiments_ch3 import eval_offline_coms as old

MANIFEST = '9a80c754648ab0a5b39dcf43c91907fbe28d3dc26d4989dd12a82575e24d3628'
GT = 'cce128858f5dd6036b12e23987cc13054f17e616e6572e5c158324d05d21f51d'
ROLES = ('fit', 'stop', 'temperature', 'threshold')
TARGETS = (95, 97, 98)
# Rows: background/duplicate, immature, half, ripe. Columns: skip, defer, pick.
COST = np.array([[0, .1, 6], [0, .1, 10], [0, .1, 4], [1, .25, 0]], float)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def partition(data):
    """Allocate whole scene groups. Optimize image counts using only train manifest metadata."""
    path = data / 'manifest.csv'
    assert digest(path) == MANIFEST
    streams = defaultdict(lambda: defaultdict(list))
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split'] == 'train':
                streams[r['stream']][r['cluster']].append(Path(r['new_image']).name)
    rng = np.random.default_rng(0)
    result, groups = {}, {}
    for stream, clusters in sorted(streams.items()):
        keys = sorted(clusters)
        counts = np.array([len(clusters[k]) for k in keys])
        target = counts.sum() * np.array([.7, .1, .1, .1])
        best = np.inf
        for _ in range(3000):
            ids = rng.permutation(len(keys))
            ends = np.cumsum(counts[ids])
            cuts = [np.argmin(abs(ends - x)) + 1 for x in target.cumsum()[:-1]]
            sets = np.split(ids, cuts)
            err = sum((counts[q].sum() - n)**2 for q, n in zip(sets, target))
            if all(map(len, sets)) and err < best:
                best, chosen = err, sets
        assert np.isfinite(best)
        for role, ids in zip(ROLES, chosen):
            for i in ids:
                groups[stream + '/' + keys[i]] = role
                for image in clusters[keys[i]]:
                    assert image not in result
                    result[image] = role
    assert len(result) == 3105
    return result, groups


def match(order, links, labels):
    """Match only selected actions. Highest available IoU, no use of class for matching."""
    taken = set()
    out = np.empty(len(order), dtype=int)
    for j, i in enumerate(order):
        out[j] = -2 if len(links[i]) else -1  # duplicate or background
        for gt in links[i]:
            if gt not in taken:
                taken.add(gt)
                out[j] = labels[gt]
                break
    return out


@torch.no_grad()
def features(model, items, device, verify=False):
    """Keep all 300 queries, including images without any correct detections."""
    d = model.model[-1]
    head = d.dec_score_head[d.decoder.eval_idx]
    hidden, logits, links, labels, lights, gt_lights = [], [], [], [], [], []
    cap = {}

    def capture(_, inputs, out):
        cap['h'], cap['z'] = inputs[0], out

    for start in range(0, len(items), 8):
        chunk = items[start:start + 8]
        images = []
        for it in chunk:
            bgr = cv2.imread(str(it['path']))
            assert bgr.shape[:2] == (720, 1280)
            images.append(cv2.resize(bgr[:, :, ::-1], (640, 640)))
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device).float() / 255
        ref = model(x)[0] if verify else None
        cap.clear()
        hook = head.register_forward_hook(capture)
        try:
            y = model(x)[0]
        finally:
            hook.remove()
        if verify:
            assert torch.equal(ref, y)
        assert cap['h'].shape[1:] == (300, 256) and torch.allclose(cap['z'].sigmoid(), y[..., 4:], atol=1e-6)
        hidden.append(cap['h'].flatten(0, 1).cpu().numpy())
        logits.append(cap['z'].flatten(0, 1).cpu().numpy())
        for it, boxes in zip(chunk, y[:, :, :4].cpu().numpy()):
            light = old._detect_light(it['file_name'])
            assert light in old.LIGHT_PREFIXES
            ann = it['annotations']
            pred = boxes * [1280, 720, 1280, 720]
            pred[:, :2] -= .5 * pred[:, 2:]
            iou = old._iou_xywh_matrix(np.array([a['bbox'] for a in ann]), pred)
            for col in iou.T:
                hit = np.flatnonzero(col >= .5)
                links.append(tuple(len(labels) + hit[np.argsort(-col[hit], kind='stable')]) if len(hit) else ())
            labels.extend(a['category_id'] for a in ann)
            lights.extend([light] * 300)
            gt_lights.extend([light] * len(ann))
        if start % 400 == 0:
            print('frames', start, '/', len(items), flush=True)
    z = np.concatenate(logits)
    h = np.concatenate(hidden)
    order = np.argsort(-z.max(1), kind='stable')
    truth = np.empty(len(z), dtype=int)
    truth[order] = match(order, links, labels)
    return dict(h=h, z=z, y=truth, links=links, labels=np.array(labels), light=np.array(lights),
                gt_light=np.array(gt_lights))


def quality_inputs(d):
    z = np.sort(d['z'], axis=1)
    return np.column_stack([z[:, 2], z[:, 2] - z[:, 1]])


def positives(d):
    keep = (d['y'] >= 0) & (expit(d['z'].max(1)) >= .15)
    x = torch.from_numpy(d['h'][keep])
    y = torch.from_numpy(d['y'][keep]).long()
    assert len(y.unique()) == 3
    return x, y


def fit(train, stop, ordered):
    """Same width/optimizer/early stopping for the nominal and ordinal probes."""
    torch.manual_seed(0)
    net = old.OfflineCOMSProbe(256, 64)
    if not ordered:
        net.net[-1] = nn.Linear(64, 3)
        nn.init.normal_(net.net[-1].weight, std=.01)
        nn.init.zeros_(net.net[-1].bias)
    criterion = old.conditional_ordinal_nll_torch if ordered else nn.functional.cross_entropy
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    x, y = positives(train)
    u, v = positives(stop)
    best = np.inf
    for epoch in range(60):
        net.train()
        for ids in torch.randperm(len(x)).split(512):
            loss = criterion(net(x[ids]), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            value = criterion(net(u), v).item()
        assert np.isfinite(value)
        if value < best:
            best, last = value, epoch
            state = {k: val.clone() for k, val in net.state_dict().items()}
        elif epoch - last >= 8:
            break
    net.load_state_dict(state)
    return net.eval(), last + 1


@torch.no_grad()
def predict(net, x):
    return torch.cat([net(b) for b in torch.as_tensor(x).split(2048)]).numpy().astype(float)


def calibrate(z, y):
    def temperature(a, b):
        assert len(np.unique(b)) == 2
        def loss(t):
            return np.logaddexp(0, np.where(b, -a, a) / t).mean()
        fit_t = minimize_scalar(loss, bounds=(.1, 10), method='bounded')
        assert fit_t.success
        return float(fit_t.x) if fit_t.fun <= loss(1.) else 1.
    return [temperature(z[:, 0], y >= 1), temperature(z[y >= 1, 1], y[y >= 1] == 2)]


def nll(p, y):
    return float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean())


def calibrate_main(z, y):
    fit_t = minimize_scalar(lambda t: nll(softmax(z / t, axis=1), y), bounds=(.1, 10), method='bounded')
    assert fit_t.success
    return float(fit_t.x)


def conditional(p, y):
    correct = p.argmax(1) == y
    return dict(n=len(y), accuracy=float(correct.mean()), nll=nll(p, y),
                brier=float(np.square(p - np.eye(3)[y]).sum(1).mean()),
                ece=float(old.expected_calibration_error_np(p, y)),
                half_to_ripe=int(((y == 1) & (p.argmax(1) == 2)).sum()),
                ripe_to_half=int(((y == 2) & (p.argmax(1) == 1)).sum()))


def policy_scores(d, nets, q_model, temps):
    z = d['z'].astype(float)
    raw = expit(z)
    main = raw.argmax(1) == 2
    ordinal = predict(nets['ordinal'], d['h'])
    probs = dict(native=raw / raw.sum(1, keepdims=True),
                 main_temp=softmax(z / temps['main'], axis=1),
                 nominal=softmax(predict(nets['nominal'], d['h']), axis=1),
                 coms=old.conditional_ordinal_probs_np(ordinal),
                 calibrated=old.conditional_ordinal_probs_np(ordinal / temps['coms']))
    q = expit(quality_inputs(d) @ q_model[:2] + q_model[2])
    pol = {}
    def add(key, mask, score, defer=None):
        pol[key] = (np.where(mask, score, -np.inf), np.zeros(len(mask), bool) if defer is None else defer)
    add('native_conf', main, raw[:, 2])
    add('native_ripe_all', np.ones(len(z), bool), raw[:, 2])
    for key, p in probs.items():
        own = p.argmax(1) == 2
        add(key + '_q', own, q * p[:, 2])
        if key in ('native', 'calibrated'):
            add(key + '_entropy', main, -old.predictive_entropy_np(p))
    for key, p in [('native', probs['native']), ('main_temp', probs['main_temp']),
                   ('nominal', probs['nominal']), ('coms', probs['coms']), ('calibrated', probs['calibrated'])]:
        for cost_scale in ((.5, 1., 2.) if key == 'calibrated' else (1.,)):
            cost = COST.copy()
            cost[:, 2] *= cost_scale
            joint = np.column_stack((1 - q, q[:, None] * p))
            risk = joint @ cost
            margin = risk[:, :2].min(1) - risk[:, 2]
            suffix = '' if cost_scale == 1 else f'_cost{cost_scale:g}'
            masks = {'own': p.argmax(1) == 2}
            if key == 'calibrated':
                masks['main'] = main
            for mode, eligible in masks.items():
                # Enforce the Bayes action, then optionally abstain under a stricter operating threshold.
                add(key + '_' + mode + '_risk' + suffix, eligible & (margin > 0), margin,
                    (risk[:, 1] < risk[:, 0]) | (eligible & (margin > 0)))
    return probs, pol


def fit_quality(d):
    x = np.column_stack([quality_inputs(d), np.ones(len(d['y']))])
    y = (d['y'] >= 0).astype(float)
    assert 0 < y.sum() < len(y)
    def objective(w):
        logits = x @ w
        return (np.logaddexp(0, logits).sum() - logits @ y + .5 * w[:2] @ w[:2],
                x.T @ (expit(logits) - y) + np.r_[w[:2], 0.])
    result = minimize(objective, np.zeros(3), method='L-BFGS-B', jac=True)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def curve(d, scores):
    order = np.flatnonzero(np.isfinite(scores))
    order = order[np.argsort(-scores[order], kind='stable')]
    outcome = match(order, d['links'], d['labels'])
    thresholds = scores[order]
    # A threshold cannot split tied scores.
    ends = np.flatnonzero(np.r_[thresholds[1:] != thresholds[:-1], True]) if len(order) else np.array([], int)
    tp = np.cumsum(outcome == 2)[ends]
    selected = {}
    for target in TARGETS:
        valid = np.flatnonzero(100 * tp >= target * (ends + 1))
        # Maximum true picks, then smallest number of attempts, then highest threshold.
        best = valid[tp[valid].argmax()] if len(valid) else None
        selected[str(target)] = float(thresholds[ends[best]]) if best is not None else None
    return order, outcome, selected


def metrics(outcome, ripe):
    n = len(outcome)
    tp = int((outcome == 2).sum())
    return dict(attempts=n, ripe_gt=ripe, tp=tp, background=int((outcome == -1).sum()),
                duplicate=int((outcome == -2).sum()), immature=int((outcome == 0).sum()),
                half=int((outcome == 1).sum()), missed=ripe - tp,
                purity=tp / n if n else None, recall=tp / ripe if ripe else None,
                false_pick_rate=(n - tp) / n if n else None,
                missed_rate=(ripe - tp) / ripe if ripe else None,
                f1=2 * tp / (n + ripe) if n + ripe else None)


def run_policies(d, pol, frozen=None):
    results, thresholds = {}, {}
    ripe = int((d['labels'] == 2).sum())
    for method, (scores, defer) in pol.items():
        ids, y, grid = curve(d, scores)
        thresholds[method] = grid
        results[method] = {}
        for key, th in (grid if frozen is None else frozen[method]).items():
            keep = scores[ids] >= th if th is not None else np.zeros(len(ids), bool)
            m = metrics(y[keep], ripe)
            m['threshold'] = th
            m['meets_target'] = m['purity'] is not None and m['purity'] >= int(key) / 100
            is_risk = '_risk' in method
            if is_risk:
                m['defer_queries'] = int(defer.sum() - keep.sum())
                m['skip_queries'] = int(len(scores) - defer.sum())
            if frozen is not None:
                ref = grid[key]
                oracle = y[scores[ids] >= ref] if ref is not None else y[:0]
                m['val_oracle_recall'] = metrics(oracle, ripe)['recall']
                m['by_light'] = {}
                for light in old.LIGHT_PREFIXES:
                    mask = d['light'] == light
                    n_gt = int(((d['gt_light'] == light) & (d['labels'] == 2)).sum())
                    sub = metrics(y[keep & mask[ids]], n_gt)
                    if is_risk:
                        sub['defer_queries'] = int(defer[mask].sum() - sub['attempts'])
                    m['by_light'][light] = sub
            results[method][key] = m
    return results, thresholds


def evaluate(model, train, val, assignment, out, device):
    def collect(role):
        items = [it for it in train if assignment[it['file_name']] == role]
        print(role, len(items), flush=True)
        return features(model, items, device)
    train_fit = collect('fit')
    early = collect('stop')
    nets, epochs = {}, {}
    for name in ['ordinal', 'nominal']:
        nets[name], epochs[name] = fit(train_fit, early, name == 'ordinal')
    q_model = fit_quality(train_fit)
    del train_fit, early
    cal = collect('temperature')
    mask = (cal['y'] >= 0) & (expit(cal['z'].max(1)) >= .15)
    y = cal['y'][mask]
    temps = dict(main=calibrate_main(cal['z'][mask].astype(float), y),
                 coms=calibrate(predict(nets['ordinal'], cal['h'][mask]), y))
    del cal
    tune = collect('threshold')
    _, pol = policy_scores(tune, nets, q_model, temps)
    tuning, frozen = run_policies(tune, pol)
    del tune, pol
    deploy = old.check_probe_torchscript_and_onnx(nets['ordinal'], 256, True)
    # Freeze and persist the complete policy BEFORE inference on the 385 validation images.
    params = dict(temps=temps, quality=q_model.tolist(), thresholds=frozen, cost=COST.tolist(), epochs=epochs)
    torch.save(dict(**params, probes={k: v.state_dict() for k, v in nets.items()}), out / 'decision.pt')
    d = features(model, val, device, verify=True)
    probs, pol = policy_scores(d, nets, q_model, temps)
    results, _ = run_policies(d, pol, frozen)
    matched = (d['y'] >= 0) & (expit(d['z'].max(1)) >= .25)
    conditional_scores = {k: conditional(p[matched], d['y'][matched]) for k, p in probs.items()}
    return dict(policy=params, deploy=deploy, tuning=tuning, val=results, conditional=conditional_scores,
                val_images=len(val), val_boxes=len(d['labels']), queries=len(d['y']),
                probe_sha256=digest(out / 'decision.pt'))


def main():
    parser = argparse.ArgumentParser()
    for opt in ('data', 'val-gt', 'weights', 'out'):
        parser.add_argument('--' + opt, type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    data, out = args.data.resolve(), args.out
    assignment, groups = partition(data)
    assert digest(args.val_gt) == GT and digest(args.weights) == args.sha256
    train = old._load_yolo_split_annotations(data / 'images/train')
    assert len(train) == 3105 and sum(len(t['annotations']) for t in train) == 28035
    assert {it['file_name'] for it in train} == set(assignment)
    val = old._load_coco_val_items(args.val_gt, data / 'images/val')
    assert not set(assignment).intersection(it['file_name'] for it in val)
    assert len(set(it['file_name'] for it in val)) == 385
    out.mkdir(exist_ok=True, parents=True)
    if (out / 'result.json').exists():
        raise FileExistsError(out)
    device = torch.device(args.device)
    model, _ = attempt_load_one_weight(str(args.weights), device=device, fuse=False)
    model.eval().requires_grad_(False)
    before = old._model_param_sha256(model)
    result = evaluate(model, train, val, assignment, out, device)
    after = old._model_param_sha256(model)
    assert before == after and digest(args.weights) == args.sha256
    result.update(detector_sha256=args.sha256, state_before=before, state_after=after, groups=groups,
                  script_sha256=digest(Path(__file__)), manifest=MANIFEST, val_gt=GT,
                  role_counts={k: list(assignment.values()).count(k) for k in ROLES})
    tmp = out / 'result.tmp'
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(out / 'result.json')
    print('PASS', args.sha256, result['role_counts'], result['deploy'])


if __name__ == '__main__':
    main()
