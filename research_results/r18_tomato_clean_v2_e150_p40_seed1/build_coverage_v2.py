"""Extend frozen val with complete paired training clusters, using only coverage and loose hash edges."""
import csv
import hashlib
import itertools
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

audit = Path(__file__).resolve().parents[1]
base = audit.parent / 'dataset'
old = base / 'tomato_clean'
dest = base / 'tomato_clean_v2'
if dest.exists():
    raise FileExistsError(dest)
rows = list(csv.DictReader((old / 'manifest.csv').open(encoding='utf-8-sig')))
lookup = {(r['light'], int(r['index'])): r for r in rows}
items = json.loads((audit / 'hashes.json').read_text())
assert len(lookup) == len(items) == 4000
edges = np.load(audit / 'hash_edges.npz')['edges']
clusters = defaultdict(set)
labels = {}
for r in rows:
    if r['light'] == '微弱光' and r['split'] == 'train':
        idx = int(r['index'])
        clusters[int(r['cluster'])].add(idx)
        labels[idx] = Counter(line.split()[0] for line in (old / r['new_label']).read_text().splitlines() if line.strip())
        mate = lookup['人工光', idx]
        assert (mate['split'], mate['cluster']) == ('train', r['cluster'])

# Only edges between newly reassigned units and retained training frames can become cross-split.
neighbors = defaultdict(set)
for i, j, _, _ in edges:
    a, b = (items[int(k)] for k in (i, j))
    for s, t in ((a,b), (b,a)):
        if s['light'] in ('人工光','微弱光') and lookup[s['light'], s['index']]['split'] == lookup[t['light'],t['index']]['split'] == 'train':
            neighbors[s['index']].add(t['index'] if t['light'] in ('人工光','微弱光') else -1)
training = sum(labels.values(), Counter())
val0 = Counter()
for r in rows:
    if r['light'] == '微弱光' and r['split'] == 'val':
        val0.update(line.split()[0] for line in (old / r['new_label']).read_text().splitlines() if line.strip())
assert val0 == {'0':55, '1':39}
best = None
for size in (2, 3):
    for group in itertools.combinations(sorted(clusters), size):
        moved = set.union(*(clusters[c] for c in group))
        drop = {i for i in moved if neighbors[i] - moved}
        keep = moved - drop
        positives = {i for i in keep if labels[i]['2']}
        if len(positives) < 15 or any(len(positives & clusters[c]) < 4 for c in group) or 129 + 2*len(drop) > 200:
            continue
        counts = val0 + sum((labels[i] for i in keep), Counter())
        # Target similar light coverage to natural (95) and sodium (96), then weak-light maturity proportions.
        score = (abs(65 + len(keep) - 96), sum(abs(counts[str(c)] / sum(counts.values()) - training[str(c)] / sum(training.values())) for c in range(3)), len(drop), group)
        if best is None or score < best[0]:
            best = score, group, moved, drop
if best is None:
    raise RuntimeError('No qualifying cluster allocation')
_, group, moved, drop = best
stats = defaultdict(lambda: defaultdict(lambda: dict(images=0, boxes=[0,0,0], ripe_positive_images=0)))
stage = Path(tempfile.mkdtemp(prefix='.tomato_clean_v2_', dir=base))
try:
    for r in rows:
        idx = int(r['index'])
        split = r['split']
        if r['stream'] == 'paired' and idx in moved:
            assert split == 'train'
            split = 'quarantine' if idx in drop else 'val'
        old_image, old_label = (old / r[k] for k in ('new_image','new_label'))
        r['v1_split'], r['split'] = r['split'], split
        for k, source, folder in [('new_image',old_image,'images'),('new_label',old_label,'labels')]:
            rel = Path(folder) / split / source.name
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if k == 'new_image':
                target.symlink_to(os.path.relpath(source, target.parent))
            else:
                shutil.copyfile(source, target)
            r[k] = str(rel)
        assert hashlib.sha256((stage / r['new_label']).read_bytes()).hexdigest() == r['clean_label_sha256']
        rec = stats[split][r['light']]
        counts = Counter(line.split()[0] for line in old_label.read_text().splitlines() if line.strip())
        rec['images'] += 1
        rec['ripe_positive_images'] += int(counts['2'] > 0)
        for c in range(3):
            rec['boxes'][c] += counts[str(c)]
    assert all(min(s['boxes']) > 0 for s in stats['val'].values())
    assert all(r['v1_split'] == 'test' for r in rows if r['split'] == 'test')
    assert all(r['split'] == 'test' for r in rows if r['v1_split'] == 'test')
    with (stage / 'manifest.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (stage / 'tomato_clean_v2.yaml').write_text(f'path: {dest}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 3\nnames: [immature, half, ripe]\n')
    result = {'parent_manifest_sha256': hashlib.sha256((old/'manifest.csv').read_bytes()).hexdigest(), 'moved_paired_clusters': group, 'additional_quarantine_images':2*len(drop), 'counts': stats}
    (stage / 'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    # Independently recompute both hashes from all retained images with the original verifier.
    import subprocess, sys
    verifier = (Path(__file__).parent / 'verify_frozen.py').read_text()
    verifier = verifier.replace("D=ROOT/'dataset/tomato_clean'", f'D=Path({str(stage)!r})').replace("'tomato_clean.yaml'", "'tomato_clean_v2.yaml'")
    subprocess.run([sys.executable,'-c',verifier.replace('P=Path(__file__).resolve()', 'P=Path('+repr(str(Path(__file__).resolve()))+')')],check=True)
    os.rename(stage,dest)
    print(json.dumps(result,ensure_ascii=False))
except BaseException:
    shutil.rmtree(stage, ignore_errors=True)
    raise
