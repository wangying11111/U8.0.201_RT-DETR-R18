from pathlib import Path
import json
D=Path(__file__).resolve().parent;x=json.loads((D/'diagnosis.json').read_text());
def pct(x):return '—' if x is None else f'{x*100:.2f}%'
lines=['# R18 tomato_clean_v2 验证集诊断','', '仅评估 val；test 未用于模型推理或评分。AP/AR 使用 pycocotools COCOeval，P/R 为 conf≥0.25、IoU=0.5 的固定点统计；混淆矩阵采用类无关贪心匹配，口径不同。','','## 光照','','|光照|图片|GT|P|R|AP50|AP50–95|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,v in x['lights'].items():
 c=v['point_counts']['micro'];a=v['coco'];lines.append(f"|{k}|{v['images']}|{c['GT']}|{pct(c['P'])}|{pct(c['R'])}|{pct(a['AP50'])}|{pct(a['AP'])}|{c['FN']}|")
lines+=['','## 成熟度','','|类别|GT|P|R|AP50|AP50–95|FN|','|---|---:|---:|---:|---:|---:|---:|']
for k,v in x['categories'].items():lines.append(f"|{k}|{v['GT']}|{pct(v['P'])}|{pct(v['R'])}|{pct(v['AP50'])}|{pct(v['AP'])}|{v['FN']}|")
lines+=['','## 混淆矩阵','','行真值，列预测，background 为未匹配。','','|真值\\预测|immature|half|ripe|background|','|---|---:|---:|---:|---:|']
for name,row in zip(x['confusion']['labels'],x['confusion']['matrix']):lines.append('|'+name+'|'+'|'.join(str(i) for i in row)+'|')
lines+=['','## COCO 原图尺度','','|尺度|AP50–95|AR100|','|---|---:|---:|']
for n,k in [('small','S'),('medium','M'),('large','L')]:lines.append(f"|{n}|{pct(x['whole_coco']['AP_'+k])}|{pct(x['whole_coco']['AR_'+k])}|")
lines+=['','small/medium/large 按原图目标框面积阈值 32² 和96²划分；AR100 跨 IoU 阈值平均。所有结果仅反映当前清洗划分；零哈希候选不能证明真实场景完全独立。','','完整数据见 [diagnosis.json](diagnosis.json)，验证真值和预测保存在本目录。']

from contextlib import redirect_stdout
import csv
import io
from statistics import mean

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def sodium_ripe_ap(folder):
    gt = json.loads((folder / 'val_gt.json').read_text())
    predictions = json.loads((folder / 'inference/r18_val/predictions.json').read_text())
    image_ids = {
        img['id']: idx
        for idx, img in enumerate(gt['images'], 1)
        if Path(img['file_name']).stem.startswith('钠黄光_')
    }
    ripe_id = next(cat['id'] for cat in gt['categories'] if cat['name'] == 'ripe')
    gt['images'] = [{**img, 'id': image_ids[img['id']]} for img in gt['images'] if img['id'] in image_ids]

    def matching_rows(rows):
        return [
            {**row, 'image_id': image_ids[row['image_id']]}
            for row in rows
            if row['image_id'] in image_ids and row['category_id'] == ripe_id
        ]

    gt['annotations'] = matching_rows(gt['annotations'])
    with redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(matching_rows(predictions)), 'bbox')
        evaluator.params.catIds = [ripe_id]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return float(evaluator.stats[0])


comparison = [
    '## R18 随机种子复验', '',
    '两次均从同一预训练权重训练，使用相同的场景划分和 150 轮上限。训练器按验证 mAP50–95 保存最佳权重，下表用 pycocotools 对各自的最佳权重复评。', '',
    '|种子|最佳轮|实际轮数|P|R|mAP50|mAP50–95|钠黄光 ripe AP50–95|',
    '|---:|---:|---:|---:|---:|---:|---:|---:|',
]
trends = [
    '', '## 简要分析', '',
    '|种子|最佳轮 → 停止轮 train/cls|最佳轮 → 停止轮 val/cls|两个 10 轮区间的平均 val/cls|截至最佳轮的 10 轮平均 mAP50–95|最后 10 轮平均 mAP50–95|',
    '|---:|---:|---:|---:|---:|---:|',
]
scores = []
changes = []
for seed, folder in [(0, D.with_name('r18_tomato_clean_v2_e150_p40_seed0')), (1, D)]:
    result = json.loads((folder / 'diagnosis.json').read_text())
    with next(folder.glob('runs/train/*/results.csv')).open() as handle:
        history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    metric = 'metrics/mAP50-95(B)'
    best = max(history, key=lambda row: (row[metric], row['epoch']))
    epoch = int(best['epoch'])
    last = history[-1]
    point = result['overall_point_counts']['micro']
    coco = result['whole_coco']
    comparison.append(
        f"|{seed}|{epoch}|{len(history)}|{pct(point['P'])}|{pct(point['R'])}|"
        f"{pct(coco['AP50'])}|{pct(coco['AP'])}|{pct(sodium_ripe_ap(folder))}|"
    )
    peak_window = mean(r[metric] for r in history[max(epoch - 10, 0):epoch])
    final_window = mean(r[metric] for r in history[-10:])
    peak_cls = mean(r['val/cls_loss'] for r in history[max(epoch - 10, 0):epoch])
    final_cls = mean(r['val/cls_loss'] for r in history[-10:])
    trends.append(
        f"|{seed}|{best['train/cls_loss']:.4f} → {last['train/cls_loss']:.4f}|"
        f"{best['val/cls_loss']:.4f} → {last['val/cls_loss']:.4f}|"
        f"{peak_cls:.4f} → {final_cls:.4f}|{pct(peak_window)}|{pct(final_window)}|"
    )
    scores.append(coco['AP'])
    changes.append(100 * (final_window - peak_window))
trends += [
    '', f'种子 1 与种子 0 的最佳权重验证 mAP50–95 相差 {(scores[1] - scores[0]) * 100:+.2f} 个百分点。'
    f'按训练器逐轮记录比较两个 10 轮区间，种子 0 的变化为 {changes[0]:+.2f} 个百分点，种子 1 为 {changes[1]:+.2f} 个百分点。',
    '',
    '种子 1 在最佳轮和末轮的分类验证损失接近，按 10 轮均值看仍有轻微上升。两次复验观察到的后期回落幅度不同。现有结果支持保留原基线、早停和最佳权重选择规则，暂缓调整权重衰减。',
    '',
    '同一固定阈值下，种子 0 与种子 1 分别检出 3114 和 3115 个真值框，误报从 1369 增至 1652，解释了召回率接近而精确率下降的现象。钠黄光成熟果共 126 个真值框，该子集的 AP 波动明显大于整体。两个种子共享同一验证集，跨种子差异只反映这两次训练。测试集继续封存。',
]
lines[4:4] = comparison + trends + ['']
(D / '验证集诊断.md').write_text('\n'.join(lines) + '\n')
