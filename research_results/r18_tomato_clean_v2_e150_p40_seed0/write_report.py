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
    '## 训练周期对照', '',
    '三组使用各自最佳权重，在同一验证集复评。钠黄光 ripe 子集共有 126 个真值框。', '',
    '|轮数上限|完成轮数|最佳轮|总体 P|总体 R|mAP50|mAP50–95|钠黄光 ripe AP50–95|钠黄光 ripe R|',
    '|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
]
histories = []
for limit, folder in [
    (100, D.parent / 'r18_tomato_clean_v2_e100_p40_seed0'),
    (150, D),
    (200, D.parent / 'r18_tomato_clean_v2'),
]:
    result = json.loads((folder / 'diagnosis.json').read_text())
    with next(folder.glob('runs/train/*/results.csv')).open() as f:
        history = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(f)]
    histories.append(history)
    best = max(history, key=lambda row: row['metrics/mAP50-95(B)'])
    point = result['overall_point_counts']['micro']
    coco = result['whole_coco']
    ripe = result['lights']['钠黄光']['point_counts']['per_class']['ripe']
    comparison.append(
        f"|{limit}|{len(history)}|{int(best['epoch'])}|{pct(point['P'])}|{pct(point['R'])}|"
        f"{pct(coco['AP50'])}|{pct(coco['AP'])}|{pct(sodium_ripe_ap(folder))}|{pct(ripe['R'])}|"
    )

comparison += [
    '', '以下为三次实验共同完成轮次的区间均值。', '',
    '|轮次|100 轮 val/cls_loss|150 轮 val/cls_loss|200 轮 val/cls_loss|100 轮 mAP50–95|150 轮 mAP50–95|200 轮 mAP50–95|',
    '|---|---:|---:|---:|---:|---:|---:|',
]
common_epochs = min(map(len, histories))
for start in range(0, common_epochs, 10):
    end = min(start + 10, common_epochs)
    losses = [f"{mean(r['val/cls_loss'] for r in h[start:end]):.4f}" for h in histories]
    scores = [pct(mean(r['metrics/mAP50-95(B)'] for r in h[start:end])) for h in histories]
    comparison.append('|' + '|'.join([f'{start+1}–{end}', *losses, *scores]) + '|')
lines[4:4] = comparison + ['']
(D/'验证集诊断.md').write_text('\n'.join(lines)+'\n')
