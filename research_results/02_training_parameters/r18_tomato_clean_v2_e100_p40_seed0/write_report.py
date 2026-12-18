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
import csv

baseline = D.parent / 'r18_tomato_clean_v2'
comparison = [
    '## 训练周期对照', '',
    '两组都以各自最佳权重在同一验证集复评。P、R 使用相同的固定阈值。', '',
    '|轮数上限|完成轮数|最佳轮|P|R|AP50|AP50–95|',
    '|---:|---:|---:|---:|---:|---:|---:|',
]
histories = []
for limit, folder in [(200, baseline), (100, D)]:
    result = json.loads((folder / 'diagnosis.json').read_text())
    with next(folder.glob('runs/train/*/results.csv')).open() as f:
        history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    histories.append(history)
    best = max(history, key=lambda row: row['metrics/mAP50-95(B)'])
    point = result['overall_point_counts']['micro']
    coco = result['whole_coco']
    comparison.append(f"|{limit}|{len(history)}|{int(best['epoch'])}|{pct(point['P'])}|{pct(point['R'])}|{pct(coco['AP50'])}|{pct(coco['AP'])}|")
comparison += ['', '以下按两次实验均已完成的轮次比较，每行取该区间逐轮均值。', '',
               '|轮次|200 轮方案 val/cls_loss|100 轮方案 val/cls_loss|200 轮方案 mAP50–95|100 轮方案 mAP50–95|',
               '|---|---:|---:|---:|---:|']
from statistics import mean
for start in range(0, min(map(len, histories)), 10):
    end = min(start + 10, *map(len, histories))
    cls = [mean(r['val/cls_loss'] for r in h[start:end]) for h in histories]
    ap = [mean(r['metrics/mAP50-95(B)'] for r in h[start:end]) for h in histories]
    comparison.append(f'|{start+1}–{end}|{cls[0]:.4f}|{cls[1]:.4f}|{pct(ap[0])}|{pct(ap[1])}|')
lines[4:4] = comparison + ['']
(D/'验证集诊断.md').write_text('\n'.join(lines)+'\n')
