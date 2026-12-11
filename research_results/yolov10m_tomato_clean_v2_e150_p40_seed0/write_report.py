from pathlib import Path
import json
D=Path(__file__).resolve().parent;x=json.loads((D/'diagnosis.json').read_text());
def pct(x):return '—' if x is None else f'{x*100:.2f}%'
lines=['# YOLO tomato_clean_v2 验证集诊断','', '仅评估 val；test 未用于模型推理或评分。AP/AR 使用 pycocotools COCOeval，P/R 为 conf≥0.25、IoU=0.5 的固定点统计；混淆矩阵采用类无关贪心匹配，口径不同。','','## 光照','','|光照|图片|GT|P|R|AP50|AP50–95|FN|','|---|---:|---:|---:|---:|---:|---:|---:|']
overall=x['overall_point_counts']['micro']; coco=x['whole_coco']
lines[4:4]=['## 总体','', '|P|R|AP50|AP50–95|','|---:|---:|---:|---:|',f"|{pct(overall['P'])}|{pct(overall['R'])}|{pct(coco['AP50'])}|{pct(coco['AP'])}|",'']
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
import re

history_file = next(D.glob('runs/*/results.csv'))
with history_file.open() as handle:
    history = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
best = max(history, key=lambda row: row['metrics/mAP50-95(B)'])
last = history[-1]
base = json.loads((D.parents[1] / 'r18_tomato_clean_v2_e150_p40_seed0' / 'diagnosis.json').read_text())
point = x['overall_point_counts']['micro']
reference = base['overall_point_counts']['micro']
ripe = x['lights']['钠黄光']['point_counts']['per_class']['ripe']
train_start, train_end = best['train/cls_loss'], last['train/cls_loss']
val_start, val_end = best['val/cls_loss'], last['val/cls_loss']
lines += [
    '', '## 简要分析', '',
    f"按训练器验证 mAP50–95 选择的最佳轮次为第 {int(best['epoch'])} 轮，训练结束于第 {len(history)} 轮。",
    f"最佳权重在相同 val 上经 pycocotools 复评，总体 AP50–95 为 {pct(x['whole_coco']['AP'])}，R18 基线为 {pct(base['whole_coco']['AP'])}。",
    f"固定 conf≥0.25、IoU=0.5 时，P 为 {pct(point['P'])}、R 为 {pct(point['R'])}，R18 分别为 {pct(reference['P'])}、{pct(reference['R'])}。",
    f"从最佳轮至末轮，训练分类损失由 {train_start:.4f} 变为 {train_end:.4f}，验证分类损失由 {val_start:.4f} 变为 {val_end:.4f}。",
    f"钠黄光成熟果的固定阈值召回率为 {pct(ripe['R'])}，正确检出 {ripe['TP']}/{ripe['GT']}，该子集样本有限。",
    '各模型损失定义、预处理和后处理可能不同，结果为单个种子。以上仅为验证集结果，test 未评测。',
]

if D.name == 'yolov10m':
    lines += ['', '该版 YOLOv10m 导出的三类预测编号为 1、2、3。复评时按类别顺序映射到真值的 0、1、2，原预测文件保留。']

(D/'验证集诊断.md').write_text('\n'.join(lines)+'\n')
