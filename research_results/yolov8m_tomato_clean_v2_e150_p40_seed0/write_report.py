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
(D/'验证集诊断.md').write_text('\n'.join(lines)+'\n')
