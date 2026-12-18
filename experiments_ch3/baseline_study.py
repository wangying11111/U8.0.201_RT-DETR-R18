"""Isolated native R18 study. Run as a module from the repository root."""
import fcntl
import json
import statistics as st
import subprocess
import sys
from pathlib import Path
from .compare_val_thresholds import BASE, evaluate, predictions, load
from .common_eval import _sodium_ripe_ap, parse_results_csv, sha256_file
from .run_ch3_queue import ROOT, STUDY
from .publish import publish_result

OUT=ROOT/'runs_ch3/baseline_study'
OLD=ROOT.parent/'experiments'
DIGEST=sha256_file(OLD/BASE/'val_gt.json')
REPORT=OUT/'README.md'


def metrics(folder):
    points,_,_,iou=evaluate(folder,DIGEST)
    diag=load(folder/'diagnosis.json')
    sodium=_sodium_ripe_ap(load(folder/'val_gt.json'),predictions(folder))
    row={k:100*diag['whole_coco'][k] for k in ('AP50','AP','AP_S','AP_M','AP_L')}
    row.update({k:100*v['coco']['AP'] for k,v in diag['lights'].items()})
    row['钠黄光 ripe']=100*sodium
    row.update({k:100*v['AP'] for k,v in diag['categories'].items()})
    row.update({f'AP{k}':100*v for k,v in zip((85,90,95),iou[-3:])})
    row['最佳 F1']=100*points['最佳 F1'][3]
    for k in (80,85,87):
        point=points.get(f'R≥{k}%')
        row[f'FP@R{k}']=int(point[5]) if point else '未达到'
    csv,=list(folder.glob('*/**/results.csv'))
    history=parse_results_csv(csv)
    ep=lambda r:int(float(r['epoch']))
    peak=max(history,key=lambda r:(float(r['metrics/mAP50-95(B)']),ep(r)))
    row['峰值轮']=ep(peak)
    row['停止轮']=ep(history[-1])
    for key in ('cls','giou','l1'):
        col=f'val/{key}_loss'
        if col not in peak:
            continue
        low=min(history,key=lambda r:float(r[col]))
        row[key+'最低值']=float(low[col])
        row[key+'最低轮']=ep(low)
        if key=='cls':
            row['末10轮分类回升%']=100*(st.mean(float(r[col]) for r in history[-10:])/float(low[col])-1)
    return row


def table(rows,stats=False):
    lines=['|指标|'+'|'.join(rows)+('|均值 ± 样本标准差' if stats else '')+'|',
           '|---|'+'---:|'*(len(rows)+stats)]
    for k in next(iter(rows.values())):
        values=[v.get(k,'—') for v in rows.values()]
        fmt=lambda x: str(x) if not isinstance(x,float) else format(x,'.5f' if '最低值' in k else '.2f')
        cells=list(map(fmt,values))
        if stats:
            cells.append(fmt(st.mean(values))+' ± '+fmt(st.stdev(values)) if len(values)==3 and not any(isinstance(x,str) for x in values) else '待齐')
        lines.append('|'+k+'|'+'|'.join(cells)+'|')
    return lines


def report(rows):
    seeds={k:v for k,v in rows.items() if k.startswith('seed')}
    other={k:v for k,v in rows.items() if k not in ('seed1','seed2')}
    lines=['# 原生 R18 基线与输入排查','','仅 tomato_clean_v2 验证集，385 张图、3582 个框。AP 和 F1 用百分数，AP 指 COCO AP50–95。FP 为 IoU 0.5 下达到目标召回的最高阈值对应总误报。峰值取 CSV 的 mAP50–95 最高轮，COCO 指标复算自各自 best.pt。分类回升比较末十轮均值与全程最低值。YOLO 的损失定义不同，缺项留空。','','## 三种子基准','',*table(seeds,True),'','## 输入对照','',*table(other),'','## 判定','']
    if len(seeds)==3:
        vals=[r['AP'] for r in seeds.values()]
        lines.append(f"三种子 AP 为 {st.mean(vals):.2f} ± {st.stdev(vals):.2f}%。三个样本仅描述波动。")
    ref=rows['seed0']
    passed=[]
    for name in ('hsv_mild','hsv_zero','letterbox'):
        if name not in rows:
            continue
        r=rows[name]
        diff={k:r[k]-ref[k] for k in ('AP','AP_M','AP_S','AP_L','钠黄光','钠黄光 ripe','cls最低轮','末10轮分类回升%')}
        ok=diff['AP']>=.4 and diff['AP_M']>0 and diff['钠黄光']>0
        if ok:
            passed.append(name)
        lines+=['',name+' 相对 seed0 的变化为 '+ '，'.join(f'{k} {v:+.2f}' for k,v in diff.items())+'。'+
                ('分类最低轮推迟且回升减弱。' if diff['cls最低轮']>0 and diff['末10轮分类回升%']<0 else '未同时观察到分类最低轮推迟和回升减弱。')]
    if len(other)==6:
        if passed:
            winner=max(passed,key=lambda k:rows[k]['AP'])
            lines+=['',f'优先复核 {winner}，通过 AP 至少增加 0.4 个百分点且中目标、钠黄光同步改善的筛选条件。多种子复核前保留原基线。']
            if 'letterbox' in passed and len(passed)>1:
                lines+=['','建议经确认后仅补一组 LetterBox 与达标 HSV 中 AP 最高者的组合。']
        else:
            lines+=['','无方案通过 AP 提高至少 0.4 个百分点且中目标、钠黄光同步改善的筛选条件。后续统一沿用原输入和 HSV。']
    else:
        lines+=['','四组尚未齐备，暂不更改基线。']
    lines+=['','两种 HSV 均把亮度扰动改为 0.3。两者互比同时改变色相与饱和度。LetterBox 同时改变几何形变、填充与有效分辨率。YOLO 仅作参考。单种子筛选不等同于统计显著。']
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows={f'seed{i}':metrics(OLD/(BASE[:-1]+str(i))) for i in (0,1)}
    for model in ('yolov8m','yolov10m'):
        rows[model]=metrics(OLD/'yolo_comparison_v2'/model)
    report(rows)
    if '--controls' in sys.argv:
        return
    from .check_geometry import check
    check()
    for name in STUDY:
        seed=2 if name=='seed2' else 0
        folder=OUT/f'r18_baseline_{name}_seed{seed}'
        with (OUT/(name+'.log')).open('a') as log:
            print('START',name,flush=True)
            subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--variants','baseline',
                            '--recipe',name,'--seed',str(seed),'--out-root',str(OUT),'--device','0',
                            '--skip-verify','--resume-incomplete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows[name]=metrics(folder)
        report(rows)
        while True:
            try:
                publish_result(ROOT,folder,REPORT)
                break
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                import time
                print(exc,flush=True)
                time.sleep(90)
        print('PUBLISHED',name,flush=True)

if __name__=='__main__':
    main()
