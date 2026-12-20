"""Verify validation minima and archive CPU replays into existing result folders."""
from pathlib import Path
from statistics import mean
import json
import time

from experiments_ch3.common_eval import parse_results_csv
from experiments_ch3.publish import publish_changes
from experiments_ch3.topic_rows import ROOT, TOPICS

RUNS=ROOT/'runs_ch3/seed_fr'


def minima(rows):
    values=[float(r['val/cls_loss']) for r in rows]
    return [1+min(range(w,len(values)-w),key=lambda i:mean(values[i-w:i+w+1])) for w in (0,1,2,3)]


def replay_order():
    """Dummy records only. Compare sampler indices and the worker RNG streams."""
    import torch
    import numpy as np
    import random
    from ultralytics.data.build import build_dataloader
    from ultralytics.utils.torch_utils import init_seeds
    class Trace:
        def __len__(self): return 3105
        def __getitem__(self,i): return (i,random.getrandbits(32),np.random.randint(2**31))
    def replay(seed):
        init_seeds(seed,deterministic=True)
        loader=build_dataloader(Trace(),8,4,shuffle=True,rank=-1)
        return np.stack([np.concatenate([np.stack([c.numpy() for c in row],1) for row in loader]) for _ in range(9)])
    original=replay(0)
    for seed in (1,2):
        print('Same index and worker draws over first nine epochs:',seed,np.array_equal(original,replay(seed)))


def historical():
    runs=ROOT/'runs_ch3'
    paths=[*runs.glob('r18_*/train/*/results.csv'),*runs.glob('lr_study/*/train/*/results.csv'),
           *runs.glob('baseline_study/*/train/*/results.csv'),
           *(ROOT.parent/'U8-ch3-coms/runs_ch3').glob('*/train/*/results.csv'),
           *(ROOT.parent/'experiments').glob('r18_tomato_clean_v2_e150_p40_seed*/runs/train/*/results.csv')]
    stats=[]
    for path in sorted(paths):
        if path.parent.name.startswith(('r18_mal','r18_baseline_letterbox')): continue
        rows=parse_results_csv(path)
        if len(rows)<40 or 'val/cls_loss' not in rows[0]: continue
        vals=[float(x['val/cls_loss']) for x in rows]
        ap=[float(x['metrics/mAP50-95(B)']) for x in rows]
        low=minima(rows)
        print(path.parent.name,*low,round(100*(max(ap)-ap[6]),2))
        stats.append((vals[6]<min(vals[5],vals[7]),low[0] in (6,7)))
    print('N, local e7, global e6/7',len(stats),*[sum(x) for x in zip(*stats)])


def archive(name):
    folder=RUNS/name
    data=folder/'val_cls_components.json'
    values=json.loads(data.read_text())
    rows=parse_results_csv(folder/'train'/name/'results.csv')
    low=minima(rows)
    components={'iou_floor':'正样本 IoU 软标签熵项','positive_excess':'正样本分数偏差','wrong_class':'匹配框的其他类别','unmatched':'未匹配查询'}
    summary=f"单轮与 3、5、7 轮居中均值最低轮依次为 {'、'.join(map(str,low))}。"
    if all(k in values for k in ('6','7','8')):
        delta={k:values['7'][k]-(values['6'][k]+values['8'][k])/2 for k in components}
        total=sum(delta.values())
        error=max(values[k]['replay_gap'] for k in ('6','7','8'))
        if error<0.005 and abs(total)>2*error:
            summary+=f"第 7 轮相对第 6、8 轮均值变化 {total:+.4f}，"+'、'.join(f'{components[k]} {x:+.4f}' for k,x in delta.items())+f'。这三轮回放与日志最大差 {error:.4f}。'
        else:
            summary+='回放精度不足以分辨相邻轮次差异，不作分项归因。'
    rel=TOPICS.parent/name
    def stage(work):
        target=work/rel/data.name
        topic=work/TOPICS/('03_模块组合.md' if 'iasffm_fr_crr' in name else '01_模型改进.md')
        if (work/rel/'summary.json').read_bytes()!=(folder/'summary.json').read_bytes():
            raise ValueError('Published run differs')
        if target.exists() and target.read_bytes()!=data.read_bytes():
            raise ValueError('Conflicting diagnostics')
        target.write_bytes(data.read_bytes())
        text=topic.read_text()
        anchor='## 三、客观'
        if anchor not in text: raise ValueError('New topic structure')
        if f'../{name}/{data.name}' not in text:
            heading=next(line for line in text.splitlines() if line.startswith(anchor))
            topic.write_text(text.replace(heading,heading+f'\n\n[{name} 分类损失分解](../{name}/{data.name})。'+summary))
        return [topic,target]
    publish_changes(ROOT,[TOPICS,rel],stage,'Add validation loss decomposition for '+name)
    print(name,summary,flush=True)


def follow():
    for v,seed in (('iasffm',1),('iasffm',2),('fr_crr',0),('iasffm_fr_crr',0)):
        name=f'r18_{v}_baseline_seed{seed}'
        while 'Archived and verified '+name not in (RUNS/'queue.log').read_text():
            time.sleep(60)
        archive(name)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--follow']:
        follow()
    elif sys.argv[1:]==['--order']:
        replay_order()
    else:
        historical()
