"""Paired val-only seed estimates and the FR decision in existing chapter tables."""
import json
import re
from statistics import mean, stdev
from pathlib import Path
from experiments_ch3.topic_rows import ROOT, TOPICS, insert, row, replace_line
from experiments_ch3.baseline_study import metrics
from experiments_ch3.common_eval import sha256_file

RUNS = ROOT/'runs_ch3'
OUT = RUNS/'seed_fr'
R18 = [ROOT.parent/'experiments'/f'r18_tomato_clean_v2_e150_p40_seed{i}' for i in (0,1)] + [
    RUNS/'baseline_study/r18_baseline_seed2_seed2']
IA = [RUNS/'r18_iasffm_baseline_seed0'] + [OUT/f'r18_iasffm_baseline_seed{i}' for i in (1,2)]


def measured(folder):
    cache = OUT/(folder.name+'.metrics.json')
    digest = sha256_file(folder/'diagnosis.json') + sha256_file(folder/'inference/r18_val/predictions.json')
    if cache.exists() and json.loads(cache.read_text())['digest'] == digest:
        return json.loads(cache.read_text())['row']
    values = metrics(folder)
    cache.write_text(json.dumps(dict(digest=digest,row=values),ensure_ascii=False))
    return values


def paired():
    base, ia = [[measured(p) for p in paths] for paths in (R18,IA)]
    lines = ['### 2.4 IA-SFFM 与原生 R18 的同种子复核','',
             'AP、F1 和分类回升用百分数，损失为原值，FP 为个数。按 seed 0、1、2 配对，差值为 IA-SFFM 减 R18，报告样本标准差。峰值轮取逐轮验证 mAP50–95 最大值，COCO 指标取 best.pt。','',
             row('指标','R18 0','R18 1','R18 2','R18 均值 ± SD','IA 0','IA 1','IA 2','IA 均值 ± SD','配对差均值 ± SD'),row('---',*(['---:']*9))]
    for key in base[0]:
        x,y = [[m[key] for m in group] for group in (base,ia)]
        def fmt(z):
            if not isinstance(z,(int,float)): return str(z)
            return f'{z:.5f}' if '最低值' in key else f'{z:.2f}'
        def avg(z):
            if not all(isinstance(e,(float,int)) for e in z): return '—'
            return fmt(mean(z))+' ± '+fmt(stdev(z))
        diffs = [b-a for a,b in zip(x,y)] if all(isinstance(e,(float,int)) for e in x+y) else []
        lines.append(row('AP50–95' if key=='AP' else key,*map(fmt,x),avg(x),*map(fmt,y),avg(y),avg(diffs) if diffs else '—'))
    ds = [b['AP']-a['AP'] for a,b in zip(base,ia)]
    wins = sum(d>0 for d in ds)
    text = (f"三种子 AP50–95 均值为 R18 {mean(m['AP'] for m in base):.2f}%、IA-SFFM {mean(m['AP'] for m in ia):.2f}%。"
            f"配对变化 {mean(ds):+.2f} ± {stdev(ds):.2f} 个百分点，{wins}/3 个种子提升，"
            f"范围 {min(ds):+.2f} 至 {max(ds):+.2f}。三次重复仅用于判断稳定性，不能证明统计显著或把差异归因于单一机制。")
    return '\n'.join(lines+['',text,'']),text,mean(ds)>0 and wins>=2


def seed_edit(work,folder,seed):
    chapter=work/TOPICS.parent
    index=chapter/'README.md'
    topic=work/TOPICS/'01_模型改进.md'
    name=folder.name
    a,t=index.read_text(),topic.read_text()
    label=f'iasffm (seed{seed})'
    if f']({name}/)' in a:
        if f'](../{name}/)' not in t or f'| `{label}` |' not in t:
            raise ValueError('Incomplete seed entry')
        return [index,topic]
    if not a.count('| 序号 | 原始实验目录') or '| 模型 | 最佳轮 / 总轮 | AP50 | AP50–95 | 较基线 | AP_M | AP_S | 钠黄光 AP | 钠黄光 ripe | 最佳 F1 | FP@R85% ↓ | `cls最低轮` |' not in t:
        raise ValueError('Changed table layout')
    count=lambda text:max(map(int,re.findall(r'^\| (\d+) \| ',text,re.M)))
    total,n=count(a),count(t)
    a=insert(a,'| 序号 | 原始实验目录',row(total+1,f'[{name}]({name}/)',f'`{label}`','仅更换随机种子，与同种子原生 R18 配对'))
    a=a.replace(f'{total} 组',f'{total+1} 组').replace(f'{n} 组单结构',f'{n+1} 组单结构').replace(f'{n} 组，详见 [01',f'{n+1} 组，详见 [01')
    a=a.replace('`seed=0` 单种子初筛','`seed=0` 初筛，标注 seed 1/2 的行用于复核')
    t='\n'.join(x.replace(f'{n} 组',f'{n+1} 组') if x.startswith('#') else x for x in t.splitlines())+'\n'
    t=t.replace('`seed=0`，全部','未注明种子时为 seed 0，全部').replace('（`seed=0`, `val`）','（按行标注种子，`val`）')
    t=insert(t,'| 序号 | 实验',row(n+1,f'[{label}](../{name}/)',f'R18 seed{seed}','IA-SFFM 结构与配方不变','+33.6K','估计同种子净收益'))
    s=json.loads((folder/'summary.json').read_text())
    m=measured(folder)
    delta=m['AP']-measured(R18[seed])['AP']
    t=insert(t,'| 模型 | 最佳轮',row(f'`{label}`',f"{s['best_epoch']} / {s['epochs_completed']}",f"{m['AP50']:.2f}%",f"{m['AP']:.2f}%",f'{delta:+.2f}',
           *[f'{m[k]:.2f}%' for k in ('AP_M','AP_S','钠黄光','钠黄光 ripe','最佳 F1')],m['FP@R85'],m['cls最低轮']))
    anchor='## 三、客观分析与最终决策'
    if anchor not in t: raise ValueError('Decision heading changed')
    extra=[]
    if seed==1:
        t=t.replace('锁定保留为创新一：`IA-SFFM`（立即冻结，不再改动）','IA-SFFM 的同种子验证')
        if '   - 相对真实 3 种子基线均值' in t:
            t=replace_line(t,'   - 相对真实 3 种子基线均值','   - 同为 seed 0 时，IA-SFFM 总 AP 比原生 R18 高 0.43 个百分点，AP_S 高 4.28 个百分点，钠黄光 AP 高 1.59 个百分点，FP@R85 减少 209 个。跨种子结论以配对结果为准。')
        a=a.replace('冻结 **`IA-SFFM`**','复核 **`IA-SFFM`**')
        t=t.replace(anchor,anchor+f'\n\n同种子复核进度：seed 1 的 AP50–95 变化 {delta:+.2f} 个百分点，等 seed 2 后判断稳定性。')
    else:
        table,decision,keep=paired()
        chapter_analysis=chapter/'数据分析.md'
        overview=chapter.parent/'README.md'
        stats=[measured(folder) for folder in IA]
        value=lambda k:mean(z[k] for z in stats)
        recommendation='保留为复核候选' if keep else '暂不锁定单模块'
        b=chapter_analysis.read_text()
        if 'IA-SFFM 三种子均值' not in b:
            b=insert(b,'| 模型 | 所属专题',row('**IA-SFFM 三种子均值**','01 模型改进',
                *[f'{value(k):.2f}%' for k in ('AP50','AP','AP_M','AP_S','钠黄光','钠黄光 ripe','最佳 F1')],
                f"{value('FP@R85'):.1f}",f"{value('cls最低轮'):.1f}",recommendation))
        b=replace_line(b,'1. **创新一','1. **创新一复核**。'+decision)
        chapter_analysis.write_text(b)
        overview.write_text(replace_line(overview.read_text(),'  - **创新一','  - **创新一（IA-SFFM）**。'+decision))
        extra=[chapter_analysis,overview]
        t=re.sub(r'同种子复核进度：[^\n]*',decision,t)
        t=t.replace(anchor,table+'\n---\n\n'+anchor)
        a=replace_line(a,'| **01 模型改进**',next(x for x in a.splitlines() if x.startswith('| **01 模型改进**')).rsplit('|',2)[0]+'| '+decision+' |')
    index.write_text(a)
    topic.write_text(t)
    return [index,topic,*extra]


def deep(work,folder,v,files):
    path=work/TOPICS.parent/'数据分析.md'
    s=path.read_text()
    if f'| `{v}` |' not in s.split('### 1. 中目标')[-1].split('### 2.')[0]:
        models=json.loads((folder/'maturity.json').read_text())['models']
        d=models[v]
        c,h=d['coco'],d['confusion_med']
        iou=c['med_iou']
        s=insert(s,'| 模型 | 中目标',row(f'`{v}`',f"{c['AP_M']:.2%}",f"{c['AP_M_agnostic']:.2%}",f"{c['AP_M_cls_gap']:.2%}",
            *[f"{c['med_per_class'][k]:.2%}" for k in ('immature','half','ripe')],
            f"{iou['AP_M90']:.2%} / {iou['AP_M95']:.2%}",f"{h['med_adjacent_total']} ({h['med_non_adjacent']})"))
        if v=='iasffm_fr_crr':
            _,text,stable=paired()
            ia=models['IA-SFFM']['coco']
            passed=(stable and c['AP']>max(ia['AP'],models['fr_crr']['coco']['AP']) and c['AP_M']>ia['AP_M']
                    and c['AP_M_cls_gap']<ia['AP_M_cls_gap'] and d['equal_recall']['FP_R85'] is not None
                    and d['equal_recall']['FP_R85']<=models['IA-SFFM']['equal_recall']['FP_R85'] and d['train']['cls_min_epoch']>10)
            decision=('建议下一阶段对组合做多种子确认，本轮不自动扩跑。' if passed else
                      '组合未同时满足晋级条件，停止扩展。'+('建议保留 IA-SFFM 单模块。' if stable else '建议保留原生 R18 作为稳定参照，IA-SFFM 只报告已验证的分项收益。'))
            s=replace_line(s,'1. **创新一','1. **随机种子复核**。'+text)
            s=replace_line(s,'3. **FR-CRR 验证**','3. **FR-CRR 验证**。晋级要求 IA 三种子平均增益为正且至少两次提升，组合 AP 超过两个单模块，较 IA 的 AP_M 提高、分类落差缩小、FP@R85 不增加，分类损失最低轮晚于 10。'+decision)
            overview=work/'research_results/README.md'
            o=overview.read_text()
            o=replace_line(o,'  - **创新二','  - **FR-CRR 选型**。'+decision)
            overview.write_text(o)
            files.append(overview)
            print(text,decision,flush=True)
        path.write_text(s)
    return list(dict.fromkeys(files+[path]))
