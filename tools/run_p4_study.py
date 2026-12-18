"""Run from the training checkout after successful real-weight preflight."""
from pathlib import Path
from datetime import datetime, timedelta
import fcntl
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments_ch3.baseline_study import BASE, OLD, metrics, table
from experiments_ch3.run_ch3_queue import RECIPE_MAP
from experiments_ch3.common_eval import sha256_file
from tempfile import TemporaryDirectory

RUNS = ROOT/'runs_ch3'
STUDY = RUNS/'baseline_study'
FIRST = ('p4_msc', 'p4_cgf', 'o2m_anneal', 'wiou_v3')
PAIRS = ('iasffm_p4_msc', 'iasffm_p4_cgf')
TOPICS = ROOT/'research_results/ch3/专题分析'


def folder(name):
    return OLD/BASE if name=='baseline' else RUNS/f'r18_{name}_baseline_seed0'


def scores(path):
    row = metrics(path)
    row['自然光 M'] = 100*json.loads((path/'diagnosis.json').read_text())['lights']['自然光']['coco']['AP_M']
    return row


def qualify_recipe():
    ref = scores(folder('baseline'))
    for group in ('seed2','hsv_mild','hsv_zero','letterbox'):
        seed = 2 if group=='seed2' else 0
        name = f'r18_baseline_{group}_seed{seed}'
        path = STUDY/name
        while not (path/'summary.json').is_file():
            time.sleep(60)
        result = scores(path)
        if group=='letterbox' and result['AP'] >= ref['AP']+.4 and all(result[k]>ref[k] for k in ('AP_M','钠黄光')):
            return False
    return True


def compare(rows, current):
    combo = current.startswith('iasffm_')
    mechanism = current in FIRST[2:]
    topic = ('03_模块组合.md' if combo else '02_辅助监督与损失机制.md' if mechanism else '01_模型改进.md')
    group = [k for k in rows if (k.startswith('iasffm_') if combo else k in (FIRST[2:] if mechanism else FIRST[:2]))]
    controls = [k for k in ('baseline','iasffm') if k in rows] + (['A2'] if mechanism else [])
    if combo:
        controls += [k for k in FIRST if k in rows]
    data = {k:rows[k] for k in controls+group}
    lines = ['## P4 与训练损失验证','','seed=0，锁定配方，tomato_clean_v2 验证集。AP 单位为百分数。','',*table(data)]
    for name in group:
        r=rows[name]
        lines+=['',f"{name} 相对原生 R18 的总体 AP 变化 {r['AP']-rows['baseline']['AP']:+.2f} 个百分点，中目标 AP 变化 {r['AP_M']-rows['baseline']['AP_M']:+.2f} 个百分点。"]
        if name in PAIRS:
            single=rows[name.removeprefix('iasffm_')]
            interaction=r['AP']-rows['iasffm']['AP']-single['AP']+rows['baseline']['AP']
            lines.append(f'总体 AP 加性交互量 {interaction:+.3f} 个百分点。')
        if name=='o2m_anneal':
            lines.append(f"分类损失末十轮均值相对全程最低值回升 {r['末10轮分类回升%']:.2f}%，历史 A2 为 {rows['A2']['末10轮分类回升%']:.2f}%。共完成 {r['停止轮']} 轮，关闭辅助分支 {max(0,r['停止轮']-90)} 轮。两组同时改变查询数、复制数和权重轨迹。")
    lines+=['',decision(rows)[0]]
    return topic,'\n'.join(lines)+'\n'


def decision(rows):
    if not all(k in rows for k in PAIRS):
        return '待两组叠加验证完成后再选择完整模型。',None
    base,ia=rows['baseline'],rows['iasffm']
    pairs=[]
    for pair in PAIRS:
        r,s=rows[pair],rows[pair.removeprefix('iasffm_')]
        if r['AP']>=max(ia['AP'],s['AP']) and r['AP_M']>=ia['AP_M'] and r['AP']-ia['AP']-s['AP']+base['AP']>=0:
            pairs.append(pair)
    loss=[k for k in FIRST[2:] if rows[k]['AP']>base['AP']]
    if not pairs or not loss:
        return '本次单种子结果未同时筛出合格的结构组合与损失方案，停止扩展三模块。',None
    best=max(pairs,key=lambda k:(rows[k]['AP'],rows[k]['AP_M']))+'_'+max(loss,key=lambda k:rows[k]['AP'])
    if best in rows:
        delta=rows[best]['AP']-max(rows[best.rsplit('_wiou_v3',1)[0] if best.endswith('_wiou_v3') else best.rsplit('_o2m_anneal',1)[0]]['AP'],ia['AP'])
        return f'完整模型 {best} 相对较强 IA 对照的 AP 变化 {delta:+.2f} 个百分点。'+('建议多种子复核。' if delta>0 else '保留较强的简化模型。'),None
    return f'进入完整模型验证：{best}。',best


def publish_analysis(topic,body):
    with TemporaryDirectory() as tmp:
        work=Path(tmp)/'repo'
        subprocess.run(['git','fetch','-q','thesis','ch3-code'],check=True,cwd=ROOT)
        subprocess.run(['git','worktree','add','-q','--detach',str(work),'thesis/ch3-code'],check=True,cwd=ROOT)
        try:
            path=work/TOPICS.relative_to(ROOT)/topic
            marker='\n<!-- P4 study -->\n'
            path.write_text(path.read_text().split(marker)[0].rstrip()+'\n'+marker+body)
            subprocess.run(['git','add',str(path)],cwd=work,check=True)
            if subprocess.run(['git','diff','--cached','--quiet'],cwd=work).returncode:
                subprocess.run(['git','commit','-qm','Update Chapter 3 val comparison in its topic'],cwd=work,check=True)
                subprocess.run(['git','push','thesis','HEAD:ch3-code'],cwd=work,check=True)
        finally:
            subprocess.run(['git','worktree','remove','--force',str(work)],cwd=ROOT,check=True)


def main():
    lock=(RUNS/'.p4-study.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('等待 LetterBox 最终验证结果，随后自动锁定输入。', flush=True)
    use_letterbox = not qualify_recipe()
    recipe = 'p4_letterbox' if use_letterbox else 'baseline'
    ref = STUDY/'r18_baseline_letterbox_seed0' if use_letterbox else folder('baseline')
    rows={'baseline':scores(ref), 'A2':scores(folder('iasffm_o2m_t'))}
    if not use_letterbox:
        rows['iasffm']=scores(folder('iasffm'))
    queue=list(FIRST) + (['iasffm'] if use_letterbox else []) + list(PAIRS)
    for index,name in enumerate(queue):
        low, high = (2, 4) if 'o2m' in name else (1.5, 3.5)
        now=datetime.now()
        eta=lambda hours:(now+timedelta(hours=hours)).strftime('%m-%d %H:%M')
        print(f'START {name} ({recipe})，预计结束 {eta(low)} 至 {eta(high)}，含验证归档。',flush=True)
        with (RUNS/f'{name}_study.log').open('a') as log:
            subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--recipe',recipe,
                            '--variants',name,'--seed','0','--device','0','--resume-incomplete','--skip-verify','--publish'],
                           check=True,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        path=RUNS/f'r18_{name}_{recipe}_seed0'
        summary=json.loads((path/'summary.json').read_text())
        assert summary['recipe_sha256']==sha256_file(RECIPE_MAP['baseline']) and summary['evaluated']=='val only'
        assert summary['letterbox']==use_letterbox
        rows[name]=scores(path)
        topic,body=compare(rows,name)
        body=body.replace('锁定配方',f'锁定配方 {recipe}（历史 A2 使用 Stretch）')
        while True:
            try:
                publish_analysis(topic,body)
                break
            except subprocess.CalledProcessError as exc:
                print('Report publication retry',exc,flush=True)
                time.sleep(60)
        if name==PAIRS[-1]:
            _,winner=decision(rows)
            if winner:queue.append(winner)

if __name__=='__main__':
    main()
