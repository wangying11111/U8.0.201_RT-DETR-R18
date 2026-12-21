"""Archive only complete 20-epoch loader probes and compare with seed1 epochs 1–20."""
import csv,json,math,shutil,sys
from pathlib import Path
from statistics import mean
import yaml
from experiments_ch3.publish import git,publish_changes
from experiments_ch3.topic_rows import insert,row
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'experiments/r18_tomato_clean_v2_e150_p40_seed1'
OLD=BASE/'runs/train'/BASE.name
OUT=ROOT/'runs_ch3/p1'
REL=Path('research_results/02_training_parameters')
HEAD='| 方案 | 第6轮 cls | 第7轮 cls | 第8轮 cls | 第7轮减邻轮均值 | 单轮最低轮 | 5轮均值最低轮 | 前20轮最高 mAP50–95 | 峰值轮 |'
SECTION='## 数据加载顺序复核（原生 R18，seed 1，val）'
def read(folder):
    with (folder/'results.csv').open() as f:
        return [{k.strip():float(v) for k,v in r.items()} for r in csv.DictReader(f)]
def stats(folder,label):
    h=read(folder)[:20]
    assert [r['epoch'] for r in h]==list(range(1,21))
    assert all(math.isfinite(v) for r in h for v in r.values())
    c=[r['val/cls_loss'] for r in h]
    a=[r['metrics/mAP50-95(B)'] for r in h]
    dip=c[6]-(c[5]+c[7])/2
    return row(label,*[f'{v:.5f}' for v in c[5:8]],f'{dip:+.5f}',1+c.index(min(c)),1+min(range(2,18),key=lambda i:mean(c[i-2:i+3])),f'{max(a):.2%}',1+a.index(max(a))),dip
def archive(mode):
    assert mode in ('A','B')
    name='r18_p1'+mode.lower()+'_seed1'
    folder=OUT/name
    args,old=[yaml.safe_load((f/'args.yaml').read_text()) for f in (folder,OLD)]
    assert args['save_period']==-1 and args['split']=='val' and args['seed']==1
    assert all(args[k]==v for k,v in old.items() if k not in ('name','save_dir','save_period','project'))
    h=read(folder)
    assert len(h)==20 and all(x['lr/pg0']==y['lr/pg0'] for x,y in zip(h,read(OLD)))
    assert sorted(f.name for f in (folder/'weights').glob('*.pt'))==['best.pt','last.pt']
    (folder/'protocol.json').write_text(json.dumps(dict(mode=mode,base='e4cfdd05c4a2de9c4e6b77c0329e23f7b3f57dd9',schedule=150,stop=20,split='val',probe_columns=['index_sha256','worker_seed_sha256'],probe=json.loads((OUT/'loader_check.json').read_text())),indent=2))
    sources=[folder/x for x in ('results.csv','args.yaml','weights/best.pt','results.png','protocol.json')]
    baseline,d0=stats(OLD,'历史 seed 1')
    line,d=stats(folder,f'P1-{mode}')
    def edit(w):
        base=w/REL
        dest=base/name
        dest.mkdir(exist_ok=True)
        for src in sources:
            target=dest/src.name
            if target.exists() and target.read_bytes()!=src.read_bytes(): raise ValueError(target)
            shutil.copy2(src,target)
        idx,report,table=[base/f for f in ('README.md','数据分析.md','summary_table.md')]
        a=idx.read_text()
        if f']({name}/)' not in a:
            desc='仅换训练采样顺序，保留原 worker 种子' if mode=='A' else '沿用 A 的采样顺序，同时更换 worker 种子'
            if '## 四、数据加载顺序复核' not in a:
                a=a.rstrip()+'\n\n## 四、数据加载顺序复核（20 轮短程）\n\n| 序号 | 实验目录 | 改动 | 目的 | 记录 |\n|---|---|---|---|---|\n'
            a=insert(a,'| 序号 | 实验目录',row(14 if mode=='A' else 15,f'[{name}]({name}/)',desc,'前20轮低谷诊断',f'[逐轮记录]({name}/results.csv)'),True)
            idx.write_text(a)
        start=HEAD+'\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'+baseline+'\n'
        b=report.read_text()
        if SECTION not in b:
            anchor='## 五、本目录最终决策'
            if anchor not in b: raise ValueError('Unexpected chapter structure')
            b=b.replace(anchor,SECTION+'\n\n150 轮线性调度，第 20 轮主动结束。仅比较训练期间验证指标，不参与完整训练排名。A 改变图片顺序，B 在 A 基础上改变加载进程随机种子。相同随机序列分配给不同图片时，同一图片的增强仍可能不同。\n\n'+start+'\n'+anchor)
        for path,body in [(report,b),(table,table.read_text() if table.exists() else '# P1 短程验证汇总\n\n'+start)]:
            if line not in body: body=insert(body,HEAD,line)
            if path==report:
                comment=f'P1-{mode} 的第 7 轮相对相邻两轮均值变化 {d:+.5f}，'
                if comment not in body:
                    ref=d0 if mode=='A' else stats(OUT/'r18_p1a_seed1','P1-A')[1]
                    comment+=f"相对{'历史组' if mode=='A' else 'P1-A'}的差值为 {d-ref:+.5f}。单次短程对照不能证明长期泛化收益。"
                    body=body.replace('## 五、本目录最终决策',comment+'\n\n## 五、本目录最终决策')
            path.write_text(body)
        return [idx,report,table,*[dest/src.name for src in sources]]
    publish_changes(ROOT,[REL/name],edit,f'Archive P1-{mode} loader diagnostic and matched first 20 epochs')
    git(ROOT,'fetch','-q','thesis','ch3-code')
    for src in sources:
        assert git(ROOT,'rev-parse',f'thesis/ch3-code:{REL}/{name}/{src.name}')==git(ROOT,'hash-object',src)
    print('Verified',name,line,flush=True)
if __name__=='__main__':archive(sys.argv[1])
