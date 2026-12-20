"""Two isolated COMS runs and append-only publication into existing chapter topics."""
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments_ch3.common_eval import sha256_file

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs_ch3'
DATA = ROOT.parent / 'dataset/tomato_clean_v2/tomato_clean_v2.yaml'
OLD = ROOT.parent / 'experiments'
BASE = OLD / 'r18_tomato_clean_v2_e150_p40_seed0'
IA = ROOT.parent / 'U8-ch3-code/runs_ch3/r18_iasffm_baseline_seed0'
YOLO = OLD / 'yolo_comparison_v2/yolov8m'
TOPICS = {'coms': '02_辅助监督与损失机制.md', 'iasffm_coms': '03_模块组合.md'}


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *map(str, args)], cwd=cwd, text=True).strip()


def archive(folder, variant, analysis):
    name = folder.name
    train = folder / 'train' / name
    files = [folder / x for x in ('summary.json','diagnosis.json','验证集诊断.md')]
    files.extend(train / x for x in ('args.yaml','results.csv','results.png','weight_remap_report.json','weights/best.pt'))
    git('fetch','-q','thesis','ch3-code')
    with TemporaryDirectory() as temp:
        work = Path(temp)/'checkout'
        git('worktree','add','-q','--detach','--no-checkout',work,'thesis/ch3-code')
        try:
            git('sparse-checkout','init','--cone',cwd=work)
            git('sparse-checkout','set','research_results/ch3/专题分析',cwd=work)
            git('checkout','-q',cwd=work)
            chapter = work/'research_results/ch3'
            dest = chapter/name
            dest.mkdir(exist_ok=True)
            for src in files:
                out = dest/src.name
                if out.exists() and sha256_file(out)!=sha256_file(src):
                    raise ValueError(f'Archive conflict at {out}')
                out.write_bytes(src.read_bytes())
            table = chapter/'summary_table.md'
            row, = [line for line in (RUNS/'summary_table.md').read_text().splitlines() if line.startswith('|'+name+'|')]
            if '|'+name+'|' not in table.read_text():
                with table.open('a') as target:
                    target.write('\n'+row+'\n' if not table.read_text().endswith('\n') else row+'\n')
            topic = chapter/'专题分析'/TOPICS[variant]
            tag = f'<!-- {name} -->'
            if tag not in topic.read_text():
                with topic.open('a') as target:
                    target.write(f'\n{tag}\n## [{variant} 成熟度监督](../{name}/)\n\n'+analysis)
            git('add','-f','--sparse',dest,table,topic,cwd=work)
            if git('diff','--cached','--name-only',cwd=work):
                git('commit','-qm',f'Append validation and maturity diagnostics for {variant}',cwd=work)
                git('push','thesis','HEAD:ch3-code',cwd=work)
            for src in files:
                assert git('rev-parse',f'HEAD:research_results/ch3/{name}/{src.name}',cwd=work)==git('hash-object',src)
        finally:
            git('worktree','remove','--force',work)


def main():
    lock = (RUNS/'.coms.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checks = (RUNS/'verify.log').read_text()
    if 'ALL CHAPTER 3 PRE-FLIGHT CHECKS PASSED' not in checks or checks.count('static 640x640 ONNX opset 16 passed') != 33:
        raise RuntimeError('Incomplete real-weight ONNX preflight')
    controls = {'R18': BASE, 'IA-SFFM': IA,'YOLOv8m': YOLO}
    for variant in TOPICS:
        name=f'r18_{variant}_baseline_seed0'
        folder=RUNS/name
        now=datetime.now()
        print(f'{now:%m-%d %H:%M} {variant} 预计结束 {now+timedelta(hours=2):%m-%d %H:%M} 至 {now+timedelta(hours=3.5):%m-%d %H:%M}',flush=True)
        with (RUNS/(variant+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--recipe','baseline',
                            '--variants',variant,'--seed','0','--device','0','--data',str(DATA),
                            '--resume-incomplete','--skip-verify'],stdout=log,stderr=subprocess.STDOUT,check=True)
        controls[variant]=folder
        assert len({sha256_file(p/'val_gt.json') for p in controls.values()})==1
        summary=json.loads((folder/'summary.json').read_text())
        assert summary['evaluated']=='val only' and summary['variant']==variant
        assert summary['recipe_sha256']==sha256_file(ROOT/'configs/train-r18-v2-e150-p40.yaml')
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'metrics.json'
            report=Path(tmp)/'report.md'
            subprocess.run([sys.executable,'-m','experiments_ch3.diagnose_maturity','--exp-dirs',*map(str,controls.values()),
                            '--labels',*controls,'--eval-coms-ckpt',str(folder/'train'/name/'weights/best.pt'),
                            '--data',str(DATA),'--out-json',str(out),'--out-md',str(report)],check=True)
            models=json.loads(out.read_text())['models']
            ref='R18' if variant=='coms' else 'IA-SFFM'
            delta=100*(models[variant]['coco']['AP']-models[ref]['coco']['AP'])
            md=report.read_text().split('\n',1)[1].replace('\n## ','\n### ')
            md+=f'\n相对 {ref}，总体 AP 变化 {delta:+.3f} 个百分点。连续 MAE 采用离散标签映射，低熵筛选仅描述已匹配果实。\n'
        for attempt in range(4):
            try:
                archive(folder,variant,md)
                break
            except subprocess.CalledProcessError:
                if attempt==3:
                    raise
                time.sleep(30)
        print('Archived',name,flush=True)


if __name__=='__main__':
    main()
