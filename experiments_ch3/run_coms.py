"""Two isolated COMS runs and append-only publication into existing chapter topics."""
import fcntl
import json
import subprocess
import sys
import argparse
import re
from experiments_ch3.publish import publish_changes, publish_result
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


def update_topic(chapter, folder, variant):
    name = folder.name
    topic = chapter / '专题分析' / TOPICS[variant]
    index = chapter / 'README.md'
    summary = json.loads((folder / 'summary.json').read_text())
    combo = variant == 'iasffm_coms'
    ref = 'iasffm' if combo else 'baseline'
    control = IA if combo else BASE
    if combo:
        reference = json.loads((control / 'summary.json').read_text())['AP']
    else:
        reference = json.loads((folder / 'maturity.json').read_text())['models']['R18']['coco']['AP']
    delta = 100 * (summary['AP'] - reference)
    detail = '在 IA-SFFM 上加入连续成熟度辅助监督' if combo else '在原生 R18 上加入连续成熟度辅助监督'
    lines = topic.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('|'))
    header = '|实验|直接对照|AP50–95|差值|钠黄光 AP|钠黄光 ripe AP|小目标 AP|'
    if lines[start].replace(' ', '') != header.replace(' ', ''):
        raise ValueError(f'{topic} 主表列已变动，请人工核对后合入')
    end = start + 2
    while end < len(lines) and lines[end].startswith('|'):
        end += 1
    row = (f"|[{variant}](../{name}/)|{ref}|{summary['AP']:.2%}|{delta:+.2f}|"
           f"{summary['sodium_AP']:.2%}|{summary['sodium_ripe_AP']:.2%}|{summary['AP_S']:.2%}|")
    existing = [line for line in lines[start:end] if f'../{name}/' in line]
    if existing and existing != [row]:
        raise ValueError(f'Conflicting topic row for {name}')
    if not existing:
        verdict = '建议多种子复核，暂不改变章节选型' if delta > 0 else '未超过直接对照，暂不采用'
        conclusion = f'{detail}后，验证集 AP50–95 为 {summary["AP"]:.2%}，相对 {ref} 变化 {delta:+.2f} 个百分点。{verdict}。'
        if combo:
            other = json.loads((RUNS / 'r18_coms_baseline_seed0/summary.json').read_text())['AP']
            conclusion += f'相对单独使用 COMS 变化 {(summary["AP"]-other)*100:+.2f} 个百分点。'
        if combo and lines[2].startswith('五个组合的总体 AP'):
            lines[2] = '前五个组合的总体 AP' + lines[2][len('五个组合的总体 AP'):]
        lines[end:end] = [row, '', conclusion]
        topic.write_text('\n'.join(lines) + '\n')
    entries = index.read_text().splitlines()
    if not any(f']({name}/)' in x or f'](./{name}/)' in x for x in entries):
        numbered = [(i, int(m[1])) for i, x in enumerate(entries)
                    if (m := re.match(r'^(\d+)\.\s+.*\]\((?:\./)?r18_', x))]
        if numbered:
            pos, number = numbered[-1]
        elif any('](r18_' in x or '](./r18_' in x for x in entries):
            raise ValueError('README 顺序目录格式已变化，需核对后合入')
        else:
            entries.extend(['', '## 实验顺序', ''])
            pos, number = len(entries)-1, 0
        entries.insert(pos+1, f'{number+1}. [{variant}]({name}/) — {detail}。')
        index.write_text('\n'.join(entries) + '\n')
    return [index, topic]


def archive(folder, variant):
    publish_result(ROOT, folder)
    topics = Path('research_results/ch3/专题分析')
    publish_changes(ROOT, [topics], lambda work: update_topic(work / topics.parent, folder, variant),
                    f'Integrate {variant} in the experiment directory and topic comparison')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive-only', choices=TOPICS)
    args = parser.parse_args()
    lock = (RUNS/('.archive.lock' if args.archive_only else '.coms.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checks = (RUNS/'verify.log').read_text()
    if 'ALL CHAPTER 3 PRE-FLIGHT CHECKS PASSED' not in checks or checks.count('static 640x640 ONNX opset 16 passed') != 33:
        raise RuntimeError('Incomplete real-weight ONNX preflight')
    controls = {'R18': BASE, 'IA-SFFM': IA,'YOLOv8m': YOLO}
    for variant in TOPICS:
        name=f'r18_{variant}_baseline_seed0'
        folder=RUNS/name
        if args.archive_only and args.archive_only != variant:
            if variant == 'coms':
                controls[variant] = folder
            continue
        if not args.archive_only:
            now=datetime.now()
            print(f'{now:%m-%d %H:%M} {variant} 预计结束 {now+timedelta(hours=2):%m-%d %H:%M} 至 {now+timedelta(hours=3.5):%m-%d %H:%M}',flush=True)
            with (RUNS/(variant+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--recipe','baseline',
                                '--variants',variant,'--seed','0','--device','0','--data',str(DATA),
                                '--resume-incomplete','--skip-verify'],stdout=log,stderr=subprocess.STDOUT,check=True)
        controls[variant]=folder
        assert len({sha256_file(p/'val_gt.json') for p in controls.values()})==1
        summary=json.loads((folder/'summary.json').read_text())
        if (summary['evaluated'], summary['variant'], summary['experiment'], summary['seed']) != ('val only', variant, name, 0):
            raise ValueError('Run identity or split mismatch')
        assert summary['recipe_sha256']==sha256_file(ROOT/'configs/train-r18-v2-e150-p40.yaml')
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'metrics.json'
            report=Path(tmp)/'report.md'
            subprocess.run([sys.executable,'-m','experiments_ch3.diagnose_maturity','--exp-dirs',*map(str,controls.values()),
                            '--labels',*controls,'--eval-coms-ckpt',str(folder/'train'/name/'weights/best.pt'),
                            '--data',str(DATA),'--out-json',str(out),'--out-md',str(report)],check=True)
            models = json.loads(out.read_text())['models']
            if abs(models[variant]['coco']['AP'] - summary['AP']) > 1e-6:
                raise ValueError('Diagnostic AP differs from summary')
            maturity = folder / 'maturity.json'
            if not maturity.exists():
                maturity.write_bytes(out.read_bytes())
            elif json.loads(maturity.read_text())['models'] != models:
                raise ValueError('Maturity diagnostics changed')
        archive(folder, variant)
        print('Archived',name,flush=True)


if __name__=='__main__':
    main()
