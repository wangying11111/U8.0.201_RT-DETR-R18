"""Run the controlled FR comparison after successful real-weight preflight."""
import fcntl
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments_ch3.common_eval import sha256_file
from experiments_ch3.publish import publish_result, git
from experiments_ch3.topic_rows import ROOT, publish_topic

RUNS = ROOT / 'runs_ch3'
DATA = ROOT.parent / 'dataset/tomato_clean_v2/tomato_clean_v2.yaml'
COMS = ROOT.parent / 'U8-ch3-coms/runs_ch3'
OLD = ROOT.parent / 'experiments'
CONTROLS = {
    'R18': OLD / 'r18_tomato_clean_v2_e150_p40_seed0',
    'IA-SFFM': ROOT.parent / 'U8-ch3-code/runs_ch3/r18_iasffm_baseline_seed0',
    'YOLOv8m': OLD / 'yolo_comparison_v2/yolov8m',
    'coms': COMS / 'r18_coms_baseline_seed0',
    'iasffm_coms': COMS / 'r18_iasffm_coms_baseline_seed0',
}


def check():
    checks = (RUNS/'verify.log').read_text()
    if not (RUNS/'.verified').exists() or 'ALL CHAPTER 3 PRE-FLIGHT CHECKS PASSED' not in checks or checks.count('static 640x640 ONNX opset 16 passed') != 39:
        raise RuntimeError('Incomplete ONNX verification')
    previous = json.loads((CONTROLS['iasffm_coms']/'summary.json').read_text())
    for key, file in [('recipe_sha256',ROOT/'configs/train-r18-v2-e150-p40.yaml'),
                      ('dataset_manifest_sha256',DATA.parent/'manifest.csv'),
                      ('pretrained_sha256',ROOT/'weights/rtdetr-r18.pt')]:
        if sha256_file(file) != previous[key]:
            raise ValueError(f'Changed input: {key}')
    check_labels()


def check_labels():
    if len({sha256_file(p/'val_gt.json') for p in CONTROLS.values()}) != 1:
        raise ValueError('Validation annotations differ')


def run(v):
    name = f'r18_{v}_baseline_seed0'
    folder = RUNS/name
    now = datetime.now()
    print(f'{now:%m-%d %H:%M} {v} 预计完成 {now+timedelta(hours=1.8):%m-%d %H:%M} 至 {now+timedelta(hours=3.6):%m-%d %H:%M}')
    with (RUNS/(v+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--recipe','baseline',
                        '--variants',v,'--data',str(DATA),'--seed','0','--device','0','--skip-verify',
                        '--resume-incomplete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    s = json.loads((folder/'summary.json').read_text())
    old = json.loads((CONTROLS['iasffm_coms']/'summary.json').read_text())
    for key in ['recipe','recipe_sha256','dataset_manifest_sha256','pretrained_sha256','letterbox','seed','backbone_lr_mult']:
        if s[key] != old[key]:
            raise ValueError(key)
    if s['evaluated'] != 'val only' or s['variant'] != v or s['experiment'] != name:
        raise ValueError('Split or run mismatch')
    CONTROLS[v] = folder
    check_labels()
    best = folder/'train'/name/'weights/best.pt'
    result = folder/'maturity.json'
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/'maturity.json'
        cmd = [sys.executable,'-m','experiments_ch3.diagnose_maturity','--exp-dirs',*map(str,CONTROLS.values()),
               '--labels',*CONTROLS,'--out-json',str(out),'--out-md',str(Path(tmp)/'report.md')]
        if v.endswith('_coms'):
            cmd.extend(['--eval-coms-ckpt',str(best),'--data',str(DATA)])
        subprocess.run(cmd,check=True,cwd=ROOT)
        models = json.loads(out.read_text())['models']
        if abs(models[v]['coco']['AP']-s['AP']) > 1e-6:
            raise ValueError('Inconsistent validation AP')
        if not result.exists():
            result.write_bytes(out.read_bytes())
        elif json.loads(result.read_text())['models'] != models:
            raise ValueError('Diagnostic changed')
    publish_result(ROOT,folder)
    publish_topic(folder,v)
    git(ROOT,'fetch','-q','thesis','ch3-code')
    ref = 'thesis/ch3-code:research_results/ch3/'
    for src in [best,result,folder/'summary.json']:
        if git(ROOT,'rev-parse',ref+name+'/'+src.name) != git(ROOT,'hash-object',src):
            raise ValueError('Remote file mismatch')
    topic = '03_模块组合.md' if v.startswith('iasffm_') else '01_模型改进.md'
    for file, needle in [('README.md',f']({name}/)'),('summary_table.md',f'|{name}|'),('专题分析/'+topic,f'| `{v}` |')]:
        if git(ROOT,'show',ref+file).count(needle) != 1:
            raise ValueError('Review table: '+file)
    print('Archived and verified',name)
    return models


def improves(models, v, ref):
    return models[v]['coco']['AP'] > models[ref]['coco']['AP'] and models[v]['train']['cls_min_epoch'] > 10


def main():
    lock = (RUNS/'.fr.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check()
    run('fr_crr')
    m = run('iasffm_fr_crr')
    if improves(m,'iasffm_fr_crr','IA-SFFM'):
        run('iasffm_fr_crr_coms')
        run('iasffm_fr_avg')
    elif improves(m,'fr_crr','R18'):
        run('fr_avg')
    else:
        print('No qualifying improvement. Stop without extra combinations.')


if __name__ == '__main__':
    main()
