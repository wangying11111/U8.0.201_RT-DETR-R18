"""Run the controlled FR comparison after successful real-weight preflight."""
import fcntl
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments_ch3.common_eval import sha256_file
from experiments_ch3.publish import publish_result, publish_changes, git
from experiments_ch3.topic_rows import ROOT, TOPICS, edit
from experiments_ch3.seed_comparison import seed_edit, deep, R18, IA, measured

RUNS = ROOT / 'runs_ch3/seed_fr'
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


def run(v,seed):
    if (v,seed) not in QUEUE:
        raise ValueError('Not approved for this round')
    name = f'r18_{v}_baseline_seed{seed}'
    label = v if seed==0 else f'iasffm_seed{seed}'
    folder = RUNS/name
    now = datetime.now()
    print(f'{now:%m-%d %H:%M} {label} 预计完成 {now+timedelta(hours=1.8):%m-%d %H:%M} 至 {now+timedelta(hours=3.6):%m-%d %H:%M}')
    with (RUNS/(label+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--recipe','baseline',
                        '--variants',v,'--data',str(DATA),'--seed',str(seed),'--out-root',str(RUNS),'--device','0','--skip-verify',
                        '--resume-incomplete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    s = json.loads((folder/'summary.json').read_text())
    old = json.loads((CONTROLS['iasffm_coms']/'summary.json').read_text())
    for key in ['recipe','recipe_sha256','dataset_manifest_sha256','pretrained_sha256','letterbox','backbone_lr_mult']:
        if s[key] != old[key]:
            raise ValueError(key)
    if s['seed'] != seed or s['evaluated'] != 'val only' or s['variant'] != v or s['experiment'] != name:
        raise ValueError('Split or run mismatch')
    CONTROLS[label] = folder
    check_labels()
    best = folder/'train'/name/'weights/best.pt'
    result = folder/'maturity.json'
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/'maturity.json'
        cmd = [sys.executable,'-m','experiments_ch3.diagnose_maturity','--exp-dirs',*map(str,CONTROLS.values()),
               '--labels',*CONTROLS,'--out-json',str(out),'--out-md',str(Path(tmp)/'report.md')]
        subprocess.run(cmd,check=True,cwd=ROOT)
        models = json.loads(out.read_text())['models']
        if abs(models[label]['coco']['AP']-s['AP']) > 1e-6:
            raise ValueError('Inconsistent validation AP')
        if not result.exists():
            result.write_bytes(out.read_bytes())
        elif json.loads(result.read_text())['models'] != models:
            raise ValueError('Diagnostic changed')
    publish_result(ROOT,folder)
    def documents(work):
        if seed:
            return seed_edit(work,folder,seed)
        return deep(work,folder,v,edit(work,folder,v))
    publish_changes(ROOT,[TOPICS],documents,f'Add {name} to the unified comparison and review its validation results')
    git(ROOT,'fetch','-q','thesis','ch3-code')
    ref = 'thesis/ch3-code:research_results/ch3/'
    for src in [best,result,folder/'summary.json']:
        if git(ROOT,'rev-parse',ref+name+'/'+src.name) != git(ROOT,'hash-object',src):
            raise ValueError('Remote file mismatch')
    topic = '03_模块组合.md' if v.startswith('iasffm_') else '01_模型改进.md'
    table_label = f'iasffm (seed{seed})' if seed else v
    for file, needle in [('README.md',f']({name}/)'),('summary_table.md',f'|{name}|'),('专题分析/'+topic,f'| `{table_label}` |')]:
        if git(ROOT,'show',ref+file).count(needle) != 1:
            raise ValueError('Review table: '+file)
    print('Archived and verified',name)
    return models


QUEUE = (('iasffm',1), ('iasffm',2), ('fr_crr',0), ('iasffm_fr_crr',0))


def main():
    lock = (RUNS/'.fr.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check()
    for i,folder in enumerate(R18):
        if i == 0:
            continue
        CONTROLS[f'R18_seed{i}'] = folder
    check_labels()
    for v,seed in QUEUE:
        run(v,seed)
    print('Four approved runs complete. No additional variants scheduled.')


if __name__ == '__main__':
    main()
