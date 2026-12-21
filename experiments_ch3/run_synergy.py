"""Four approved seed-0 screens. Run after real-weight preflight only."""
import json, subprocess, sys, traceback, fcntl
from datetime import datetime,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from experiments_ch3.common_eval import sha256_file, verify_dataset_v2
from experiments_ch3.publish import publish_result, publish_changes, git
from experiments_ch3.topic_rows import ROOT, TOPICS, edit, SYNERGY
from experiments_ch3.run_ch3_queue import RECIPE_MAP

RUNS=ROOT/'runs_ch3/synergy'
DATA=ROOT.parent/'dataset/tomato_clean_v2/tomato_clean_v2.yaml'
IA=ROOT/'runs_ch3/r18_iasffm_baseline_seed0'

def run(label):
    CONTROLS={'R18':ROOT.parent/'experiments/r18_tomato_clean_v2_e150_p40_seed0','IA-SFFM':IA}
    large=label=='iasffm_img800'
    size=800 if large else 640
    v,recipe=('iasffm','img800') if large else (label,'baseline')
    seed=0
    name=f'r18_{v}_{recipe}_seed0'
    folder=RUNS/name
    now=datetime.now()
    print(now,label,'预计完成',now+timedelta(hours=4 if large else 2.5),now+timedelta(hours=5 if large else 4))
    with (RUNS/(label+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--recipe',recipe,
                        '--variants',v,'--data',str(DATA),'--seed',str(seed),'--out-root',str(RUNS),'--device','0','--skip-verify',
                        '--resume-incomplete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    s = json.loads((folder/'summary.json').read_text())
    old = json.loads((CONTROLS['IA-SFFM']/'summary.json').read_text())
    for key in ['dataset_manifest_sha256','pretrained_sha256','backbone_lr_mult']:
        if s[key] != old[key]:
            raise ValueError(key)
    if s['seed'] != seed or s['evaluated'] != 'val only' or s['variant'] != v or s['experiment'] != name:
        raise ValueError('Split or run mismatch')
    assert not s['letterbox'] and s['recipe']==recipe and s['recipe_sha256']==sha256_file(RECIPE_MAP[recipe])
    args=yaml.safe_load((folder/'train'/name/'args.yaml').read_text())
    assert args['imgsz']==size and args['save_period']==-1 and args['seed']==0 and args['split']=='val'
    CONTROLS[label] = folder
    assert len({sha256_file(p/'val_gt.json') for p in CONTROLS.values()})==1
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
        return edit(work,folder,label)
    publish_changes(ROOT,[TOPICS],documents,f'Add {name} to the unified comparison and review its validation results')
    git(ROOT,'fetch','-q','thesis','ch3-code')
    ref = 'thesis/ch3-code:research_results/ch3/'
    for src in [best,result,folder/'summary.json']:
        if git(ROOT,'rev-parse',ref+name+'/'+src.name) != git(ROOT,'hash-object',src):
            raise ValueError('Remote file mismatch')
    topic = '03_模块组合.md'
    table_label = label
    for file, needle in [('README.md',f']({name}/)'),('summary_table.md',f'|{name}|'),('专题分析/'+topic,f'| `{table_label}` |')]:
        if git(ROOT,'show',ref+file).count(needle) != 1:
            raise ValueError('Review table: '+file)
    print('Archived and verified',name)


if __name__=='__main__':
    lock=(RUNS/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checks=(RUNS/'four.log').read_text()
    assert 'FOUR SCREEN CHECKS PASSED' in checks
    for label in SYNERGY:
        variant,size=('iasffm',800) if label=='iasffm_img800' else (label,640)
        assert checks.count(f'[PASS] {variant} static {size}x{size} ONNX opset 16 passed')==1
    assert 'PASS 800' in (RUNS/'memory.log').read_text()
    verify_dataset_v2(DATA.parent,DATA)
    old=json.loads((IA/'summary.json').read_text())
    assert sha256_file(RECIPE_MAP['baseline'])==old['recipe_sha256']
    assert sha256_file(ROOT/'weights/rtdetr-r18.pt')==old['pretrained_sha256']
    assert sha256_file(DATA.parent/'manifest.csv')==old['dataset_manifest_sha256']
    assert yaml.safe_load(RECIPE_MAP['img800'].read_text())==dict(yaml.safe_load(RECIPE_MAP['baseline'].read_text()),imgsz=800)
    failed=[]
    for label in SYNERGY:
        try:
            run(label)
        except Exception:
            traceback.print_exc()
            failed.append(label)
    if failed:
        raise RuntimeError(f'Check training or publication: {failed}')
    print('Four results verified on ch3-code')
