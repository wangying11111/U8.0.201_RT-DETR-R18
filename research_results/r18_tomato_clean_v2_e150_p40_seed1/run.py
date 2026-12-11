"""Train on the frozen v2 manifest, evaluate best on val, and publish the completed result."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

exp = Path(__file__).resolve().parent
root = exp.parents[1]
repo = root / 'U8.0.201_RT-DETR-R18'
ds = root / 'dataset/tomato_clean_v2'
data = ds / 'tomato_clean_v2.yaml'
name = exp.name
run = exp / 'runs/train' / name
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,(repo,repo/'.test-deps'))), YOLO_AUTOINSTALL='false',
           PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
           GH_CONFIG_DIR=str(root/'.tools/gh-config'), GIT_TERMINAL_PROMPT='0')

def call(*args, cwd=repo):
    subprocess.run(list(map(str,args)), cwd=cwd, env=env, check=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def publish():
    with TemporaryDirectory(prefix='publish_r18_v2_') as temp:
        work = Path(temp) / 'repo'
        call('git','fetch','thesis','main')
        call('git','worktree','add','--detach',work,'thesis/main')
        try:
            rel = Path('research_results') / name
            out = work / rel
            out.mkdir(parents=True)
            files = [exp/f for f in ('验证集诊断.md','diagnosis.json','run.py','evaluate.py','write_report.py','train-r18.yaml')]
            files += [ds/f for f in ('verification.json','audit.json','tomato_clean_v2.yaml')]
            files += [root/'audit_tomato_clean_20261209/embedding_pipeline/build_coverage_v2.py', run/'weights/best.pt',run/'args.yaml',run/'results.csv',run/'results.png']
            files += list((exp/'inference/r18_val').glob('*curve.png')) + list((exp/'inference/r18_val').glob('confusion_matrix*.png'))
            for p in files:
                shutil.copyfile(p,out/p.name)
            meta = {'epochs_completed':len(history),'best_epoch_by_csv':int(best_row['epoch']),
                    'seed':1, 'training_environment':sys.executable, 'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
                    'pretrained_sha256':sha(repo/'weights/rtdetr-r18.pt'),
                    'dataset_manifest_sha256':sha(ds/'manifest.csv'),'evaluated':'val','hashes':{p.name:sha(p) for p in out.iterdir()}}
            (out/'provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
            call('git','add','-f','--',rel,cwd=work)
            call('git','commit','-m','Add seed 1 replication of the frozen R18 baseline',cwd=work)
            for attempt in range(4):
                try:
                    call('git','pull','--rebase','thesis','main',cwd=work)
                    call('git','-c','http.postBuffer=134217728','push','thesis','HEAD:main',cwd=work)
                    break
                except subprocess.CalledProcessError:
                    if attempt == 3:
                        raise
                    time.sleep(15 * (attempt + 1))
        finally:
            call('git','worktree','remove','--force',work)

verify = json.loads((ds/'verification.json').read_text())
assert sha(ds/'manifest.csv') == verify['manifest_sha256'] and sha(data) == verify['yaml_sha256']
assert all(x == {'strict':0,'loose':0} for x in verify['cross_split'].values())
assert sha(repo/'weights/rtdetr-r18.pt') == 'affb57b26437de40c3a25bf1958b23cb3e9bff47570312f5335a0429df460452'
if run.exists() and sys.argv[1:] != ['--publish-only']:
    raise FileExistsError(run)
if sys.argv[1:] != ['--publish-only']:
    call(sys.executable,'-u',repo/'train.py','--data',data,'--cfg',exp/'train-r18.yaml','--device','0','--project',run.parent,'--name',name)
with (run/'results.csv').open() as f:
    history = [{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(f)]
best_row = max(history,key=lambda row: float(row['metrics/mAP50-95(B)']))
assert run.joinpath('weights/best.pt').is_file() and 40 <= len(history) <= 150
if sys.argv[1:] != ['--publish-only']:
    call(sys.executable,repo/'tools/yolo_to_coco.py','--data',data,'--split','val','--output',exp/'val_gt.json')
    call(sys.executable,repo/'val.py','--weights',run/'weights/best.pt','--data',data,'--split','val','--device','0','--batch','8','--project',exp/'inference','--name','r18_val')
    call(sys.executable,exp/'evaluate.py')
    call(sys.executable,exp/'write_report.py')
publish()
print('Published', name,flush=True)
