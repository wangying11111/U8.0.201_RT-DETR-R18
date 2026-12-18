from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[2]
exp = Path(__file__).resolve().parent
repo = root / 'U8.0.201_RT-DETR-R18'
data = root / 'dataset/tomato_clean_v2'
base = root / 'experiments/r18_tomato_clean_v2_e150_p40_seed0'
python = '/home/esir/miniconda3/envs/RTdetr/bin/python'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def run(cmd, env, cwd=repo):
    subprocess.run([str(x) for x in cmd], env=env, cwd=cwd, check=True)

def publish(model, folder, history, env, framework):
    with tempfile.TemporaryDirectory(prefix='yolo_results_') as tmp:
        work = Path(tmp) / 'worktree'
        run(['git','fetch','thesis','main'], env)
        run(['git','worktree','add','--detach',work,'thesis/main'], env)
        try:
            rel = Path('research_results') / f'{model}_tomato_clean_v2_e150_p40_seed0'
            out = work / rel
            out.mkdir(parents=True)
            training = folder/'runs'/model
            files = [folder/'验证集诊断.md', folder/'diagnosis.json', training/'args.yaml',
                     training/'results.csv', training/'results.png', training/'weights/best.pt',
                     exp/'pipeline.py', exp/'model_job.py', exp/'evaluate.py', exp/'write_report.py',
                     base/'train-r18.yaml', data/'audit.json', data/'verification.json', data/'tomato_clean_v2.yaml']
            files += list((folder/'inference/r18_val').glob('*curve.png'))
            files += list((folder/'inference/r18_val').glob('confusion_matrix*.png'))
            for f in files:
                shutil.copy2(f, out/f.name)
            best = max(history, key=lambda r: float(r['metrics/mAP50-95(B)']))
            meta = {'model':model, 'framework':framework, 'training_environment':sys.executable,
                    'epochs_completed':len(history), 'best_epoch':int(float(best['epoch'])),
                    'dataset_manifest_sha256':sha(data/'manifest.csv'),
                    'pretrained_sha256':sha(exp/'weights'/f'{model}.pt'), 'evaluated':'val only',
                    'files_sha256':{f.name:sha(f) for f in out.iterdir() if f.is_file()}}
            (out/'provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
            run(['git','add','-f',rel], env, work)
            run(['git','commit','-m',f'Add {model} tomato clean comparison results'], env, work)
            run(['git','pull','--rebase','thesis','main'], env, work)
            run(['git','push','thesis','HEAD:main'], env, work)
            print('PUBLISHED',model,flush=True)
        finally:
            run(['git','worktree','remove','--force',work], env)

def main():
    verification=json.loads((data/'verification.json').read_text())
    assert sha(data/'manifest.csv')==verification['manifest_sha256']
    assert all(not v['strict'] and not v['loose'] for v in verification['cross_split'].values())
    for model, framework, framework_dir in [('yolov8m','U8.0.201 baseline',repo), ('yolov10m','ultralytics 8.4.225',root/'ultralytics-main')]:
        folder=exp/model
        folder.mkdir(exist_ok=False)
        for name in ('evaluate.py','write_report.py'):
            shutil.copy2(exp/name,folder/name)
        shutil.copy2(base/'val_gt.json',folder/'val_gt.json')
        env=dict(os.environ, PYTHONPATH=str(framework_dir)+':'+str(repo/'.test-deps'),
                 YOLO_AUTOINSTALL='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                 PYTHONUNBUFFERED='1', GH_CONFIG_DIR=str(root/'.tools/gh-config'), GIT_TERMINAL_PROMPT='0')
        with (folder/'train.log').open('w') as f:
            subprocess.run([python,'-u',str(exp/'model_job.py'),model,'train'],env=env,cwd=framework_dir,stdout=f,stderr=subprocess.STDOUT,check=True)
        result=folder/'runs'/model/'results.csv'
        with result.open() as f:
            history=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
        assert 40 <= len(history) <= 150 and (folder/'runs'/model/'weights/best.pt').exists()
        with (folder/'val.log').open('w') as f:
            subprocess.run([python,'-u',str(exp/'model_job.py'),model,'val'],env=env,cwd=framework_dir,stdout=f,stderr=subprocess.STDOUT,check=True)
        run([python,folder/'evaluate.py'],env,folder)
        run([python,folder/'write_report.py'],env,folder)
        publish(model,folder,history,env,framework)
        (folder/'val.log').unlink()
    print('ALL COMPLETE',flush=True)

if __name__ == '__main__':
    main()
