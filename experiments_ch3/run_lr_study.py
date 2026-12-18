"""Sequential LR training after the verified A2 archive, with independent serial publication."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from experiments_ch3.lr_diagnostics import PROBES, REPORT
from experiments_ch3.publish import publish_result

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'runs_ch3'/'lr_study'
A2 = RUNS.parent/'r18_iasffm_o2m_t_baseline_seed0'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def archived(folder):
    files = {'summary.json': folder/'summary.json', 'best.pt': folder/'train'/folder.name/'weights/best.pt'}
    if not all(path.is_file() for path in files.values()):
        return False
    try:
        remote = git('ls-remote', '--exit-code', 'thesis', 'refs/heads/ch3-code').split()[0]
        if remote != git('rev-parse', 'thesis/ch3-code'):
            git('fetch', 'thesis', 'ch3-code')
        for name,path in files.items():
            subdir = 'ch3/' if folder == A2 else '02_training_parameters/lr_study/'
            obj = f'{remote}:research_results/{subdir}{folder.name}/{name}'
            if git('rev-parse', '--verify', obj) != git('hash-object', str(path)):
                return False
        return True
    except subprocess.CalledProcessError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'publish'])
    action = parser.parse_args().action
    lock = (RUNS/f'.lr-{action}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if action == 'train':
        print('Waiting for A2 remote summary and best.pt to match local files.', flush=True)
        while not archived(A2):
            time.sleep(60)
    for key in PROBES:
        folder = RUNS/f'r18_iasffm_{key}_seed0'
        if action == 'train':
            args = [sys.executable, '-u', 'experiments_ch3/run_ch3_queue.py', '--recipe', key, '--variants', 'iasffm',
                    '--seed', '0', '--device', '0', '--backbone-lr-mult', '0.1' if key=='lr1' else '1.0',
                    '--out-root', str(RUNS), '--skip-verify', '--resume-incomplete']
            with (RUNS/f'{key}.log').open('a') as log:
                subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        else:
            while not (folder / REPORT).exists():
                time.sleep(30)
            while not archived(folder):
                try:
                    publish_result(ROOT, folder, folder / REPORT)
                except RuntimeError as exc:
                    print(exc, flush=True)
                    time.sleep(60)
            print('Verified archive',key,flush=True)
    if action == 'publish':
        from experiments_ch3.lr_followup import followup
        followup(ROOT, RUNS, archived)


if __name__ == '__main__':
    main()
