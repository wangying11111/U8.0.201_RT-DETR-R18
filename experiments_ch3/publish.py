"""Archive one completed val run on the thesis ch3-code branch."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time


def publish_result(root, exp_dir, combined_report=None):
    name = exp_dir.name
    run = exp_dir / 'train' / name
    relative = Path('research_results/ch3') / name
    files = [exp_dir / f for f in ('summary.json', '验证集诊断.md', 'diagnosis.json')]
    files += [run / f for f in ('args.yaml', 'results.csv', 'results.png', 'weight_remap_report.json', 'weights/best.pt')]
    for comparison in (exp_dir / 'CGD验证对照.md', exp_dir / '消融分析.md'):
        if comparison.is_file():
            files.append(comparison)
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')

    def git(cwd, *args):
        subprocess.run(['git', *args], cwd=cwd, env=env, check=True)

    with TemporaryDirectory(prefix='publish_ch3_') as temp:
        work = Path(temp) / 'repo'
        git(root, 'worktree', 'add', '--quiet', '--detach', work, 'thesis/ch3-code')
        try:
            target = work / relative
            target.mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copy2(file, target / file.name)
            shutil.copy2(exp_dir.parent / 'summary_table.md', target.parent / 'summary_table.md')
            git(work, 'add', '-f', '--', relative, relative.parent / 'summary_table.md')
            if combined_report is not None:
                shutil.copy2(combined_report, target.parent / combined_report.name)
                git(work, 'add', '-f', '--', relative.parent / combined_report.name)
            if subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=work).returncode:
                git(work, 'commit', '-qm', f'Archive chapter 3 validation and analysis for {name}')
            for delay in (0, 10, 30, 90, 300, 900, 1800):
                time.sleep(delay)
                try:
                    git(work, 'pull', '--rebase', 'thesis', 'ch3-code')
                    git(work, '-c', 'http.postBuffer=134217728', 'push', 'thesis', 'HEAD:ch3-code')
                    print(f'[PUBLISHED] {name}', flush=True)
                    return
                except subprocess.CalledProcessError:
                    print(f'[PUBLICATION PENDING] {name}', flush=True)
            raise RuntimeError(f'Publication incomplete for {name}. Local results retained.')
        finally:
            git(root, 'worktree', 'remove', '--force', work)
