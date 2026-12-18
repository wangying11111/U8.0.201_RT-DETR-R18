"""Archive one completed val run on the thesis ch3-code branch."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from experiments_ch3.catalog import write_index


def publish_result(root, exp_dir, combined_report=None):
    name = exp_dir.name
    run = exp_dir / 'train' / name
    isolated = exp_dir.parent.name in ('lr_study', 'baseline_study')
    relative = Path('research_results') / ('02_training_parameters' if isolated else 'ch3') / (exp_dir.parent.name if isolated else '') / name
    files = [exp_dir / f for f in ('summary.json', '验证集诊断.md', 'diagnosis.json')]
    files += [run / f for f in ('args.yaml', 'results.csv', 'results.png', 'weight_remap_report.json')]
    for comparison in (exp_dir / 'CGD验证对照.md', exp_dir / '消融分析.md', exp_dir / '学习率诊断总表.md'):
        if comparison.is_file():
            files.append(comparison)
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')

    def git(cwd, *args):
        subprocess.run(['git', *args], cwd=cwd, env=env, check=True)

    with TemporaryDirectory(prefix='publish_ch3_') as temp:
        work = Path(temp) / 'repo'
        git(root, 'worktree', 'add', '--quiet', '--detach', work, 'thesis/ch3-code')

        def publish_stage(stage):
            if not isolated:
                write_index(work)
            git(work, 'add', '-f', '--', relative.parent / 'README.md')
            changes = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=work)
            if changes.returncode == 0:
                return
            if changes.returncode != 1:
                changes.check_returncode()
            git(work, 'commit', '-qm', f'Archive chapter 3 {stage} for {name}')
            for delay in (0, 10, 30, 90, 300, 900, 1800):
                time.sleep(delay)
                try:
                    git(work, 'pull', '--rebase', 'thesis', 'ch3-code')
                    git(work, '-c', 'http.postBuffer=134217728', 'push', 'thesis', 'HEAD:ch3-code')
                    print(f'[PUBLISHED {stage}] {name}', flush=True)
                    return
                except subprocess.CalledProcessError:
                    print(f'[PUBLICATION PENDING {stage}] {name}', flush=True)
            raise RuntimeError(f'Publication incomplete for {name}. Local results retained.')

        try:
            target = work / relative
            target.mkdir(parents=True, exist_ok=True)
            # Make the results readable even if the larger checkpoint transfer needs retries.
            for file in files:
                shutil.copy2(file, target / file.name)
            if not isolated:
                shutil.copy2(exp_dir.parent / 'summary_table.md', target.parent / 'summary_table.md')
            git(work, 'add', '-f', '--', relative, *([] if isolated else [relative.parent / 'summary_table.md']))
            if combined_report is not None:
                report_dir = target.parent if isolated else target.parent / '历史报告'
                report_dir.mkdir(exist_ok=True)
                shutil.copy2(combined_report, report_dir / combined_report.name)
                git(work, 'add', '-f', '--', (report_dir / combined_report.name).relative_to(work))
            publish_stage('validation and analysis')
            shutil.copy2(run / 'weights/best.pt', target / 'best.pt')
            git(work, 'add', '-f', '--', relative / 'best.pt')
            publish_stage('best checkpoint')
            print(f'[PUBLISHED] {name}', flush=True)
        finally:
            git(root, 'worktree', 'remove', '--force', work)
