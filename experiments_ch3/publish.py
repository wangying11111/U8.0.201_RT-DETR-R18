"""Publish immutable result files and one summary row. Editorial files are handled separately."""
import os
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def merge_summary(source, target, name):
    lines = source.read_text().splitlines()
    header = next(i for i, s in enumerate(lines) if s.startswith('|实验名|'))
    row, = [s for s in lines if s.startswith(f'|{name}|')]
    old = target.read_text().splitlines() if target.exists() else lines[:header + 3]
    start = old.index(lines[header])
    end = start + 2
    while end < len(old) and old[end].startswith('|'):
        end += 1
    existing = [s for s in old if s.startswith(f'|{name}|')]
    if existing:
        if existing != [row]:
            raise ValueError(f'Conflicting summary for {name}')
        return
    old.insert(end, row)
    target.write_text('\n'.join(old) + '\n')


def git(cwd, *args):
    return subprocess.check_output(['git', *map(str, args)], cwd=cwd, text=True,
                                   env=dict(os.environ, GIT_TERMINAL_PROMPT='0')).strip()


def publish_changes(root, paths, edit, message):
    # Replay against a fresh remote tree on races. Never resolve a document conflict by overwriting it.
    for delay in (0, 10, 30, 90):
        time.sleep(delay)
        try:
            git(root, 'fetch', '-q', 'thesis', 'ch3-code')
            with TemporaryDirectory(prefix='publish_ch3_') as temp:
                work = Path(temp) / 'repo'
                git(root, 'worktree', 'add', '-q', '--no-checkout', '--detach', work, 'thesis/ch3-code')
                try:
                    git(work, 'sparse-checkout', 'set', '--cone', *paths)
                    git(work, 'checkout', '-q')
                    files = edit(work)
                    git(work, 'add', '-f', '--sparse', '--', *files)
                    if not git(work, 'diff', '--cached', '--name-only'):
                        return
                    parent = git(work, 'rev-parse', 'HEAD')
                    git(work, 'commit', '-qm', message)
                    git(work, 'pull', '--rebase', 'thesis', 'ch3-code')
                    # A clean rebase can still change numbering or the table schema.
                    if parent != git(work, 'rev-parse', 'FETCH_HEAD'):
                        if delay == 90:
                            raise RuntimeError('Remote changed during publication')
                        continue
                    git(work, '-c', 'http.postBuffer=134217728', 'push', 'thesis', 'HEAD:ch3-code')
                    return
                finally:
                    git(root, 'worktree', 'remove', '--force', work)
        except subprocess.CalledProcessError:
            if delay == 90:
                raise


def publish_result(root, exp_dir, combined_report=None):
    # combined_report is retained for compatibility with historical queue callers only.
    name = exp_dir.name
    run = exp_dir / 'train' / name
    study = exp_dir.parent.name
    base = Path('research_results')
    relative = (base / '02_training_parameters' / study if study in ('lr_study', 'baseline_study')
                else base / 'ch3') / name
    files = [exp_dir / f for f in ('summary.json', '验证集诊断.md', 'diagnosis.json')]
    files += [run / f for f in ('args.yaml', 'results.csv', 'results.png', 'weight_remap_report.json', 'weights/best.pt')]
    if (exp_dir / 'maturity.json').is_file():
        files.append(exp_dir / 'maturity.json')

    def stage(work):
        target = work / relative
        target.mkdir(parents=True, exist_ok=True)
        for src in files:
            dst = target / src.name
            if dst.exists():
                if git(work, 'hash-object', dst) != git(work, 'hash-object', src):
                    raise ValueError(f'Archive conflict at {dst}')
            else:
                shutil.copy2(src, dst)
        table = target.parent / 'summary_table.md'
        if study in ('lr_study', 'baseline_study'):
            # These queues intentionally skip the main ablation table.
            import json
            from experiments_ch3.run_ch3_queue import write_master_table
            with TemporaryDirectory() as temp:
                src = Path(temp)
                (src / name).symlink_to(exp_dir.resolve(), target_is_directory=True)
                write_master_table(src, [json.loads((exp_dir / 'summary.json').read_text())])
                merge_summary(src / table.name, table, name)
        else:
            merge_summary(exp_dir.parent / table.name, table, name)
        return [target / src.name for src in files] + [table]

    publish_changes(root, [relative], stage, f'Archive validation, best checkpoint and summary for {name}')
    print(f'[PUBLISHED] {name}', flush=True)
