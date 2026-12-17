"""Show active Chapter 3 trainers on Linux without parsing old progress bars or loading torch."""
import csv
import os
import subprocess
from pathlib import Path

from experiments_ch3.catalog import ROOT, GROUPS, PHASE, read

LABELS = {v: f'{tag} {title}'.strip() for _, _, group in GROUPS for tag, v, title, *_ in group}


def trainers():
    candidates = {}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = os.fsdecode(path.read_bytes()).strip('\0').split('\0')
            if '--variant' not in args or '--project' not in args:
                continue
            proc = path.parent
            cwd = (proc / 'cwd').resolve(strict=True)
            if not any((cwd / a).resolve() == ROOT / 'train_ch3.py' for a in args if a.endswith('train_ch3.py')):
                continue
            variant, name, project = (args[args.index(k) + 1] for k in ('--variant', '--name', '--project'))
            parent = int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[1])
            candidates[int(proc.name)] = (parent, variant, cwd / project / name)
        except (OSError, ValueError, IndexError):
            continue
    # PyTorch worker processes inherit the command line of their parent.
    return [(pid, key, train) for pid, (ppid, key, train) in candidates.items() if ppid not in candidates]


def describe():
    active = trainers()
    lines = ['# 第三章 · 当前实验', '']
    if not active:
        lines.append('未检测到本工作目录的训练进程。验证、归档或等待阶段也可能出现此状态。')
    for pid, key, train in active:
        display = LABELS.get(key, key)
        if key == 'iasffm':
            probe = train.name.removeprefix('r18_iasffm_').split('_')[0]
            if probe in ('lr1', 'lr2', 'lr3'):
                display = f'{probe.upper()} · IA-SFFM'
        lines += [f'**正在训练 {display}**　PID {pid}　`--variant {key}`', '']
        settings = train / 'weight_remap_report.json'
        csv_file = train / 'results.csv'
        if settings.exists():
            remap = read(settings)
            if remap['variant'] != key:
                lines.append('警告：进程与权重迁移记录的变体不一致。')
            lines.append(f"模型文件 `{Path(remap['yaml']).name}`")
            cfg = remap.get('ch3_training_config', {})
            if cfg.get('o2m_num_queries'):
                head = '共享头' if cfg['o2m_shared'] else '独立头'
                lines.append(f"\nO2M {head}，{cfg['o2m_num_queries']} 个查询，k={cfg['o2m_k']}")
            if cfg.get('ordinal_mode', 'off') != 'off':
                lines.append(f"\n排序范围 `{cfg['ordinal_mode']}`，权重 {cfg['ordinal_weight']}")
        if csv_file.exists():
            with csv_file.open() as f:
                rows = [r for r in csv.reader(f) if r and r[0].strip().isdigit() and len(r) >= 8]
            if rows:
                lines.append(f'\n最近完整记录为第 {int(rows[-1][0])} 轮。')
        lines += ['', f'逐轮记录 `{csv_file}`', '']
    lines += ['## 本轮五组 · 按运行顺序', '', '|实验|本机状态|验证 AP50–95|远端归档记录|', '|---|---|---:|---|']
    files = subprocess.run(['git', 'ls-tree', '-r', '--name-only', 'thesis/ch3-code:research_results/ch3'],
                           cwd=ROOT, capture_output=True, text=True)
    archived = set(files.stdout.splitlines())
    for tag, key, label, *_ in PHASE:
        name = f'r18_{key}_baseline_seed0'
        path = ROOT / 'runs_ch3' / name / 'summary.json'
        score = '—'
        state = '训练中' if any(k == key for _, k, _ in active) else '暂无完整结果'
        if path.is_file():
            record = read(path)
            state = f"已验证 · {record['best_epoch']}/{record['epochs_completed']} 轮"
            score = f"{100*record['AP']:.2f}%"
        published = '未同步' if files.returncode else '待归档'
        if name + '/summary.json' in archived:
            published = '结果和权重' if name + '/best.pt' in archived else '已传结果，权重待传'
        lines.append(f'|{tag} {label}|{state}|{score}|{published}|')
    lines += ['', '轮次为最佳轮 / 停止轮。归档状态使用本地最近同步的 thesis/ch3-code 记录。']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    print(describe(), end='')
