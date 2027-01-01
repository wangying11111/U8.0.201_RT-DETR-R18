"""Refresh only marked comparison blocks from completed, verified validation summaries."""
import json
from pathlib import Path

PRUNE = '01_结构化剪枝'
KD = '02_知识蒸馏'
START, END = '<!-- results:start -->', '<!-- results:end -->'
MODE = {'none':'普通微调', 'feat':'特征', 'd1':'D1', 'd2':'D2',
        'feat_d1':'特征 + D1', 'feat_d2':'特征 + D2'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fill(path, body):
    text = path.read_text(encoding='utf-8')
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise ValueError(f'Invalid report markers in {path}')
    updated = text.split(START)[0] + START + '\n\n' + body.strip() + '\n\n' + END + text.split(END)[1]
    if updated != text:
        path.write_text(updated, encoding='utf-8')


def delta(row, ref, key='AP'):
    return (row['B'][key] - ref['B'][key]) * 100


def label(r):
    align = '' if r['alignment'] == 'tiered_16_32' else ' · ' + r['alignment']
    return f"{r['criterion'].upper()} {r['rate']:.0%}{align} · {MODE.get(r['mode'], r['mode'])} · s{r['seed']}"


def table(rows, folder, teacher, refs):
    lines = ['|实验与原始记录|轮次|参数 M|GFLOPs|AP50|AP|ΔAP|小目标|中目标|半熟|成熟|钠黄光|F1|FP85|A AP|',
             '|---|' + '---:|' * 14]
    for r in rows:
        if r is teacher:
            name, scale, diff = '教师', '—|20.119|56.901', '—'
        else:
            path = (folder.parent if folder.name in (PRUNE, KD) else folder) / r['directory']
            rel = path.relative_to(folder) if folder in path.parents else Path('..') / r['directory']
            name = f'[{label(r)}]({rel}/)'
            scale = f"{r['epochs']}|{r['params']/1e6:.3f}|{r['gflops']:.3f}"
            ref = refs.get((r['student_sha256'], r['seed'])) if folder.name == KD else teacher
            diff = '—' if ref is None or ref is r else f'{delta(r,ref):+.2f}'
        b = r['B']
        values = [f'{b[k]:.2%}' for k in ('AP50','AP','AP_S','AP_M','half','ripe','sodium','best_f1')]
        values.insert(2, diff)
        fp = b['FP_R85'] if b['FP_R85'] is not None else '未达到'
        lines.append(f"|{name}|{scale}|" + '|'.join(values) + f"|{fp}|{r['A']['AP']:.2%}|")
    return '\n'.join(lines)


def update_stage(path, stage, section):
    """One reserved slot per stage. Keep manual analysis around these slots intact."""
    start, end = f'<!-- {stage}:start -->', f'<!-- {stage}:end -->'
    text = path.read_text()
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f'Invalid stage slot {stage}')
    path.write_text(text.split(start)[0]+start+'\n\n'+section.strip()+'\n\n'+end+text.split(end)[1])


def refresh(out):
    cfg = read(out / KD / 'weight_calib_o2mv2/calib_config.json')
    teacher = cfg['teacher']
    runs = {}
    for topic in (PRUNE, KD):
        for file in sorted((out/topic).rglob('summary.json')):
            r = read(file)
            key = r['run']
            if (key in runs or r['directory'] != file.parent.relative_to(out).as_posix()
                    or r['teacher_sha256'] != teacher['sha256'] or r['gt_sha256'] != teacher['gt_sha256']
                    or (topic == PRUNE) != (r['mode'] == 'none')):
                raise ValueError(f'Conflicting identity, teacher or validation set at {file}')
            for name in ('config.json','results.csv','kd_losses.csv','student.pruning.json'):
                if not (file.parent / name).is_file():
                    raise ValueError(f'Incomplete {file.parent}: {name}')
            runs[key] = r
    rows = sorted(runs.values(), key=lambda r: (r['stage'],r['rate'],r['seed'],r['criterion'],r['mode']))
    pr = [r for r in rows if r['mode']=='none']
    kd = [r for r in rows if r['mode']!='none']
    refs = {(r['student_sha256'],r['seed']):r for r in pr}
    if len(refs) != len(pr):
        raise ValueError('Duplicate fine-tuning control')
    base = [r for r in pr if any(r['student_sha256']==k['student_sha256'] for k in kd)]
    fill(out / 'summary_table.md', table([teacher]+rows, out, teacher, refs))
    p = ['已归档 **%d** 组普通微调。' % len(pr), table([teacher]+pr,out/PRUNE,teacher,refs)]
    if pr:
        best = max(pr, key=lambda r:r['B']['AP'])
        p += [f"当前已归档普通微调中，{label(best)} 的 AP 为 {best['B']['AP']:.2%}。"
              f"相对教师，总 AP {delta(best,teacher):+.2f}、半熟 {delta(best,teacher,'half'):+.2f}、"
              f"钠黄光 {delta(best,teacher,'sodium'):+.2f} 个百分点。"
              "各子集的 AP 同时受定位、漏检和分类影响。仅凭 AP 变化无法判定成熟度混淆的成因。"]
    d = ['正式蒸馏结果待归档。先用普通微调确定学生结构。']
    if kd:
        d = [table(base+kd,out/KD,teacher,refs)]
        pairs = [(r,refs[(r['student_sha256'],r['seed'])]) for r in kd if (r['student_sha256'],r['seed']) in refs]
        if pairs:
            win, ref = max(pairs,key=lambda x:delta(*x))
            d += [f"已配对的 {len(pairs)} 组中，{label(win)} 相对同起点普通微调的 AP 变化最大，"
                  f"为 {delta(win,ref):+.2f} 个百分点。"
                  + ('当前未观察到正向恢复。' if delta(win,ref)<=0 else '该差值仅代表对应种子。')]
    stats = out / KD / '06_replicates/mean_sd.json'
    if stats.exists():
        avg, sd = read(stats)['B']['AP']
        d += [f'[三种子复核](06_replicates/) 的 AP 均值 ± 样本标准差为 {avg:.2%} ± {sd:.2%}。']
    fill(out / PRUNE / 'README.md', '\n\n'.join(p))
    fill(out / KD / 'README.md', '\n\n'.join(d))
    fill(out / 'README.md', f'|专题|正式实验数|研究问题|\n|---|---:|---|\n'
         f'|[4.3 结构化剪枝]({PRUNE}/)|{len(pr)}|同一计算量下，哪种剪枝方法保留更多成熟度判别能力？|\n'
         f'|[4.4 知识蒸馏]({KD}/)|{len(kd)}|同一起始权重下，蒸馏能比普通微调多恢复多少精度？|')
    fill(out / '数据分析.md', (p[-1] if pr else '等待普通微调结果。') + '\n\n' +
         (d[-1] if not kd or len(d)>1 else '尚无同种子普通微调对照。'))


if __name__ == '__main__':
    refresh(Path('research_results/ch4'))
