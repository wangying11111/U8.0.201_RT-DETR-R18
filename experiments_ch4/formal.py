"""Sequential Chapter 4 experiments. Fail closed on missing checks or incomplete runs."""
from pathlib import Path
from datetime import datetime
from statistics import mean, stdev
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = Path.cwd()
H = Path(os.environ['H'])
DATA = Path(os.environ['DATA4'])
IMAGES = Path(yaml.safe_load(DATA.read_text())['path'])
GT = Path(os.environ['GT4'])
T = H / 'teacher.pt'
S = H / 'pruned_30_taylor_o2mv2.pt'
OUT = ROOT / 'research_results/ch4'
CAL = OUT / '00_shared/weight_calib_o2mv2'
LOG = OUT / '00_shared/DECISION_LOG.md'
ALIGN = 'tiered_16_32'
DEPLOY = ROOT / '工控机交付'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def append(path, line):
    with path.open('a') as f:
        f.write(line.rstrip() + '\n')


def run(tag, module, *args):
    log = H / (tag + '.log')
    with log.open('x') as stream:
        print(datetime.now(), tag, flush=True)
        subprocess.run([str(H / 'gpu'), '-m', 'experiments_ch4.' + module, *map(str, args)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate(path, key):
    dest = H / (key + '.val.json')
    if not dest.exists():
        run(key + '.eval', 'evaluate', '--weights', path, '--out', dest, '--data', IMAGES, '--gt', GT)
    z = load(dest)
    assert z['sha256'] == sha(path)
    for k in 'AB':
        assert 0 < z[k]['AP'] <= z[k]['AP50'] <= 1
    return z


def check_student(path):
    z = load(path.with_suffix('.pruning.json'))
    assert z['base_params'] == 20118916 and z['stripped_aux_params'] == 265991
    assert abs(z['target_flops_drop'] - z['actual_flops_drop']) <= .01
    assert z['verification']['fuse_max_abs_diff'] < .0001
    return z


def prune(criterion, rate=30, align=ALIGN):
    name = f'{criterion}_{rate}_{align}'
    path = S if (criterion, rate, align) == ('taylor', 30, ALIGN) else H / (name + '.pt')
    if not path.exists():
        run(name + '.prune', 'pruner', '--weights', T, '--output', path, '--data', DATA,
            '--device', 0, '--criterion', criterion, '--target-flops-drop', rate / 100,
            '--align-mode', align, '--taylor-batches', 64, '--batch', 8)
    z = check_student(path)
    assert (z['criterion'], z['align_mode'], z['target_flops_drop']) == (criterion, align, rate / 100)
    return path


def table(path):
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    assert len(frame) and np.isfinite(frame.to_numpy(dtype=float)).all(), path
    return frame


def train(student, name, mode='none', seed=0, epochs=150, feat=0, resp=0, clip=10):
    folder = H / name
    if not folder.exists():
        run(name, 'train_ch4', '--student', student, '--teacher', T, '--data', DATA,
            '--project', H, '--name', name, '--distill-mode', mode, '--device', 0,
            '--batch', 8, '--seed', seed, '--epochs', epochs, '--feat-weight', feat,
            '--resp-weight', resp, '--topk-k', 100, '--grad-clip', clip)
    args = yaml.safe_load((folder / 'args.yaml').read_text())
    cfg = load(folder / 'ch4_run_config.json')
    assert args['amp'] is False and args['save_period'] == -1 and args['seed'] == seed
    assert args['epochs'] == epochs and args['batch'] == 8 and args['imgsz'] == 640
    assert cfg['disable_student_o2m'] and cfg['disable_student_coms']
    assert Path(cfg['student_pt']) == student and Path(cfg['teacher_pt']) == T
    dc = cfg['distill_cfg']
    assert (dc['mode'], dc['feat_weight'], dc['resp_weight']) == (mode, feat, resp)
    log = (H / (name + '.log')).read_text(errors='replace')
    assert 'epochs completed in' in log and 'Traceback (most recent call last)' not in log, name
    r = table(folder / 'results.csv')
    assert len(r) == epochs or (epochs == 150 and len(r) > 40 and 'Stopping training early' in log)
    import torch
    for filename in ('best.pt', 'last.pt'):
        checkpoint = torch.load(folder / 'weights' / filename, map_location='cpu')
        assert checkpoint['epoch'] == -1 and checkpoint['optimizer'] is None
        for key,t in checkpoint['model'].state_dict().items():
            assert not any(x in key for x in ('.o2m.', '.coms.', 'teacher', 'kd_'))
            if t.is_floating_point():
                assert t.dtype == torch.float32 and torch.isfinite(t).all()
        del checkpoint
    return folder


def probes(folder):
    df = table(folder / 'kd_losses.csv')
    p = df[df.grad_norm_det > 0]
    assert len(p) >= 30 and p.epoch.nunique() == 5
    result = {k: float(p[k].median()) for k in ['det_loss', 'kd_feat', 'kd_resp', 'grad_ratio_feat',
                                               'grad_ratio_resp', 'rms_teacher', 'rms_student']}
    for k in ['grad_ratio_feat', 'grad_ratio_resp']:
        result[k + '_max'] = float(p[k].max())
    result['feat_above_one'] = int((p.grad_ratio_feat > 1).sum())
    result['resp_above_one'] = int((p.grad_ratio_resp > 1).sum())
    result['n_probes'] = len(p)
    result['peak_memory_gb'] = float(df.peak_memory_gb.max())
    r = table(folder / 'results.csv')
    assert len(r) == 5
    losses = r[['val/cls_loss', 'val/giou_loss', 'val/l1_loss']].sum(axis=1)
    result['val_sum'] = losses.tolist()
    result['stable'] = bool(max(result['feat_above_one'],result['resp_above_one']) <= .1 * len(p) and losses.iloc[-1] <= losses.iloc[0] * 1.1 and losses.pct_change().max() < .3)
    return result


def archive(stage, title, note, files):
    if not LOG.exists():
        LOG.write_text('# 第四章决策记录\n')
    if '## ' + stage + ' ' not in LOG.read_text():
        append(LOG, f'\n## {stage} {title} · {datetime.now():%Y-%m-%d %H:%M}\n\n' +
               '\n'.join('- ' + item for item in note))
        append(OUT / 'README.md', f'\n[{stage} {title}](00_shared/DECISION_LOG.md) · {note[-1]}')
        append(OUT / '数据分析.md', f'\n## {stage} {title}\n\n' + '\n\n'.join(note))
        subprocess.run(['git', 'add', '-f', '--', str(OUT), *map(str, files)], check=True)
        subprocess.run([str(H / 'commit'), stage, 'Archive Chapter 4 ' + stage + ' validation and selection'], check=True)


def calibrate():
    CAL.mkdir(exist_ok=True)
    rows = {}
    configs = {}
    for mode, weight in [('feat_d1', .75), ('feat_d2', 1.)]:
        rows['proxy_' + mode] = probes(H.parent / mode)
        configs[mode] = (mode, 3., weight)
        rows[mode] = probes(train(S, mode, mode, 0, 5, 3., weight))
    def valid(row):
        return row['stable'] and .05 <= row['grad_ratio_feat'] <= .12 and .07 <= row['grad_ratio_resp'] <= .12
    chosen = {mode: mode for mode in configs}
    bad = [m for m in configs if not valid(rows[m])]
    if len(bad) == 1 and rows[bad[0]]['stable']:
        mode = bad[0]
        r = rows[mode]
        f, w = configs[mode][1:]
        if not .05 <= r['grad_ratio_feat'] <= .12:
            f = round(f * np.clip(.085 / max(1e-8, r['grad_ratio_feat']), .5, 2), 3)
        if not .07 <= r['grad_ratio_resp'] <= .12:
            w = round(w * np.clip(.095 / max(1e-8, r['grad_ratio_resp']), .5, 2), 3)
        name = mode + '_adjust'
        configs[name] = (mode, float(f), float(w))
        rows[name] = probes(train(S, name, mode, 0, 5, f, w))
        chosen[mode] = name
    teacher = evaluate(T, 'teacher')
    vals = {n: evaluate(H / n / 'weights/best.pt', n) for n in configs}
    for key in ('kd_losses.csv', 'results.csv'):
        pd.concat([table(H / n / key).assign(run=n) for n in configs], ignore_index=True).to_csv(CAL / key, index=False)
    shutil.copyfile(S.with_suffix('.pruning.json'), CAL / S.with_suffix('.pruning.json').name)
    ok = all(valid(rows[n]) for n in chosen.values())
    weights = {m: list(configs[n][1:]) for m, n in chosen.items()}
    # A revised feature weight applies only to the branch just retested.
    # Do not infer the other branch would still pass at an untested setting.
    if weights['feat_d1'][0] != weights['feat_d2'][0]:
        ok = False
    save(CAL / 'calib_config.json', dict(teacher=teacher, student_sha256=sha(S), metrics=rows, val=vals,
          configs=configs, approved=ok, weights=weights, seed=0, epochs=5, batch=8, amp=False, save_period=-1,
          recipe_sha256=sha(ROOT / 'configs/train-r18-v2-e150-p40.yaml'), teacher_queries=300, topk=100))
    lines = ['# 训练辅助头剥离与梯度校准', '', '历史 proxy 使用 IA-SFFM 和 0.5/0.5，教师和剪枝通道均有变化，只作量级参考。当前两组共用 IA-SFFM + A-O2M 的同一 Taylor 学生。统计仅取实际梯度探针行，损失为加权前中位数，梯度比为加权后中位数与最大值。稳定性筛查要求验证三项损失和末轮不高于首轮 110%，单轮增幅低于 30%，任一项梯度超过检测梯度的探针不多于 10%。', '',
        '|组|显存 GB|检测|特征|响应|特征比 中位/最大|响应比 中位/最大|教师 RMS|学生 RMS|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in rows.items():
        lines.append(f"|{n}|{r['peak_memory_gb']:.3f}|{r['det_loss']:.4f}|{r['kd_feat']:.4f}|{r['kd_resp']:.4f}|{r['grad_ratio_feat']:.2%}/{r['grad_ratio_feat_max']:.2%}|{r['grad_ratio_resp']:.2%}/{r['grad_ratio_resp_max']:.2%}|{r['rms_teacher']:.3f}|{r['rms_student']:.3f}|")
    lines += ['', '## 验证集复评（五轮内最佳权重）', '', '|模型|协议|AP50|AP|小|中|成熟|钠黄光|F1|FP85|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,v in dict(teacher=teacher, **vals).items():
        for k in 'AB':
            z = v[k]
            lines.append('|' + n + '|' + k + '|' + '|'.join(f'{z[t]:.2%}' for t in ('AP50','AP','AP_S','AP_M','ripe','sodium','best_f1')) + f"|{z['FP_R85']}|")
    note = ['辅助头剥离 265,991 参数，输出逐位一致。640/800 融合前后编码特征误差 1.04e-6 / 1.12e-6，ORT 误差 4.17e-7 / 2.98e-7。',
            '30% Taylor 实降 30.02% 融合计算量、52.25% 参数。工控机 1.53 ms 来自特定探针，不能外推成各档固定耗时。',
            *[f"{m} 梯度比中位数为 {rows[n]['grad_ratio_feat']:.2%} / {rows[n]['grad_ratio_resp']:.2%}。" for m,n in chosen.items()],
            f'权重（特征、响应）{weights}。' + ('通过，进入 30% 对齐准则对照。' if ok else '未满足共同校准条件，停止正式训练。')]
    (CAL / 'calib_report.md').write_text('\n'.join(lines + ['', *note]) + '\n')
    if not LOG.exists() or '## S1 ' not in LOG.read_text():
        append(OUT / 'summary_table.md', '\n## 正式教师校准\n\n[梯度与双口径复评](00_shared/weight_calib_o2mv2/calib_report.md)')
    archive('S1','五轮校准',note,[])
    if not ok:
        raise RuntimeError('Calibration failed; no formal runs permitted')
    return weights, teacher


def experiment(stage, student, mode, weights, seed=0):
    z = check_student(student)
    label = f"{z['criterion']}_{round(z['target_flops_drop']*100)}_{z['align_mode']}_{mode}_s{seed}"
    group = dict(S2A='02_finetune', S2B='02_finetune', S2C='05_distillation', S3='06_replicates')[stage]
    dest = OUT / group / label
    if (dest / 'summary.json').exists():
        prev = load(dest / 'summary.json')
        assert prev['student_sha256'] == sha(student)
        assert prev['sha256'] == sha(H / prev['run'] / 'weights/best.pt')
        return prev
    fw = weights['feat_d1'][0] if 'feat' in mode else 0
    rw = weights['feat_' + mode[-2:]][1] if mode.endswith(('d1', 'd2')) else 0
    name = label
    use_clip5 = (H / (label + '_clip5')).exists() or (stage == 'S3' and (H / (label[:-1] + '0_clip5')).exists())
    if use_clip5:
        name = label + '_clip5'
    try:
        folder = train(student, name, mode, seed, 150, fw, rw, 5 if use_clip5 else 10)
    except subprocess.CalledProcessError:
        log = (H / (label + '.log')).read_text(errors='replace')
        if use_clip5 or stage != 'S2C' or not any(s in log for s in ('Non-finite training loss', 'non-finite', 'Non-finite KD')):
            raise
        name += '_clip5'
        folder = train(student, name, mode, seed, 150, fw, rw, 5)
    ck = folder / 'weights/best.pt'
    result = evaluate(ck, name)
    df = table(folder / 'results.csv')
    kd = table(folder / 'kd_losses.csv')
    dest.mkdir(exist_ok=True, parents=True)
    for key in ('results.csv', 'kd_losses.csv'):
        (dest / key).write_text((folder / key).read_text())
    cfg = load(folder / 'ch4_run_config.json')
    cfg.pop('student_pt')
    cfg.pop('teacher_pt')
    save(dest / 'config.json', dict(cfg, seed=seed, recipe='configs/train-r18-v2-e150-p40.yaml',
                                    recipe_sha256=sha(ROOT / 'configs/train-r18-v2-e150-p40.yaml')))
    shutil.copyfile(student.with_suffix('.pruning.json'), dest / 'student.pruning.json')
    result.update(stage=stage, run=name, mode=mode, seed=seed, epochs=len(df),
                  student_sha256=sha(student), teacher_sha256=sha(T), peak_memory_gb=float(kd.peak_memory_gb.max()),
                  criterion=z['criterion'], rate=z['target_flops_drop'], alignment=z['align_mode'],
                  params=z['pruned_params'], gflops=z['pruned_fused_gflops'], params_drop=z['actual_params_drop'],
                  flops_drop=z['actual_flops_drop'], directory=str(dest.relative_to(OUT)))
    save(dest / 'summary.json', result)
    print(name, result['A']['AP'], result['B']['AP'], flush=True)
    return result


def rank(row):
    b, a = row['B'], row['A']
    return (round(b['AP'], 4), round(a['AP'], 4), b['AP_S'], b['ripe'],
            -(b['FP_R85'] if b['FP_R85'] is not None else 10**9), row['params_drop'],
            row['criterion'] == 'taylor', row['criterion'] == 'lamp')


def decision(stage, title, rows, selected, note, extra=()):
    if '## ' + stage + ' ' in LOG.read_text():
        return
    lines = [f'## {stage} {title}', '',
             '|实验|轮次|A AP|B AP|B 小|B 中|B 成熟|B 钠黄光|B F1|B FP85|参数 M|融合 GFLOPs|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        b = r['B']
        lines.append(f"|[{r['run']}]({r['directory']}/summary.json)|{r['epochs']}|{r['A']['AP']:.2%}|"
                     + '|'.join(f'{b[k]:.2%}' for k in ('AP','AP_S','AP_M','ripe','sodium','best_f1'))
                     + f"|{b['FP_R85'] if b['FP_R85'] is not None else '不可达'}|{r['params']/1e6:.4f}|{r['gflops']:.4f}|")
    append(OUT / 'summary_table.md', '\n' + '\n'.join(lines))
    summary = [f"选定 {selected['run']}，A/B AP 为 {selected['A']['AP']:.2%}/{selected['B']['AP']:.2%}。",
               f"实际参数减少 {selected['params_drop']:.2%}，融合计算量减少 {selected['flops_drop']:.2%}。",
               f"仅 val 选型，B 小目标 AP {selected['B']['AP_S']:.2%}，成熟 AP {selected['B']['ripe']:.2%}。"]
    archive(stage, title, summary + note, extra)


def export_onnx(pt, destination, name, report):
    import torch
    import onnx
    import onnxruntime as ort
    from experiments_ch4.pruner import load_source_model_fp32, export_skeleton_onnx, strict_fp32
    from tools.verify_chapter3 import compare_onnx_output
    strict_fp32()
    assert not torch.cuda.is_available()
    destination.mkdir(parents=True, exist_ok=True)
    tmp = H / ('export_' + name + '.pt')
    shutil.copyfile(pt, tmp)
    m, _ = load_source_model_fp32(tmp)
    assert not any(t in key for key in m.state_dict() for t in ('.coms.', '.o2m.', 'kd_', 'teacher'))
    model_path = export_skeleton_onnx(tmp, imgsz=640, opset=16, simplify=False)
    graph = onnx.load(str(model_path))
    onnx.checker.check_model(graph, full_check=True)
    assert any(o.domain == '' and o.version == 16 for o in graph.opset_import)
    for obj in list(graph.graph.node) + list(graph.graph.initializer):
        assert not any(t in obj.name for t in ('/o2m/', '/coms/', '.o2m.', '.coms.', 'kd_', 'teacher'))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(model_path), options, providers=['CPUExecutionProvider'])
    inp = session.get_inputs()[0]
    assert inp.shape == [1,3,640,640] and inp.type == 'tensor(float)'
    torch.manual_seed(0)
    x = torch.rand(1,3,640,640)
    with torch.no_grad():
        y = m.eval()(x)[0]
    out = torch.from_numpy(session.run(None, {inp.name:x.numpy()})[0])
    assert out.shape == (1,300,7) and torch.isfinite(out).all()
    compare_onnx_output(name, y, out)
    shutil.copyfile(model_path, destination / (name + '.onnx'))
    shutil.copyfile(report, destination / (name + '.pruning.json'))
    tmp.unlink()
    model_path.unlink()
    return float((y-out).abs().max())


def hashes(directory):
    (directory / 'SHA256SUMS.txt').write_text(''.join(
        f'{sha(p)}  {p.name}\n' for p in sorted(directory.iterdir()) if p.name != 'SHA256SUMS.txt'))


def plot(rows, student):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = OUT / '06_replicates'
    groups = check_student(student)['groups']
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([g['name'] for g in groups], [g['kept_ratio'] * 100 for g in groups])
    ax.tick_params(axis='x', labelrotation=75)
    ax.set_ylabel('Retained channels (%)')
    fig.tight_layout()
    fig.savefig(dest / 'channels.png',dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(10,7))
    for row in rows:
        folder = H / row['run']
        df = table(folder / 'results.csv')
        kd = table(folder / 'kd_losses.csv')
        p = kd[kd.grad_norm_det>0]
        for ax, col in zip(axes.flat, ['metrics/mAP50-95(B)','val/cls_loss','grad_ratio_feat','grad_ratio_resp']):
            data = p.groupby('epoch').median().reset_index() if col.startswith('grad') else df
            ax.plot(data.epoch, data[col], label='seed ' + str(row['seed']))
            ax.set(xlabel='Epoch',ylabel=col)
            ax.legend()
    fig.tight_layout()
    fig.savefig(dest / 'training_gradients.png', dpi=300)
    plt.close(fig)


def matrix(weights, teacher):
    first = [experiment('S2A',prune(c), 'none', weights) for c in ('l1','lamp','taylor')]
    chosen = max(first, key=rank)
    c = chosen['criterion']
    decision('S2A','剪枝准则',first,chosen,[
        '主剪枝率为 30%，固定 tiered_16_32。按 B AP、A AP、B 小目标与成熟 AP、低误报优先排序。',
        '继续比较四档计算量降幅与无对齐对照。'])
    rates = [25,30,35,40]
    by_rate = {r:prune(c,r) for r in rates}
    trade = {r:chosen if r == 30 else experiment('S2B',s,'none',weights) for r,s in by_rate.items()}
    off = experiment('S2B',prune(c,30,'none'),'none',weights)
    folder = DEPLOY / 'ch4_formal_pareto'
    if not (folder / 'SHA256SUMS.txt').exists():
        record = ['# 工控机剪枝率测速', '', '未微调骨架，静态 FP32，opset 16。仅供速度与资源测量，不能用于检测精度结论。',
                  '', '|目标降幅|准则|实降|ORT 原序最大绝对误差|','|---|---|---:|---:|']
        for rate, pt in by_rate.items():
            diff = export_onnx(pt,folder,f'{c}_{rate}',pt.with_suffix('.pruning.json'))
            record.append(f"|{rate}%|{c}|{trade[rate]['flops_drop']:.2%}|{diff:.3g}|")
        (folder / 'README.md').write_text('\n'.join(record)+'\n')
        hashes(folder)
    def drop(row):
        return max(teacher[k]['AP'] - row[k]['AP'] for k in 'AB')
    pool = [r for r in rates if drop(trade[r]) <= .015 and trade[r]['B']['FP_R85'] is not None]
    if not pool:
        # A 1.5 pp loss is a preference, not a reason to discard valid students.
        pool = [min(rates, key=lambda r: drop(trade[r]))]
        if drop(trade[pool[0]]) > .05:
            raise RuntimeError('All pruning levels lose more than 5 pp. Check training integrity.')
    rate = max(pool,key=lambda r:(r in (30,35), .49 <= trade[r]['params_drop'] <= .56, r))
    base = trade[rate]
    student = by_rate[rate]
    decision('S2B','剪枝率与对齐', [trade[r] for r in rates if r != 30]+[off], base,[
        f"30% 对齐复用 S2A，相比无对齐 B AP 差 {(chosen['B']['AP']-off['B']['AP'])*100:+.2f} 个百分点。",
        '优先两口径降幅均不超过 1.5 个百分点且可达 R85，优先 30% 或 35% 与参数目标附近。若无合格档位则取最小损失。四档骨架速度待实测。',
        '以同一初始学生运行五种蒸馏。'],[folder])
    variants = [experiment('S2C', student, m, weights) for m in ('feat','d1','d2','feat_d1','feat_d2')]
    winner = max(variants,key=rank)
    decision('S2C','协同蒸馏',variants,winner,[
        f"相对 {base['run']}，B AP 变化 {(winner['B']['AP']-base['B']['AP'])*100:+.2f} 个百分点。",
        '单项与组合按同一规则排序。若未胜过纯微调，则仅称蒸馏组最佳，不宣称正向恢复。',
        '只补最佳蒸馏方案的 seed 1、2。'])
    rows = [winner] + [experiment('S3',student,winner['mode'],weights,s) for s in (1,2)]
    scores = {'A': {}, 'B': {}}
    for k in scores:
        for metric in ('AP','AP50','AP_S','AP_M','ripe','sodium','best_f1','FP_R85'):
            values = [r[k][metric] for r in rows]
            scores[k][metric] = [mean(values), stdev(values)] if None not in values else None
    dest = OUT / '06_replicates'
    save(dest / 'mean_sd.json', scores)
    plot(rows,student)
    candidate = DEPLOY / 'ch5_final_candidate'
    pt = H / winner['run'] / 'weights/best.pt'
    shutil.copyfile(pt,dest / 'best.pt')
    diff = export_onnx(pt,candidate,'student_seed0',student.with_suffix('.pruning.json'))
    (candidate / 'README.md').write_text(f"""# 第五章候选模型

采用预先指定的 seed 0，配置 {winner['run']}。模型 SHA256 {sha(pt)}。
静态 FP32 ONNX opset 16，RGB 640×640 直接缩放，NCHW，除以 255。输出 [1,300,7]，归一化中心点宽高与 immature / half / ripe 三类分数。
ORT 随机输入原序最大误差 {diff:.3g}，查询对齐检查通过。未进行工控机测速或 INT8 校准。
""")
    hashes(candidate)
    avg,sd = scores['B']['AP']
    decision('S3','三种子与交付',rows[1:],winner,[
        f"三种子 A AP {scores['A']['AP'][0]:.2%} ± {scores['A']['AP'][1]*100:.2f} pp，B AP {avg:.2%} ± {sd*100:.2f} pp。",
        f"相对锁定教师 B AP 差 {(avg-teacher['B']['AP'])*100:+.2f} pp。相对纯微调 seed 0 差 {(avg-base['B']['AP'])*100:+.2f} pp，非三种子配对。",
        '第五章使用预先指定的 seed 0，速度留待工控机实测。'],[candidate])


if __name__ == '__main__':
    assert os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
    assert sha(T) == '3304b368a0d58484c1de3e0d11c31fc2992212205749f11219549dfed3a0e9f1'
    assert (H / 'calib.done').exists()
    assert 'ALL CHAPTER 4 VERIFICATION GATES PASSED' in (H / 'verify.log').read_text()
    check_student(S)
    if LOG.exists() and '## S1 ' in LOG.read_text():
        cfg = load(CAL / 'calib_config.json')
        assert cfg['approved'] and cfg['student_sha256'] == sha(S)
        matrix(cfg['weights'], cfg['teacher'])
    else:
        matrix(*calibrate())
