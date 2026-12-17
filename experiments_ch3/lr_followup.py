"""Val-only follow-up after verified publication of LR1 through LR3."""
import json
import subprocess
import sys
import time
from .lr_diagnostics import measure, sha256_file
from .publish import publish_result


def qualifies(row, ref):
    return row[0] >= ref[0] + .20 and row[1] > ref[1] and row[2] <= ref[2]*1.03


def choose(rows):
    passed = [k for k in ('lr1','lr2','lr3','lr4') if k in rows and qualifies(rows[k], rows['IA'])]
    return max(passed, key=lambda k: (rows[k][0], rows[k][1], -rows[k][2]), default=None)


def followup(root, runs, archived):
    from .run_ch3_queue import RECIPE_MAP
    controls = runs.parent
    ia = controls/'r18_iasffm_baseline_seed0'
    digest = sha256_file(ia/'val_gt.json')
    ref = json.loads((ia/'summary.json').read_text())
    rows, metrics, notes = {}, {}, []
    report = runs/'学习率决策与迁移.md'
    settings = {k: (RECIPE_MAP[k], .1 if k=='lr1' else 1.) for k in ('lr1','lr2','lr3')}

    def read(key, folder, config=None):
        meta = json.loads((folder/'summary.json').read_text())
        for field in ('dataset_manifest_sha256','pretrained_sha256','seed'):
            assert meta[field] == ref[field]
        cfg, mult = config or (RECIPE_MAP['baseline'], 1.)
        assert meta['recipe_sha256']==sha256_file(cfg) and meta.get('backbone_lr_mult',1.)==mult
        m, (ap, hi, gap, rebound) = measure(folder, folder/'train'/folder.name/'results.csv', digest)
        fp = m['R≥85% 总 FP']
        rows[key] = ap, hi, int(fp) if fp.isdigit() else float('inf')
        metrics[key] = m
        if key!='IA':
            control = {'O2M复核':'O2M','双模块复核':'A2'}.get(key,'IA')
            a,h,f = rows[control]
            notes.append(f'{key} 相对 {control} 的 AP 变化 {ap-a:+.3f} 个百分点，AP90/95 均值变化 {hi-h:+.3f} 个百分点，R85 误报变化 {rows[key][2]-f:+g}。')

    def save(folder, conclusion):
        lines = ['# 学习率决策与迁移', '', '仅 val，seed=0。相对原 IA，AP 至少增加 0.20 个百分点、AP90/95 均值提高、R85 FP 增幅不超过 3%。按 AP 优先排序。阈值用于探索，不代表统计显著。','',
                 '|指标|'+'|'.join(rows)+'|','|---|'+'---:|'*len(rows)]
        for metric in metrics['IA']:
            lines.append('|'+metric+'|'+'|'.join(m[metric] for m in metrics.values())+'|')
        lines += ['', *notes, '', conclusion, '', 'O2M 和 A2 的原配方对照用于判断迁移。未复跑新配方纯 R18，不能把相对旧基线的全部变化归因于结构。']
        report.write_text('\n\n'.join(lines[:3])+'\n'+'\n'.join(lines[3:])+'\n')
        print(conclusion, flush=True)
        while True:
            try:
                publish_result(root,folder,report)
                if archived(folder):
                    return
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                print(exc,flush=True)
            time.sleep(60)

    def train(variant, recipe, config):
        cfg, mult = config
        folder = runs/f'r18_{variant}_{recipe}_seed0'
        args = [sys.executable,'-u','experiments_ch3/run_ch3_queue.py','--variants',variant,
                '--recipe',recipe,'--cfg',str(cfg),'--backbone-lr-mult',str(mult),
                '--seed','0','--device','0','--out-root',str(runs),'--skip-verify','--resume-incomplete']
        with (runs/(folder.name+'.log')).open('a') as log:
            subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        return folder

    read('IA',ia)
    read('O2M',controls/'r18_o2m_t_baseline_seed0')
    read('A2',controls/'r18_iasffm_o2m_t_baseline_seed0')
    for k in ('lr1','lr2','lr3'):
        folder = runs/f'r18_iasffm_{k}_seed0'
        read(k,folder,settings[k])
    winner = choose(rows)
    if not winner:
        if all(rows[k][0] >= rows['IA'][0] for k in ('lr1','lr2')):
            settings['lr4'] = (RECIPE_MAP['lr2'],.1)
            decision = 'LR1 和 LR2 总 AP 均未下降，LR4 检验叠加效果，头部 5e-5、主干 5e-6。'
        else:
            settings['lr4'] = (RECIPE_MAP['lr4'],1.)
            decision = '至少一项降 LR 使总 AP 下降，LR4 改用全网 7.5e-5，检验温和降幅。'
        notes.append(decision)
        save(folder,'前三组均未达标，启动 LR4。')
        folder = train('iasffm','lr4',settings['lr4'])
        read('lr4',folder,settings['lr4'])
        winner = choose(rows)
    if not winner:
        save(folder,'四组均未达标，保留原配方，停止迁移。建议先做多种子验证。')
        return
    notes.append(f'采用 {winner}，复用该组 IA-SFFM。配置 {settings[winner][0].name}，主干倍率 {settings[winner][1]}。')
    save(folder,'优先复核独立头 O2M，再复核 IA-SFFM + O2M。')
    for variant, key in [('o2m_t','O2M复核'),('iasffm_o2m_t','双模块复核')]:
        folder = train(variant,'lrbest',settings[winner])
        read(key,folder,settings[winner])
        if key=='O2M复核':
            conclusion = '下一组复核双模块。'
        else:
            gains = [k for k,c in [('O2M复核','O2M'),('双模块复核','A2')] if qualifies(rows[k],rows[c])]
            conclusion = '相对各自原配方通过同一筛选条件的迁移组为' + ('、'.join(gains) or '零组') + '。下一步优先多种子复核，暂不冻结新基线。'
        save(folder,conclusion)
