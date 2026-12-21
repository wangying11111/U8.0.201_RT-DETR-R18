"""Incremental publication against the reorganized Chapter 3 tables."""
import json
import re
from pathlib import Path
from experiments_ch3.publish import publish_changes

ROOT = Path(__file__).resolve().parents[1]
TOPICS = Path('research_results/ch3/专题分析')
SYNERGY = {
    'iasffm_coms_v2': ('IA-SFFM + 条件成熟度监督 COMS-v2', '检查成熟果与半熟果的区分能力'),
    'iasffm_p4_msc_v2': ('IA-SFFM + P4-MSC-v2 独立旁路', '检验中目标定位收益'),
    'iasffm_img800': ('IA-SFFM，训练与验证均使用 800×800', '输入分辨率对照，不计作结构增益'),
    'iasffm_o2m_anneal_v2': ('IA-SFFM + O2M-Anneal-v2', '检验偏置对齐与短程辅助监督'),
}
DETAIL = {
    **SYNERGY,
    'iasffm_coms': ('IA-SFFM + COMS（权重 0.1）', '检验光照校准与有序监督能否互补'),
    'fr_crr': ('Decoder 末层在 P3 采样中心与环带，残差只送分类头', '改善中目标转色识别'),
    'iasffm_fr_crr': ('IA-SFFM + FR-CRR', '检验校准后的果实区域特征能否改善分类'),
    'iasffm_fr_crr_coms': ('IA-SFFM + FR-CRR + COMS（权重 0.1）', '检验细化后再引入有序监督的增量'),
    'iasffm_fr_avg': ('IA-SFFM + 13 点平均池化', '与中心环带分区采样对照'),
    'fr_avg': ('Decoder 末层在 P3 做 13 点平均池化', '对照中心环带采样'),
}


def insert(text, prefix, row, last=False):
    lines = text.splitlines()
    matches = [i for i,x in enumerate(lines) if x.startswith(prefix)]
    pos = matches[-1 if last else 0]
    if lines[pos].count('|') != row.count('|'):
        raise ValueError('Unexpected column count: ' + lines[pos])
    while pos < len(lines) and lines[pos].startswith('|'):
        pos += 1
    lines.insert(pos, row)
    return '\n'.join(lines) + '\n'


def row(*items):
    return '| ' + ' | '.join(map(str, items)) + ' |'


def replace_line(text, start, line):
    old, = [x for x in text.splitlines() if x.startswith(start)]
    return text.replace(old, line)


def edit(work, folder, v):
    topicdir = work / TOPICS
    chapter = topicdir.parent
    combo = v.startswith('iasffm_')
    topic = topicdir / ('03_模块组合.md' if combo else '01_模型改进.md')
    index = chapter / 'README.md'
    name = folder.name
    a, t = index.read_text(), topic.read_text()
    link = f']({name}/)'
    if link in a or f'](../{name}/)' in t:
        if a.count(link) == t.count(f'](../{name}/)') == 1 and f'| `{v}` |' in t:
            return [index, topic]
        raise ValueError('Partial or duplicate publication')
    models = json.loads((folder/'maturity.json').read_text())['models']
    record = models[v]
    c, q, tr = (record[k] for k in ('coco','equal_recall','train'))
    base = models['R18']['coco']['AP']
    ia = models['IA-SFFM']['coco']['AP']
    ap = c['AP']
    ref = 'IA-SFFM' if combo else 'R18'
    other = v[7:] if combo else v
    if v == 'iasffm_fr_crr_coms':
        ref, other = 'iasffm_fr_crr', 'coms'
    delta = 100*(ap-models[ref]['coco']['AP'])
    desc, target = DETAIL[v]
    total = max(map(int,re.findall(r'^\| (\d+) \| ',a,re.M)))
    n = max(map(int,re.findall(r'^\| (\d+) \| ',t,re.M)))
    a = insert(a, '| 序号 | 原始实验目录', row(total+1,f'[{name}]({name}/)',f'`{v}`',desc), combo)
    a = a.replace(f'{total} 组',f'{total+1} 组')
    for word in (('组双/三','组，详见 [03') if combo else ('组单结构','组，详见 [01')):
        a = a.replace(f'{n} {word}',f'{n+1} {word}')
    t = '\n'.join(x.replace(f'{n} 组', f'{n+1} 组') if x.startswith('#') else x for x in t.splitlines()) + '\n'
    info = [n+1, f'[{v}](../{name}/)']
    if combo:
        info += [desc, f'`{ref}`, `{other}`' if other in models else f'`{ref}`', target]
    else:
        info += ['`baseline`',desc,'+49,793' if v=='fr_crr' else '+25,025',target]
    t = insert(t, '| 序号 | 实验',row(*info))
    vals = [f"{c['AP_M']:.2%}", f"{c['AP_S']:.2%}", f"{c['sodium_AP']:.2%}", f"{c['sodium_ripe_AP']:.2%}",
            f"{q['best_f1']:.2%}",q['FP_R85'],tr['cls_min_epoch']]
    diffs = [f'{delta:+.2f}']
    if combo:
        single = models[other]['coco']['AP'] if other in models else None
        best = max(ia, single or 0, models['fr_crr']['coco']['AP'] if v=='iasffm_fr_crr_coms' else 0)
        diffs = [f'{100*(ap-best):+.2f}', f'{delta-100*(single-base):+.2f}' if ref=='IA-SFFM' and single is not None else '—']
    if v in SYNERGY:
        t = t.replace('| 较最强单模块 |', '| 较最佳已测单模块 |')
        t = t.replace('负值代表两模块互相干扰。','负值表示增益低于简单相加。缺少单模块对照时仅比较 IA-SFFM，不计算交互量。')
        if v=='iasffm_img800':
            t = t.replace('锁定 150 轮配方，', '800 组仅改变输入尺寸，其余采用 640，锁定 150 轮配方，')
    t = insert(t,'| 组合实验 | 最佳轮' if combo else '| 模型 | 最佳轮',
               row(f'`{v}`',f"{tr['best_epoch']} / {tr['total_epochs']}",f"{c['AP50']:.2%}",f'{ap:.2%}',*diffs,*vals))
    decision = '保留作多种子复核候选' if delta>0 and tr['cls_min_epoch']>10 else '暂不替换直接对照'
    conclusion = (f"`{v}` 相对 {ref} 的 AP50–95 变化 {delta:+.2f} 个百分点，中目标 half / ripe AP 为 "
                  f"{c['med_per_class']['half']:.2%} / {c['med_per_class']['ripe']:.2%}，分类损失最低在第 {tr['cls_min_epoch']} 轮。{decision}。")
    if v in SYNERGY:
        decision = '进入复核候选' if delta > 0 else '未超过同种子 IA-SFFM'
        conclusion = (f'{desc} 的验证 AP 为 {ap:.2%}，较 R18 变化 {100*(ap-base):+.2f} 个百分点，'
                      f'较 IA-SFFM 640 变化 {delta:+.2f} 个百分点。{decision}。'
                      + ('分辨率变化的计算成本需单独评估。' if v=='iasffm_img800' else '仅报告单种子筛选结果。'))
    if 'fr_' in v:
        ref_c = models[ref]['coco']
        md = c['med_iou']
        conclusion += (f" 相对 {ref}，AP_M 变化 {100*(c['AP_M']-ref_c['AP_M']):+.2f} 个百分点，"
                       f"中目标 AP90 / AP95 为 {md['AP_M90']:.2%} / {md['AP_M95']:.2%}，"
                       f"half 与 ripe 双向错分 {record['confusion_med']['med_half_ripe']} 次。")
        if v.endswith('fr_avg'):
            counterpart = v.replace('fr_avg','fr_crr')
            diff = 100*(models[counterpart]['coco']['AP']-ap)
            conclusion += f' 中心环带相对平均池化变化 {diff:+.2f} 个百分点。两者参数量不同，不能单独归因于分区。'
        if v=='iasffm_fr_crr':
            a = a.replace('先独立验证 FR-CRR。', f'IA-SFFM + FR-CRR 相对 IA-SFFM 变化 {delta:+.2f} 个百分点。')
            if '     2. 下一批验证：**`FR-CRR`**' in t:
                t = replace_line(t,'     2. 下一批验证：**`FR-CRR`**',f'     2. IA-SFFM + FR-CRR 的 AP 为 {ap:.2%}。{decision}。')
        if v=='iasffm_fr_crr_coms':
            conclusion += ' 三模块的增量相对 IA-SFFM + FR-CRR 计算，不报告二阶交互量。'
    heading = next(x for x in t.splitlines() if x.startswith('## 三、'))
    t = t.replace(heading,heading+'\n\n'+conclusion)
    files = [index,topic]
    analysis = chapter/'数据分析.md'
    overview = chapter.parent/'README.md'
    b, o = analysis.read_text(), overview.read_text()
    if v=='iasffm_coms':
        a = replace_line(a,'| **03 模块组合**','| **03 模块组合** | [03_模块组合.md](专题分析/03_模块组合.md) | 8 组双/三模块叠加实验 | IA-SFFM + COMS 低于 IA-SFFM，先独立验证 FR-CRR。 |')
        t = t.replace('7/7 组合全负交互的铁证规律','前七组组合的单种子观察').replace('加性交互量全部为显著负值','可计算的加性交互量均为负值').replace('决定性病因写在','需关注').replace('本身已接近容量上限','是否接近容量上限仍需验证')
        t = replace_line(t,'     1. 正在验证', '     1. IA-SFFM + COMS 的 FP@R85 从 821 增至 1042，钠黄光 ripe AP 从 56.39% 降到 43.56%。没有新增 Neck 模块也在第 7 轮出现分类损失最低点，不能仅凭该轮次判定原因。')
        aux = topicdir/'02_辅助监督与损失机制.md'
        u = aux.read_text().replace('优先推进为创新三：`COMS`（待 `iasffm_coms` 组合结果定案）','保留 COMS 单模块结果，暂不选用 IA-SFFM + COMS')
        u = replace_line(u,'   - **需重点关注的风险点**','   - 加入 IA-SFFM 后，中目标 half / ripe AP 为 73.51% / 69.53%，低于单独使用 IA-SFFM 的 74.50% / 70.52%。[组合数据](03_模块组合.md)')
        aux.write_text(u)
        files.append(aux)
        b = replace_line(b,'### 2. 7/7','### 2. 组合实验的分类损失与验证精度')
        b = replace_line(b,'2. **创新三','2. **有序监督候选 COMS**。单独使用有利于中目标 half，叠加 IA-SFFM 后总体 AP 下降 0.89 个百分点，且未增加 Neck 模块也出现第 7 轮分类损失最低。暂不采用该组合，不能把早期最低点单独归因于 Neck 容量。')
        b = replace_line(b,'3. **创新二','3. **待验证的 FR-CRR**。先比较原生 R18 与 IA-SFFM 各自加入中心环带采样后的表现。分类残差不直接进入回归头，共享特征仍可能改变定位。')
        o = o.replace('正在验证 `IA-SFFM + COMS`','`IA-SFFM + COMS` 验证 AP 为 70.56%，暂不选用该组合').replace('Step 2 待接棒','Step 2 验证阶段')
    if v in ('iasffm_coms','fr_crr','iasffm_fr_crr','iasffm_fr_crr_coms') or ap>ia:
        b = insert(b,'| 模型 | 所属专题',row(f'`{v}`','03 模块组合' if combo else '01 模型改进',f"{c['AP50']:.2%}",f'{ap:.2%}',*vals,decision))
        if v in SYNERGY:
            heading = next(x for x in o.splitlines() if x.startswith('## 二、'))
            o = o.replace(heading, heading+'\n\n'+conclusion)
        elif v!='iasffm_coms':
            b = replace_line(b,'3. **', '3. **FR-CRR 验证**。'+conclusion)
            if v=='iasffm_fr_crr_coms':
                b = b.replace('暂不采用该组合，','暂不采用 IA-SFFM + COMS 双模块，')
            o = replace_line(o,'  - **创新二','  - **创新二（FR-CRR 验证）**。'+conclusion)
        analysis.write_text(b)
        overview.write_text(o)
        files.extend([analysis,overview])
    index.write_text(a)
    topic.write_text(t)
    return files


def publish_topic(folder, variant):
    publish_changes(ROOT,[TOPICS],lambda work:edit(work,folder,variant),f'Integrate {variant} into chapter comparisons and decisions')
