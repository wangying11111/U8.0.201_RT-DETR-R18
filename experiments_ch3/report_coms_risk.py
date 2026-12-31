"""Aggregate verified frozen-val policies without selecting thresholds from val."""
import argparse
import json
from pathlib import Path
import statistics as st


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def row(*items):
    return '| ' + ' | '.join(map(str, items)) + ' |'


def fmt(vals, percent=True):
    if not vals or None in vals:
        return '—'
    scale = 100 if percent else 1
    vals = [x * scale for x in vals]
    return (f'{st.mean(vals):.2f}' if percent else f'{st.mean(vals):.4f}') + (
        (f' ± {st.stdev(vals):.2f}' if percent else f' ± {st.stdev(vals):.4f}') if len(vals)>1 else '')


def table(cols):
    head = cols.split()
    return [row(*head),row(*['---']*len(head))]


def report(results, out):
    groups={'R18':['R18'],'IA':['IA0','IA1','IA2'],'IA+v2':['v2_0','v2_1','v2_2']}
    if 'v3_0' in results:
        groups['IA+v3']=['v3_0']
    methods=list(results['R18']['val'])
    base='native_conf'
    primary='calibrated_main_risk'
    secondary='calibrated_own_risk'
    raw='native_ripe_all'
    assert {base,primary,secondary,raw} <= set(methods)
    def rows(labels, method, goal):
        return [results[l]['val'][method][goal] for l in labels]
    def describe(method):
        a=rows(groups['IA'],method,'97')
        return f"{method} 在 {sum(t['meets_target'] for t in a)}/3 个种子达到 97% 目标，成熟果召回为 {fmt([t['recall'] for t in a])}%"
    # Paired screen, two native controls. No preferred seed or threshold picked on validation data.
    def wins(method):
        a=rows(groups['IA'],method,'97')
        if not all(t['meets_target'] for t in a):return False
        for control in [base,raw]:
            b=rows(groups['IA'],control,'97')
            diff=[x['recall']-y['recall'] for x,y in zip(a,b)]
            if not (sum(d>0 for d in diff)>=2 and st.mean(diff)>0):return False
        return True
    verdict='。'.join(describe(k) for k in [base,raw,primary,secondary])+'。'
    winners=[m for m in (primary,secondary) if wins(m)]
    verdict+=('建议进一步复核 '+', '.join(winners)+'。' if winners else '尚无充分证据将原生决策替换为 COMS-Risk。')
    verdict+='仅为图像级视觉决策模拟，未测机械臂实际采摘成功率。'
    md=['# 冻结检测器的全图选择性采摘评估','',verdict,'',
        '每图保留全部 300 个查询。候选按各自排序，在图内按 IoU ≥ 0.50 依次匹配尚未占用的最高重叠 GT，匹配时不看类别。未匹配背景、重复框、误采未熟和半熟分别计错。所有成熟果进入召回分母。空采摘集合的纯度未定义，以 — 表示。',
        '阈值只从训练集独立场景组确定。下表数值按种子等权，百分数列报告均值与样本标准差，n=1 仅列点值。达标次数按固定阈值实测。验证集上限只供诊断，禁止用于选阈值。95、97、98 为纯度目标。97 为主要比较点。两种风险策略分别要求 IA 三个种子均达标，且对两种原生阈值控制均满足召回均值提高和至少两次配对胜出。该规则仅作工程筛选。',
        '','## 固定阈值全图结果','']+table('模型 n 方法 目标 达标 纯度 召回 误采率 漏采率 F1 验证上限召回')
    for g,labels in groups.items():
        for k in [base,raw,'native_own_risk','nominal_own_risk','coms_own_risk',primary,secondary]:
            for goal in ['95','97','98']:
                a=rows(labels,k,goal)
                md.append(row(g,len(a),k,goal,sum(x['meets_target'] for x in a),
                              *[fmt([x[f] for x in a]) for f in ['purity','recall','false_pick_rate','missed_rate','f1','val_oracle_recall']]))
    md+=['','## IA-SFFM 三种子的全部对照与代价敏感性','','main 限定原检测头预测成熟，own 使用对应概率最大类。native_conf 保留原生类别，native_ripe_all 对全部查询的成熟分数直接设阈值。q 表示定位有效概率。entropy 用原生类别和相应概率熵排序。cost0.5、cost2 将误采代价减半或加倍。','']+table('方法 达标种子数 纯度 召回 F1')
    for k in methods:
        a=rows(groups['IA'],k,'97')
        md.append(row(k,sum(x['meets_target'] for x in a),*[fmt([x[f] for x in a]) for f in ['purity','recall','f1']]))
    md+=['','## 97% 目标下的误采与漏采明细','']+table('检测器 方法 阈值 采摘 正确 背景 重复 未熟 半熟 漏采 成熟GT')
    for label,r in results.items():
        for k in [base,raw,primary,secondary]:
            m=r['val'][k]['97']
            md.append(row(label,k,'—' if m['threshold'] is None else f"{m['threshold']:.6f}",*[m[f] for f in ['attempts','tp','background','duplicate','immature','half','missed','ripe_gt']]))
    md+=['','## 97% 目标下分光照表现','']+table('模型 方法 光照 纯度 召回 F1')
    for g,labels in groups.items():
        for k in [base,primary,secondary]:
            a=rows(labels,k,'97')
            for l in a[0]['by_light']:
                md.append(row(g,k,l,*[fmt([x['by_light'][l][f] for x in a]) for f in ['purity','recall','f1']]))
    md+=['','## 同一批已匹配正例上的分类校准','','原生最大分数 ≥0.25，按原生分数匹配。此表只解释分类校准，不能充当全图采摘结果。','']+table('模型 概率来源 准确率 NLL Brier ECE')
    for g,labels in groups.items():
        for k in results['R18']['conditional']:
            a=[results[l]['conditional'][k] for l in labels]
            md.append(row(g,k,*[fmt([x[f] for x in a],f=='accuracy') for f in ['accuracy','nll','brier','ece']]))
    md+=['','## 冻结与导出核验','','各组模型评估前后状态哈希相同，并已验证钩子不改变验证集原始输出。ONNX 误差对应有序探针，完整策略尚未在工控机实测。见 [原始数据](COMS-Risk.json) 和 [技术说明](../../experiments_ch3/README.md)。','']+table('检测器 权重SHA256 双温度 ONNX最大误差')
    for label,r in results.items():
        md.append(row(label,r['detector_sha256'],','.join(f'{t:.4f}' for t in r['policy']['temps']['coms']),f"{r['deploy']['ort_max_abs']:.3g}"))
    dump(out/'COMS-Risk.json',dict(conclusion=verdict,detectors=results,groups=groups))
    (out/'COMS-Risk.md').write_text('\n'.join(md)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, help='Parent of R18, IA0/1/2, v2_0/1/2 and optional v3_0')
    root = parser.parse_args().root
    labels = ['R18', 'IA0', 'IA1', 'IA2', 'v2_0', 'v2_1', 'v2_2']
    if (root / 'v3_0/result.json').exists():
        labels.append('v3_0')
    data = {k: json.loads((root / k / 'result.json').read_text()) for k in labels}
    for rec in data.values():
        assert rec['state_before'] == rec['state_after']
        assert rec['val_images'] == 385 and rec['val_boxes'] == 3582
        for key in ('manifest', 'val_gt', 'groups', 'script_sha256'):
            assert rec[key] == data['R18'][key]
    report(data, root)
