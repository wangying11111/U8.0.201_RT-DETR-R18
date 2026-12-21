"""Chapter 3 priority-ordered training & val-only evaluation queue for 4070 Ti.

Default priority order (fast risk validation first):
    1. iasffm       (Variant 2: +IA-SFFM)
    2. adcff_iasffm (Variant 6: +ADCFF + IA-SFFM full model)
    3. adcff        (Variant 5: +ADCFF = DySample + EMA)
    4. dysample     (Variant 3: +DySample)
    5. ema          (Variant 4: +EMA)

Usage (after Step 1 anti-overfitting probe decides which frozen recipe to lock):
    python -u experiments_ch3/run_ch3_queue.py \
        --recipe baseline \
        --data /home/esir/ssd_2t/wy/u_RTdetr_v18/dataset/tomato_clean_v2/tomato_clean_v2.yaml \
        --device 0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments_ch3.common_eval import (
    evaluate_val_predictions,
    parse_results_csv,
    sha256_file,
    verify_dataset_v2,
    write_diagnosis_markdown,
)
from experiments_ch3.publish import publish_result
from experiments_ch3.compare_val_thresholds import LABELS, PHASE1, S31
from tools.ch3_weight_remap import VARIANT_REGISTRY

RECIPE_MAP = {
    'img800': ROOT / 'configs/train-r18-v2-img800.yaml',
    'baseline': ROOT / 'configs/train-r18-v2-e150-p40.yaml',
    'p4_letterbox': ROOT / 'configs/train-r18-v2-e150-p40.yaml',
    'lr1': ROOT / 'configs/train-r18-v2-e150-p40.yaml',
    'lr2': ROOT / 'configs/train-r18-v2-lr5e5-e150-p40.yaml',
    'lr4': ROOT / 'configs/train-r18-v2-lr75e6.yaml',
    'lrbest': ROOT / 'configs/train-r18-v2-e150-p40.yaml',
    'lr3': ROOT / 'configs/train-r18-v2-cos-e80.yaml',
    'anti_overfit': ROOT / 'configs/train-r18-anti-overfit.yaml',
}

STUDY = {'seed2': 'baseline', 'hsv_mild': 'mild', 'hsv_zero': 'zero', 'letterbox': 'baseline'}
for tag, cfg in STUDY.items():
    RECIPE_MAP[tag] = RECIPE_MAP['baseline'] if cfg == 'baseline' else ROOT/f'configs/train-r18-v2-hsv-{cfg}.yaml'

DEFAULT_PRIORITY_QUEUE = ['iasffm', 'adcff_iasffm', 'adcff', 'dysample', 'ema']

BASELINE_REF = {
    'AP50': '83.43%',
    'AP': '71.02%',
    'sodium_AP': '58.70%',
    'AP_S': '39.99%',
    'ripe_AP': '67.83%',
}


def run_cmd(args: list[str], env: dict) -> None:
    print('[CMD]', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, env=env, check=True)


def write_master_table(out_root: Path, summaries: list[dict]) -> None:
    def pct(v):
        return '—' if v is None else f'{v * 100:.2f}%'

    lines = [
        '# 第三章消融队列验证集总表（tomato_clean_v2, val only）',
        '',
        'P、R 取 conf≥0.25、IoU=0.50 的同类别匹配结果，跨三类汇总 TP、FP、FN 后计算（micro）。'
        'AP50 与 AP50–95 使用 COCOeval，在各置信度下计算并对三类取平均。所有指标来自 best.pt 的验证集评估。',
        '',
        '|实验名|变体|最佳轮/总轮|P|R|AP50|AP50–95|钠黄光 AP50–95|钠黄光 ripe AP|small AP|ripe AP50–95|immature FP|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        '|Baseline R18 (e150_p40_seed0)|baseline|65/105|69.46%|86.93%|83.43%|71.02%|58.70%|53.32%|39.99%|67.83%|793|',
    ]
    for s in summaries:
        diagnosis_path = out_root / s['experiment'] / 'diagnosis.json'
        micro = json.loads(diagnosis_path.read_text(encoding='utf-8'))['overall_point_counts']['micro']
        lines.append(
            f"|{s['experiment']}|{s['variant']}|{s['best_epoch']}/{s['epochs_completed']}|"
            f"{pct(micro['P'])}|{pct(micro['R'])}|{pct(s['AP50'])}|{pct(s['AP'])}|{pct(s['sodium_AP'])}|{pct(s['sodium_ripe_AP'])}|"
            f"{pct(s['AP_S'])}|{pct(s['ripe_AP'])}|{s['immature_bg_fp']}|"
        )
    (out_root / 'summary_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Chapter 3 ablation queue on 4070 Ti (val only).')
    parser.add_argument('--recipe', choices=sorted(RECIPE_MAP), required=True,
                        help='Frozen recipe selected after Step 1: baseline or anti_overfit')
    parser.add_argument('--cfg', help='Optional explicit training YAML overriding --recipe')
    parser.add_argument('--variants', nargs='+', default=DEFAULT_PRIORITY_QUEUE,
                        choices=sorted(VARIANT_REGISTRY))
    parser.add_argument(
        '--data',
        default='/home/esir/ssd_2t/wy/u_RTdetr_v18/dataset/tomato_clean_v2/tomato_clean_v2.yaml',
    )
    parser.add_argument('--weights', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    parser.add_argument('--device', default='0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--backbone-lr-mult', type=float, default=1.0)
    parser.add_argument('--out-root', default=str(ROOT / 'runs_ch3'))
    parser.add_argument('--finish-evaluated', action='store_true',
                        help='Finish reporting a trained run with completed standalone val predictions')
    parser.add_argument('--publish', action='store_true', help='Archive completed runs on thesis/ch3-code')
    parser.add_argument('--skip-verify', action='store_true')
    parser.add_argument('--resume-incomplete', action='store_true', help='Resume existing unfinished runs from last.pt')
    parser.add_argument('--skip-dataset-verify', action='store_true')
    args = parser.parse_args()

    data_yaml = Path(args.data).resolve()
    ds_dir = data_yaml.parent
    cfg_path = Path(args.cfg).resolve() if args.cfg else RECIPE_MAP[args.recipe].resolve()
    weights_path = Path(args.weights).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''),
        YOLO_AUTOINSTALL='false',
        PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',
    )

    if not args.skip_dataset_verify:
        verify_dataset_v2(ds_dir, data_yaml)
        print('[OK] Verified frozen tomato_clean_v2 integrity and zero cross-split hash leakage.', flush=True)

    # Mandatory pre-flight 6-point check before spending GPU hours
    if not args.skip_verify:
        run_cmd([
            sys.executable, '-u', str(ROOT / 'tools/verify_chapter3.py'),
            '--weights', str(weights_path),
            '--check-onnx',
        ], env=env)

    recipe_hash = sha256_file(cfg_path)
    weight_hash = sha256_file(weights_path)
    manifest_hash = sha256_file(ds_dir / 'manifest.csv')
    if args.recipe in STUDY:
        assert args.variants == ['baseline'] and args.seed == (2 if args.recipe == 'seed2' else 0)
        assert out_root == ROOT/'runs_ch3/baseline_study' and cfg_path == RECIPE_MAP[args.recipe]
        assert args.backbone_lr_mult == 1.0
    geometry = ['--letterbox'] if args.recipe in ('letterbox','p4_letterbox') else []
    is_lr_probe = args.recipe in ('lr1', 'lr2', 'lr3')
    if is_lr_probe:
        expected_mult = 0.1 if args.recipe == 'lr1' else 1.0
        if (args.variants, args.seed, args.backbone_lr_mult, cfg_path) != (
                ['iasffm'], 0, expected_mult, RECIPE_MAP[args.recipe]):
            raise ValueError('Wrong IA-SFFM LR probe settings')
        controls = out_root.parent if out_root.name == 'lr_study' else out_root
        reference = json.loads((controls / 'r18_iasffm_baseline_seed0/summary.json').read_text())
        assert reference['dataset_manifest_sha256'] == manifest_hash and reference['pretrained_sha256'] == weight_hash
        assert reference['recipe_sha256'] == sha256_file(RECIPE_MAP['baseline'])

    def refresh_table():
        if is_lr_probe or args.recipe in STUDY:
            return  # Keep the original ablation table intact. LR probes have a separate report.
        summaries = []
        for label in dict.fromkeys([*DEFAULT_PRIORITY_QUEUE, *VARIANT_REGISTRY]):
            path = out_root / f'r18_{label}_{args.recipe}_seed{args.seed}' / 'summary.json'
            if path.exists():
                record = json.loads(path.read_text())
                if (record['recipe_sha256'], record['pretrained_sha256'], record['dataset_manifest_sha256'], record['backbone_lr_mult']) != (recipe_hash, weight_hash, manifest_hash, args.backbone_lr_mult):
                    raise ValueError(f'Run inputs differ from stored result: {path}')
                summaries.append(record)
        if args.recipe == 'p4_letterbox':
            historical = sorted(out_root.glob('r18_*_baseline_seed0/summary.json'))
            summaries = [json.loads(path.read_text()) for path in historical] + summaries
        write_master_table(out_root, summaries)
    def finish_result(exp_dir, variant):
        refresh_table()
        report = None
        if variant in ('cgd', 'adcff_v2') and args.recipe == 'baseline' and args.seed == 0:
            variants = ['dysample', 'adcff', 'cgd']
            if variant == 'adcff_v2':
                variants.append(variant)
            report = exp_dir / 'CGD验证对照.md'
        elif variant in S31 and args.recipe == 'baseline' and args.seed == 0:
            variants = ['iasffm', 'yolov8m'] + [
                v for v in S31 if (out_root / f'r18_{v}_baseline_seed0/summary.json').exists()]
            report = out_root / '3.1候选对照.md'
        elif variant in PHASE1 and args.recipe == 'baseline' and args.seed == 0:
            variants = ['iasffm', 'dysample', 'o2m_t', 'yolov8m'] + [
                v for v in PHASE1 if (out_root / f'r18_{v}_baseline_seed0/summary.json').exists()]
            report = out_root / '第一阶段五组消融分析.md'
        if is_lr_probe:
            from experiments_ch3.lr_diagnostics import write_report
            report = write_report(out_root, args.recipe)
        elif report is not None:
            temporary = report.with_suffix('.tmp')
            with temporary.open('w', encoding='utf-8') as output:
                subprocess.run([sys.executable, '-m', 'experiments_ch3.compare_val_thresholds',
                                '--runs', str(out_root), '--variants', *variants, '--details'],
                               cwd=ROOT, env=env, stdout=output, check=True)
            temporary.replace(report)
            if variant in PHASE1:
                body = report.read_text(encoding='utf-8').split(f'\n### {LABELS[variant]}\n', 1)[1].split('\n### ', 1)[0]
                (exp_dir / '消融分析.md').write_text(
                    f'# {LABELS[variant]}\n\ntomato_clean_v2 验证集，seed=0。表中各项为本组减参照，'
                    'AP 单位为百分点，误判和漏检取 conf≥0.25 的混淆矩阵，FP 取召回至少 85% 的最高阈值。'
                    '窗口分别为截至峰值的 10 轮和末 10 轮。80 个大目标中有 67 个来自钠黄光，解读 AP_L 时需同时考虑光照。\n' + body, encoding='utf-8')
        if args.publish:
            publish_result(ROOT, exp_dir, report if is_lr_probe or (report and report.parent == out_root) else None)

    refresh_table()
    for variant in args.variants:
        exp_name = f'r18_{variant}_{args.recipe}_seed{args.seed}'
        exp_dir = out_root / exp_name
        train_dir = exp_dir / 'train' / exp_name
        summary_file = exp_dir / 'summary.json'

        if summary_file.is_file():
            print(f'[SKIP] Completed experiment found: {exp_name}', flush=True)
            finish_result(exp_dir, variant)
            continue

        best_pt = train_dir / 'weights' / 'best.pt'
        results_csv = train_dir / 'results.csv'
        val_gt = exp_dir / 'val_gt.json'
        val_dir = exp_dir / 'inference'
        if train_dir.exists():
            from ultralytics.utils import yaml_load
            if not (args.finish_evaluated or args.resume_incomplete):
                raise FileExistsError(f'Run already exists: {train_dir}')
            saved = yaml_load(train_dir / 'args.yaml')
            cfg = yaml_load(cfg_path)
            expected = {**cfg, 'save_period': -1, 'name': exp_name, 'project': str(train_dir.parent),
                        'seed': args.seed, 'data': str(data_yaml), 'model': str(VARIANT_REGISTRY[variant].yaml_path)}
            for key, value in expected.items():
                if saved.get(key) != value:
                    raise ValueError(f'Saved training setting differs: {key}')
            report = json.loads((train_dir / 'weight_remap_report.json').read_text())
            if report['variant'] != variant or not report['strict_verified']:
                raise ValueError('Saved run variant or remap verification differs')
        if train_dir.exists() and args.finish_evaluated:
            val_meta = json.loads((val_dir / 'r18_val/metrics.json').read_text())
            if val_meta['split'] != 'val' or not best_pt.is_file():
                raise ValueError('Missing completed best-weight validation')
            print(f'[RECOVER] Using completed training and val: {exp_name}', flush=True)
        else:
            exp_dir.mkdir(parents=True, exist_ok=True)

            # Final validation strips the optimizer from last.pt. If the machine later
            # rebooted before standalone COCO evaluation, do not retrain a completed model.
            finalized = False
            if train_dir.exists() and best_pt.is_file() and (train_dir / 'results.png').is_file():
                import torch
                checkpoint = torch.load(train_dir / 'weights/last.pt', map_location='cpu', weights_only=False)
                finalized = checkpoint.get('epoch') == -1 and checkpoint.get('optimizer') is None
                del checkpoint
            if finalized:
                print(f'[RECOVER] Completed training, restarting val only: {exp_name}', flush=True)
                partial = val_dir / 'r18_val'
                if partial.is_dir():
                    if (partial / 'metrics.json').is_file():
                        raise RuntimeError('Validation exists. Check predictions and use --finish-evaluated.')
                    partial.rename(val_dir / f'r18_val.partial.{partial.stat().st_mtime_ns}')
            else:
                resume_args = ['--resume', str(train_dir / 'weights/last.pt')] if train_dir.exists() else []
                print(f'\n==================== STARTING {exp_name} ====================', flush=True)
                run_cmd([
                    sys.executable, '-u', str(ROOT / 'train_ch3.py'),
                    '--variant', variant,
                    '--data', str(data_yaml),
                    '--cfg', str(cfg_path),
                    '--weights', str(weights_path),
                    '--device', str(args.device),
                    '--seed', str(args.seed),
                    '--backbone-lr-mult', str(args.backbone_lr_mult),
                    '--project', str(train_dir.parent),
                    '--name', exp_name,
                    *geometry, *resume_args,
                ], env=env)

            if not best_pt.is_file():
                raise FileNotFoundError(f'Missing best.pt for {exp_name}: {best_pt}')

            run_cmd([
                sys.executable, str(ROOT / 'tools/yolo_to_coco.py'),
                '--data', str(data_yaml),
                '--split', 'val',
                '--output', str(val_gt),
            ], env=env)

            run_cmd([
                sys.executable, str(ROOT / 'val.py'),
                '--weights', str(best_pt),
                '--data', str(data_yaml),
                '--split', 'val',
                '--device', str(args.device),
                '--batch', '8',
                *(['--imgsz', '800'] if args.recipe == 'img800' else []),
                '--project', str(val_dir),
                '--name', 'r18_val', *geometry,
            ], env=env)

        diag_json = exp_dir / 'diagnosis.json'
        diag = evaluate_val_predictions(val_gt, val_dir / 'r18_val' / 'predictions.json', diag_json)
        write_diagnosis_markdown(exp_name, diag, results_csv, exp_dir / '验证集诊断.md', baseline_ref=BASELINE_REF)

        history = parse_results_csv(results_csv)
        best_row = max(history, key=lambda r: (float(r['metrics/mAP50-95(B)']), int(float(r['epoch']))))
        summary = {
            'experiment': exp_name,
            'variant': variant,
            'recipe': args.recipe,
            'letterbox': bool(geometry),
            'recipe_sha256': recipe_hash,
            'dataset_manifest_sha256': manifest_hash,
            'backbone_lr_mult': args.backbone_lr_mult,
            'code_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
            'pretrained_sha256': sha256_file(weights_path),
            'seed': args.seed,
            'epochs_completed': len(history),
            'best_epoch': int(float(best_row['epoch'])),
            'AP50': diag['whole_coco']['AP50'],
            'AP': diag['whole_coco']['AP'],
            'AP_S': diag['whole_coco']['AP_S'],
            'sodium_AP': diag['lights'].get('钠黄光', {}).get('coco', {}).get('AP'),
            'sodium_ripe_AP': diag.get('sodium_ripe_ap'),
            'ripe_AP': diag['categories']['ripe']['AP'],
            'immature_bg_fp': int(diag['confusion']['matrix'][3][0]),
            'evaluated': 'val only',
        }
        recovery = train_dir / 'resume_history.jsonl'
        if recovery.is_file():
            summary['resumes'] = [json.loads(line) for line in recovery.read_text().splitlines()]
            with (exp_dir / '验证集诊断.md').open('a', encoding='utf-8') as note:
                for record in summary['resumes']:
                    note.write(f"\n本组从第 {record['next_epoch']} 轮续训，恢复训练权重、优化器、EMA、学习率及早停计数。"
                               "检查点未保存随机数、采样器及未累积完成的梯度，无法保证与连续运行逐步一致。\n")
        summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        finish_result(exp_dir, variant)
        print(f'[DONE] {exp_name} | AP50={summary["AP50"]*100:.2f}% AP50-95={summary["AP"]*100:.2f}% '
              f'sodium={summary["sodium_AP"]*100:.2f}%', flush=True)

    refresh_table()
    print(f'\nAll requested variants completed. Master table: {out_root / "summary_table.md"}', flush=True)


if __name__ == '__main__':
    main()
