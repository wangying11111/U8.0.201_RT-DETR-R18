"""Step 1: Run the single-variable anti-overfitting baseline probe on tomato_clean_v2.

Usage (on 4070 Ti):
    python -u experiments_ch3/run_anti_overfit.py \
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


def main() -> None:
    parser = argparse.ArgumentParser(description='Run R18 anti-overfitting probe on tomato_clean_v2 (val only).')
    parser.add_argument(
        '--data',
        default='/home/esir/ssd_2t/wy/u_RTdetr_v18/dataset/tomato_clean_v2/tomato_clean_v2.yaml',
        help='Path to frozen tomato_clean_v2.yaml',
    )
    parser.add_argument('--cfg', default=str(ROOT / 'configs/train-r18-anti-overfit.yaml'))
    parser.add_argument('--weights', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    parser.add_argument('--device', default='0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', default=str(ROOT / 'runs_ch3/r18_tomato_clean_v2_anti_overfit_seed0'))
    parser.add_argument('--skip-dataset-verify', action='store_true')
    args = parser.parse_args()

    data_yaml = Path(args.data).resolve()
    ds_dir = data_yaml.parent
    out_dir = Path(args.out_dir).resolve()
    if args.seed != 0 and out_dir.name.endswith('_seed0'):
        out_dir = out_dir.with_name(out_dir.name[:-6] + f'_seed{args.seed}')

    if not args.skip_dataset_verify:
        verify_dataset_v2(ds_dir, data_yaml)
        print('[OK] Verified frozen tomato_clean_v2 integrity and zero cross-split hash leakage.', flush=True)

    run_dir = out_dir / 'train' / out_dir.name
    if run_dir.exists():
        raise FileExistsError(f'Run directory already exists (refusing to overwrite): {run_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''),
        YOLO_AUTOINSTALL='false',
        PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',
    )

    # 1. Train native R18 with anti-overfitting recipe
    run_cmd([
        sys.executable, '-u', str(ROOT / 'train.py'),
        '--data', str(data_yaml),
        '--model', str(Path(args.weights).resolve()),
        '--cfg', str(Path(args.cfg).resolve()),
        '--device', str(args.device),
        '--seed', str(args.seed),
        '--project', str(run_dir.parent),
        '--name', out_dir.name,
    ], env=env)

    best_pt = run_dir / 'weights' / 'best.pt'
    results_csv = run_dir / 'results.csv'
    if not best_pt.is_file():
        raise FileNotFoundError(f'Expected best.pt missing: {best_pt}')

    # 2. Export val GT COCO json & run val.py (strictly val only, test untouched)
    val_gt = out_dir / 'val_gt.json'
    run_cmd([
        sys.executable, str(ROOT / 'tools/yolo_to_coco.py'),
        '--data', str(data_yaml),
        '--split', 'val',
        '--output', str(val_gt),
    ], env=env)

    val_dir = out_dir / 'inference'
    run_cmd([
        sys.executable, str(ROOT / 'val.py'),
        '--weights', str(best_pt),
        '--data', str(data_yaml),
        '--split', 'val',
        '--device', str(args.device),
        '--batch', '8',
        '--project', str(val_dir),
        '--name', 'r18_val',
    ], env=env)

    # 3. Run shared pycocotools diagnosis & markdown summary
    diag_json = out_dir / 'diagnosis.json'
    diag = evaluate_val_predictions(val_gt, val_dir / 'r18_val' / 'predictions.json', diag_json)
    md_path = out_dir / '验证集诊断.md'
    write_diagnosis_markdown(out_dir.name, diag, results_csv, md_path, baseline_ref=BASELINE_REF)

    history = parse_results_csv(results_csv)
    best_row = max(history, key=lambda r: float(r['metrics/mAP50-95(B)']))
    meta = {
        'experiment': out_dir.name,
        'recipe_cfg': str(Path(args.cfg).resolve()),
        'recipe_sha256': sha256_file(Path(args.cfg).resolve()),
        'pretrained_sha256': sha256_file(Path(args.weights).resolve()),
        'epochs_completed': len(history),
        'best_epoch_by_csv': int(float(best_row['epoch'])),
        'val_coco_AP50': diag['whole_coco']['AP50'],
        'val_coco_AP': diag['whole_coco']['AP'],
        'sodium_AP': diag['lights'].get('钠黄光', {}).get('coco', {}).get('AP'),
        'sodium_ripe_AP': diag.get('sodium_ripe_ap'),
        'evaluated': 'val only',
    }
    (out_dir / 'summary.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\n=== Anti-Overfitting Probe Summary (val only) ===', flush=True)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    print(f'Full report written to: {md_path}', flush=True)


if __name__ == '__main__':
    main()
