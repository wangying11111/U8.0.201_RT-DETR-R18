"""Validate or test a checkpoint and export predictions for shared COCO evaluation."""
import argparse
import json
from pathlib import Path

from ultralytics import RTDETR, __baseline__
from ultralytics.utils import yaml_load

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__baseline__ + ' validation')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--cfg', default=str(ROOT / 'configs/val.yaml'))
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--device')
    for name in ('batch', 'imgsz', 'workers', 'max-det'):
        parser.add_argument('--' + name, type=int)
    parser.add_argument('--conf', type=float)
    parser.add_argument('--project', default=str(ROOT / 'runs/val'))
    parser.add_argument('--name', default=__baseline__)
    parser.add_argument('--letterbox', action='store_true')
    args = vars(parser.parse_args())
    import ultralytics.models.rtdetr.val as geometry
    geometry.LETTERBOX = args.pop('letterbox')
    model = RTDETR(args.pop('weights'))
    settings = yaml_load(args.pop('cfg'))
    settings.update({k: v for k, v in args.items() if v is not None})
    settings['save_json'] = True
    metrics = model.val(**settings)
    prediction_file = metrics.save_dir / 'predictions.json'
    if not prediction_file.exists():
        prediction_file.write_text('[]\n', encoding='utf-8')
    per_class = []
    for i, class_id in enumerate(metrics.box.ap_class_index):
        class_id = int(class_id)
        per_class.append(dict(class_id=class_id, name=metrics.names[class_id],
                              precision=float(metrics.box.p[i]), recall=float(metrics.box.r[i]),
                              f1=float(metrics.box.f1[i]), AP50=float(metrics.box.ap50[i]),
                              AP75=float(metrics.box.all_ap[i, 5]), AP50_95=float(metrics.box.ap[i])))
    report = dict(baseline=__baseline__, split=args['split'], evaluator='internal_101_point_AP',
                  metrics={k: float(v) for k, v in metrics.results_dict.items()}, per_class=per_class,
                  predictions=str(prediction_file))
    (metrics.save_dir / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
