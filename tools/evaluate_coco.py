"""Score detection JSON from any model using the same pycocotools COCO evaluator."""
import argparse
import copy
import hashlib
import json
import math
from importlib import metadata
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate(annotations, predictions, output):
    annotations, predictions = Path(annotations), Path(predictions)
    ground_truth = COCO(str(annotations))
    records = json.loads(predictions.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError('Predictions must be a COCO detection list')
    for record in records:
        if record['image_id'] not in ground_truth.imgs:
            raise ValueError(f'Unknown image_id or mismatched ID type: {record["image_id"]!r}')
        if record['category_id'] not in ground_truth.cats:
            raise ValueError(f'Unknown category_id: {record["category_id"]!r}; check class order and category mapping')
        if len(record['bbox']) != 4 or not all(math.isfinite(float(x)) for x in record['bbox']):
            raise ValueError('Each bbox must contain four finite xywh coordinates')
        if min(record['bbox'][2:]) < 0 or not math.isfinite(float(record['score'])):
            raise ValueError('Negative box extent or non-finite score')
    # COCOeval sorts/uniques IDs and cannot handle mixed numeric and string filenames.
    # Validate original IDs first, then use one deterministic integer namespace internally.
    image_ids = {image_id: i + 1 for i, image_id in enumerate(ground_truth.imgs)}
    normalized = copy.deepcopy(ground_truth.dataset)
    for image in normalized['images']:
        image['id'] = image_ids[image['id']]
    for annotation in normalized['annotations']:
        annotation['image_id'] = image_ids[annotation['image_id']]
    ground_truth.dataset = normalized
    ground_truth.createIndex()
    records = copy.deepcopy(records)
    for record in records:
        record['image_id'] = image_ids[record['image_id']]
    if records:
        detected = ground_truth.loadRes(records)
    else:
        detected = COCO()
        detected.dataset = dict(images=list(ground_truth.imgs.values()), categories=list(ground_truth.cats.values()),
                                annotations=[])
        detected.createIndex()
    evaluator = COCOeval(ground_truth, detected, 'bbox')
    evaluator.params.imgIds = list(ground_truth.imgs)
    evaluator.params.catIds = list(ground_truth.cats)
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    keys = ['AP50_95', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
            'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large']
    result = dict(evaluator='pycocotools.COCOeval/bbox', pycocotools=metadata.version('pycocotools'),
                  max_detections=[1, 10, 100], annotations=str(annotations.resolve()),
                  image_id_normalization='1-based annotation image order, after exact original-ID validation',
                  annotations_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),
                  predictions=str(predictions.resolve()),
                  predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
                  images=len(ground_truth.imgs), prediction_count=len(records),
                  metrics={key: float(value) for key, value in zip(keys, evaluator.stats)})
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.annotations, args.predictions, args.output), indent=2, ensure_ascii=False))
