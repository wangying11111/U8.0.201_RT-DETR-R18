"""Create one fixed COCO detection ground truth shared by r18 and comparison models."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset


def convert(data_yaml, split, output):
    data = check_det_dataset(str(data_yaml))
    if not data.get(split):
        raise ValueError(f'Dataset has no {split} split')
    if isinstance(data.get('val'), str) and data['val'].endswith('val2017.txt') and 'coco' in data['val']:
        raise ValueError('For standard COCO use its original annotations and category IDs, not this custom-dataset converter')
    dataset = YOLODataset(img_path=data[split], data=data, augment=False, rect=False, imgsz=640)
    images, annotations, seen = [], [], set()
    for label in dataset.labels:
        path = Path(label['im_file'])
        image_id = int(path.stem) if path.stem.isnumeric() else path.stem
        if image_id in seen:
            raise ValueError(f'Duplicate exported image ID {image_id!r}; use unique filenames before evaluating')
        seen.add(image_id)
        height, width = label['shape']
        images.append(dict(id=image_id, file_name=str(path), height=int(height), width=int(width)))
        for cls, (cx, cy, bw, bh) in zip(label['cls'].reshape(-1), label['bboxes']):
            box = [(float(cx) - float(bw) / 2) * width, (float(cy) - float(bh) / 2) * height,
                   float(bw) * width, float(bh) * height]
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=int(cls),
                                    bbox=box, area=box[2] * box[3], iscrowd=0))
    yaml_file = Path(data['yaml_file'])
    result = dict(info=dict(dataset_yaml=str(yaml_file.resolve()), split=split,
                            dataset_yaml_sha256=hashlib.sha256(yaml_file.read_bytes()).hexdigest(),
                            category_mapping='YOLO class index; zero-based; do not reorder names'),
                  images=images, annotations=annotations,
                  categories=[dict(id=int(i), name=name, supercategory='object') for i, name in data['names'].items()])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(output=str(output.resolve()), images=len(images), annotations=len(annotations),
                categories=len(result['categories']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.data, args.split, args.output), indent=2))
