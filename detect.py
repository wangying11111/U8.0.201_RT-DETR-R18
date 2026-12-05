"""Predict with a trained r18 checkpoint."""
import argparse
from pathlib import Path

from ultralytics import RTDETR, __baseline__

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__baseline__ + ' prediction')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--device')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--project', default=str(ROOT / 'runs/predict'))
    parser.add_argument('--name', default=__baseline__)
    args = vars(parser.parse_args())
    model = RTDETR(args.pop('weights'))
    model.predict(**{k: v for k, v in args.items() if v is not None}, save=True)


if __name__ == '__main__':
    main()
