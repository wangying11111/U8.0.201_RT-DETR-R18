"""Train the frozen r18 baseline; dataset paths are always supplied explicitly."""
import argparse
from pathlib import Path

from ultralytics import RTDETR, __baseline__

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__baseline__)
    parser.add_argument('--data', required=True, help='Dataset YAML containing train/val and class names.')
    parser.add_argument('--model', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    parser.add_argument('--cfg', default=str(ROOT / 'configs/train-r18.yaml'))
    parser.add_argument('--resume', help='Explicit unfinished last.pt checkpoint path.')
    parser.add_argument('--device')
    for name in ('epochs', 'batch', 'imgsz', 'workers', 'seed'):
        parser.add_argument('--' + name, type=int)
    parser.add_argument('--project', default=str(ROOT / 'runs/train'))
    parser.add_argument('--name', default=__baseline__)
    args = vars(parser.parse_args())
    resume = args.pop('resume')
    weights = args.pop('model')
    if resume:
        checkpoint = str(Path(resume).resolve())
        model = RTDETR(checkpoint)
        args['resume'] = checkpoint
    else:
        model = RTDETR(weights)
    model.train(**{k: v for k, v in args.items() if v is not None})


if __name__ == '__main__':
    main()
