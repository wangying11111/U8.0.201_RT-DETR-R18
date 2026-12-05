"""Export a fixed-resolution r18 checkpoint through the official 8.0.201 exporter."""
import argparse

from ultralytics import RTDETR, __baseline__


def main():
    parser = argparse.ArgumentParser(description=__baseline__ + ' static export')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--format', choices=('onnx', 'torchscript', 'engine'), default='onnx')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--device')
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--simplify', action='store_true')
    parser.add_argument('--half', action='store_true')
    args = vars(parser.parse_args())
    model = RTDETR(args.pop('weights'))
    model.export(**args, dynamic=False)


if __name__ == '__main__':
    main()
