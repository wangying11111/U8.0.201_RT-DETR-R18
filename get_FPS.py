"""Measure fused model-forward latency; preprocessing and postprocessing are excluded."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from ultralytics import RTDETR, __baseline__
from ultralytics.utils.torch_utils import select_device

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__baseline__ + ' forward-only benchmark')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--half', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.batch < 1 or args.iterations < 1 or args.warmup < 0:
        parser.error('batch/iterations must be positive and warmup must be nonnegative')
    device = select_device(args.device, verbose=False)
    if args.half and device.type == 'cpu':
        parser.error('FP16 benchmarking requires a CUDA device')
    model = copy.deepcopy(RTDETR(args.weights).model).float().to(device).eval()
    parameters = sum(p.numel() for p in model.parameters())
    model.fuse(verbose=False)
    sample = torch.rand(args.batch, 3, args.imgsz, args.imgsz, device=device)
    if args.half:
        model.half()
        sample = sample.half()
    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    times = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(sample)
        synchronize()
        for _ in range(args.iterations):
            synchronize()
            start = time.perf_counter()
            output = model(sample)[0]
            synchronize()
            times.append(time.perf_counter() - start)
        if not output.isfinite().all():
            raise RuntimeError('Model produced non-finite predictions')
    report = dict(baseline=__baseline__, weights=str(Path(args.weights).resolve()), torch=torch.__version__,
                  device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  precision='FP16' if args.half else 'FP32', input_shape=list(sample.shape),
                  parameters_unfused=parameters, warmup=args.warmup, iterations=args.iterations,
                  timing_scope='fused_model_forward_only', latency_batch_ms=float(np.mean(times) * 1000),
                  latency_per_image_ms=float(np.mean(times) * 1000 / args.batch),
                  p50_batch_ms=float(np.percentile(times, 50) * 1000),
                  p95_batch_ms=float(np.percentile(times, 95) * 1000),
                  throughput_images_per_second=float(args.batch / np.mean(times)))
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(result, encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
