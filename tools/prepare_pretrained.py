"""Normalize the provided r18 checkpoint to the official nc-row denoising embedding."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics import RTDETR, __baseline__, __version__
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    torch.set_num_threads(2)
    source_model = RTDETR(str(source)).model.float().cpu().eval()
    head = source_model.model[-1]
    weight = head.denoising_class_embed.weight
    if weight.shape[0] != head.nc + 1:
        raise ValueError(f'Expected the provided nc+1-row checkpoint, got {tuple(weight.shape)} for nc={head.nc}')
    torch.manual_seed(7)
    image = torch.rand(1, 3, 160, 160)
    with torch.inference_mode():
        reference_prediction = source_model(image)[0]
    # Valid labels and noisy labels only address rows [0, nc). The last row is unused.
    head.denoising_class_embed = torch.nn.Embedding.from_pretrained(weight[:head.nc].detach().clone(), freeze=False)
    cfg = ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml'
    model = RTDETRDetectionModel(str(cfg), nc=head.nc, verbose=False).float().cpu().eval()
    model.nc = head.nc
    model.names = dict(source_model.names)
    model.task = 'detect'
    model.args = {**DEFAULT_CFG_DICT, 'task': 'detect', 'model': str(output), 'imgsz': 640}
    expected, actual = model.state_dict(), source_model.state_dict()
    if expected.keys() != actual.keys() or any(expected[k].shape != actual[k].shape for k in expected):
        raise ValueError('Source architecture differs from the frozen r18 definition')
    model.load_state_dict(actual, strict=True)
    used = {k: torch.equal(v, actual[k]) for k, v in model.state_dict().items()}
    if not all(used.values()):
        raise AssertionError('Pretrained parameters were not copied exactly')
    with torch.inference_mode():
        error = (reference_prediction - model(image)[0]).abs().max().item()
    if error > 1e-6:
        raise AssertionError(f'Checkpoint normalization changed predictions: {error}')
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    provenance = dict(baseline=__baseline__, source=str(source), source_sha256=digest.hexdigest(),
                      operation='drop_unused_last_denoising_embedding_row', original_rows=int(weight.shape[0]),
                      normalized_rows=head.nc, copied_state_items=len(used), prediction_max_abs_error=error,
                      parameters=sum(p.numel() for p in model.parameters()))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model, ema=None, optimizer=None, epoch=-1, train_args=model.args,
                    version=__version__, baseline=__baseline__, pretrained_provenance=provenance), output)
    provenance['output_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')
    return provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2, ensure_ascii=False))
