"""CPU numerical smoke test, no training or AP evaluation. Run python -m tools.verify_phase1_outputs."""
import io
from pathlib import Path

import cv2
import onnxruntime as ort
import torch

from experiments_ch3.common_eval import verify_dataset_v2
from experiments_ch3.compare_val_thresholds import PHASE1
from tools.ch3_weight_remap import VARIANT_REGISTRY, load_remapped_r18_weights
from tools.verify_chapter3 import compare_onnx_output
from train_ch3 import Ch3RTDETRTrainer
from ultralytics.data.augment import LetterBox
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import yaml_load

ROOT = Path(__file__).resolve().parents[1]


def val_inputs():
    yaml = ROOT.parent / 'dataset/tomato_clean_v2/tomato_clean_v2.yaml'
    verify_dataset_v2(yaml.parent, yaml)
    data = yaml_load(str(yaml))
    assert data['val'] == 'images/val' and data['names'] == ['immature', 'half', 'ripe']
    transform = LetterBox((640, 640), auto=False, scaleFill=True)
    for light in ('自然光', '钠黄光', '人工光', '微弱光'):
        path = sorted((Path(data['path']) / data['val']).glob(light + '_*.png'))[0]
        bgr = transform(image=cv2.imread(str(path)))
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).contiguous().float().unsqueeze(0) / 255.
        assert x.shape == (1, 3, 640, 640)
        yield light, x


def main():
    torch.manual_seed(20261216)
    cv2.setNumThreads(1)
    inputs = list(val_inputs())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    print('VAL-only smoke test of untrained variants with COCO remap. Seed 20261216. '
          'One image per light, first sorted filename. No AP evaluation.')
    for name in PHASE1:
        model = RTDETRDetectionModel(str(VARIANT_REGISTRY[name].yaml_path), nc=3, verbose=False)
        trainer = object.__new__(Ch3RTDETRTrainer)
        trainer.ch3_variant = name
        trainer.ch3_training_overrides = {}
        trainer._apply_ch3_training_config(model)
        load_remapped_r18_weights(model, ROOT / 'weights/rtdetr-r18.pt', name, strict_verify=True, verbose=False)
        model.eval()
        model.fuse(verbose=False)
        model.model[-1].export = True
        with torch.no_grad(), io.BytesIO() as buf:
            torch.onnx.export(model, inputs[0][1], buf, opset_version=16, do_constant_folding=True,
                              input_names=['images'], output_names=['output0'])
            session = ort.InferenceSession(buf.getvalue(), options, providers=['CPUExecutionProvider'])
            for light, x in inputs:
                actual = torch.from_numpy(session.run(None, {'images': x.numpy()})[0])
                compare_onnx_output(name + ' ' + light, model(x), actual)
        del model, session
    print('Real val image numerical checks passed.')


if __name__ == '__main__':
    main()
