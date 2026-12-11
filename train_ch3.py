"""Train any Chapter 3 RT-DETR-R18 variant with strict semantic layer-index weight remapping.

Solves the Ultralytics 8.0.201 pitfall where `RTDETR(yaml).train()` discards manually loaded weights
because `Model.train()` re-instantiates the network via `trainer.get_model(weights=None, cfg=...)`.
Here, `Ch3RTDETRTrainer.get_model()` constructs the target architecture directly and applies
`load_remapped_r18_weights(..., strict_verify=True)`, failing immediately if a single compatible
pretrained tensor is missed.

Usage:
    python -u train_ch3.py \
        --variant adcff_iasffm \
        --data /home/esir/ssd_2t/wy/u_RTdetr_v18/dataset/tomato_clean_v2/tomato_clean_v2.yaml \
        --cfg configs/train-r18-v2-e150-p40.yaml \
        --device 0 --seed 0 --project runs_ch3 --name adcff_iasffm_seed0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch.nn as nn
import torch.optim as optim

from tools.ch3_weight_remap import VARIANT_REGISTRY, load_remapped_r18_weights
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import LOGGER, RANK, colorstr, yaml_load

ROOT = Path(__file__).resolve().parent


class Ch3RTDETRTrainer(RTDETRTrainer):
    """RTDETRTrainer with strict semantic layer-index weight remapping and optional backbone LR scaling."""

    def __init__(
        self,
        cfg=None,
        overrides=None,
        _callbacks=None,
        ch3_variant: str = 'baseline',
        ch3_pretrained: str | None = None,
        backbone_lr_mult: float = 1.0,
    ):
        self.ch3_variant = ch3_variant
        self.ch3_pretrained = ch3_pretrained
        self.backbone_lr_mult = float(backbone_lr_mult)
        self.remap_report = None
        if cfg is None:
            super().__init__(overrides=overrides, _callbacks=_callbacks)
        else:
            super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RTDETRDetectionModel(cfg, nc=self.data['nc'], verbose=verbose and RANK == -1)
        if weights is not None:
            # Resume path or direct .pt checkpoint path
            model.load(weights)
        elif self.ch3_pretrained:
            self.remap_report = load_remapped_r18_weights(
                target_model=model,
                source=self.ch3_pretrained,
                variant_name=self.ch3_variant,
                strict_verify=True,
                verbose=(RANK in (-1, 0)),
            )
            if RANK in (-1, 0):
                self.save_dir.mkdir(parents=True, exist_ok=True)
                (self.save_dir / 'weight_remap_report.json').write_text(
                    json.dumps(self.remap_report, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8',
                )
        return model

    def build_optimizer(self, model, name='auto', lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        if abs(self.backbone_lr_mult - 1.0) < 1e-12:
            return super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)

        bn = tuple(v for k, v in nn.__dict__.items() if 'Norm' in k)
        backbone_prefixes = tuple(f'model.{i}.' for i in range(8))
        bb_bias, bb_norm, bb_decay = [], [], []
        hd_bias, hd_norm, hd_decay = [], [], []

        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                if not param.requires_grad:
                    continue
                fullname = f'{module_name}.{param_name}' if module_name else param_name
                is_bb = fullname.startswith(backbone_prefixes)
                if 'bias' in fullname:
                    (bb_bias if is_bb else hd_bias).append(param)
                elif isinstance(module, bn):
                    (bb_norm if is_bb else hd_norm).append(param)
                else:
                    (bb_decay if is_bb else hd_decay).append(param)

        bb_lr = lr * self.backbone_lr_mult
        param_groups = [
            {'params': hd_bias, 'lr': lr, 'weight_decay': 0.0},
            {'params': hd_decay, 'lr': lr, 'weight_decay': decay},
            {'params': hd_norm, 'lr': lr, 'weight_decay': 0.0},
            {'params': bb_bias, 'lr': bb_lr, 'weight_decay': 0.0},
            {'params': bb_decay, 'lr': bb_lr, 'weight_decay': decay},
            {'params': bb_norm, 'lr': bb_lr, 'weight_decay': 0.0},
        ]
        param_groups = [g for g in param_groups if g['params']]

        if name in ('Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam'):
            optimizer = getattr(optim, name, optim.Adam)(param_groups, lr=lr, betas=(momentum, 0.999))
        elif name == 'SGD':
            optimizer = optim.SGD(param_groups, lr=lr, momentum=momentum, nesterov=True)
        else:
            raise NotImplementedError(f'Unsupported optimizer for differential backbone LR: {name}')

        LOGGER.info(
            f"{colorstr('optimizer:')} {type(optimizer).__name__}(head_lr={lr}, backbone_lr={bb_lr}, "
            f'decay={decay}) | head groups=({len(hd_norm)}/{len(hd_decay)}/{len(hd_bias)}), '
            f'backbone groups=({len(bb_norm)}/{len(bb_decay)}/{len(bb_bias)})'
        )
        return optimizer


def main() -> None:
    parser = argparse.ArgumentParser(description='Train Chapter 3 RT-DETR-R18 variant with exact weight remapping.')
    parser.add_argument('--variant', required=True, choices=sorted(VARIANT_REGISTRY))
    parser.add_argument('--data', required=True, help='Dataset YAML (tomato_clean_v2.yaml)')
    parser.add_argument('--cfg', default=str(ROOT / 'configs/train-r18-v2-e150-p40.yaml'))
    parser.add_argument('--weights', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    parser.add_argument('--resume', help='Unfinished last.pt path to resume')
    parser.add_argument('--device', default='0')
    parser.add_argument('--backbone-lr-mult', type=float, default=1.0)
    for key in ('epochs', 'patience', 'batch', 'imgsz', 'workers', 'seed'):
        parser.add_argument('--' + key, type=int)
    parser.add_argument('--project', default=str(ROOT / 'runs_ch3'))
    parser.add_argument('--name', required=True)
    args = parser.parse_args()

    overrides = yaml_load(str(Path(args.cfg).resolve()))
    overrides['data'] = str(Path(args.data).resolve())
    overrides['device'] = args.device
    overrides['project'] = str(Path(args.project).resolve())
    overrides['name'] = args.name
    overrides['mode'] = 'train'
    overrides['task'] = 'detect'

    for key in ('epochs', 'patience', 'batch', 'imgsz', 'workers', 'seed'):
        val = getattr(args, key)
        if val is not None:
            overrides[key] = val

    if args.resume:
        ckpt_path = str(Path(args.resume).resolve())
        overrides['model'] = ckpt_path
        overrides['resume'] = ckpt_path
        pretrained = None
    else:
        spec = VARIANT_REGISTRY[args.variant]
        overrides['model'] = str(spec.yaml_path.resolve())
        overrides['resume'] = False
        pretrained = str(Path(args.weights).resolve())

    trainer = Ch3RTDETRTrainer(
        overrides=overrides,
        ch3_variant=args.variant,
        ch3_pretrained=pretrained,
        backbone_lr_mult=args.backbone_lr_mult,
    )
    trainer.train()


if __name__ == '__main__':
    main()
