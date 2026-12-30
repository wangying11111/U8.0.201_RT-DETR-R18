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
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from tools.ch3_weight_remap import VARIANT_REGISTRY, load_remapped_r18_weights
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.utils.loss import compute_o2m_annealed_weight
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import LOGGER, RANK, colorstr, yaml_load
from ultralytics.utils.torch_utils import de_parallel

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
        ch3_training_overrides: dict | None = None,
    ):
        self.ch3_variant = ch3_variant
        self.ch3_pretrained = ch3_pretrained
        self.backbone_lr_mult = float(backbone_lr_mult)
        self.ch3_training_overrides = dict(ch3_training_overrides or {})
        self.remap_report = None
        if cfg is None:
            super().__init__(overrides=overrides, _callbacks=_callbacks)
        else:
            super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)
        self.add_callback('on_train_epoch_start', self._update_o2m_anneal_weight)
        self.add_callback('on_train_epoch_start', self._update_coms_anneal_weight)

    @staticmethod
    def _update_o2m_anneal_weight(trainer) -> None:
        model = de_parallel(trainer.model)
        if not getattr(model, 'ch3_o2m_anneal', False):
            return
        eff_w = compute_o2m_annealed_weight(
            trainer.epoch,
            trainer.epochs,
            getattr(model, 'ch3_o2m_weight_start', 0.5),
            getattr(model, 'ch3_o2m_weight_end', 0.0),
            getattr(model, 'ch3_o2m_anneal_ratio', 0.6),
        )
        model.ch3_o2m_weight = eff_w
        if hasattr(model, 'criterion'):
            model.criterion.o2m_loss_weight = eff_w
        model.model[-1].o2m_active = eff_w > 0.0
        if RANK in (-1, 0) and (trainer.epoch == 0 or eff_w == 0.0 or (trainer.epoch + 1) % 10 == 0):
            LOGGER.info(
                f'[O2M-Anneal] epoch={trainer.epoch + 1}/{trainer.epochs} '
                f'effective_weight={eff_w:.4f} active={model.model[-1].o2m_active}'
            )

    @staticmethod
    def _update_coms_anneal_weight(trainer) -> None:
        model = de_parallel(trainer.model)
        if not getattr(model, 'ch3_coms_anneal', False):
            return
        eff_w = compute_o2m_annealed_weight(
            trainer.epoch,
            trainer.epochs,
            getattr(model, 'ch3_coms_weight_start', 0.08),
            getattr(model, 'ch3_coms_weight_end', 0.02),
            getattr(model, 'ch3_coms_anneal_ratio', 0.25),
        )
        model.ch3_coms_weight = eff_w
        if hasattr(model, 'criterion'):
            model.criterion.coms_weight = eff_w
        if RANK in (-1, 0) and (trainer.epoch == 0 or (trainer.epoch + 1) % 10 == 0 or abs(eff_w - getattr(model, 'ch3_coms_weight_end', 0.02)) < 1e-9):
            LOGGER.info(
                f'[COMS-Anneal] epoch={trainer.epoch + 1}/{trainer.epochs} '
                f'effective_weight={eff_w:.4f} mode={getattr(model, "ch3_coms_mode", "v1")}'
            )

    def check_resume(self, overrides):
        path = self.args.resume
        if path and not Path(path).is_file():
            raise FileNotFoundError(path)
        super().check_resume(overrides)
        if self.resume:
            self.resume_path = Path(path).resolve()
            run = self.resume_path.parent.parent
            if run != Path(self.args.save_dir).resolve() or run.name != overrides['name']:
                raise ValueError('Resume must use the original run directory')
            if Path(self.args.data).resolve() != Path(overrides['data']).resolve():
                raise ValueError('Resume dataset changed')
            self.args.model = str(VARIANT_REGISTRY[self.ch3_variant].yaml_path)

    def setup_model(self):
        if not self.resume:
            return super().setup_model()
        # The generic inference loader prefers EMA. Adam moments belong to the raw model.
        ckpt = torch.load(self.resume_path, map_location='cpu', weights_only=False)
        if not ckpt.get('optimizer') or ckpt.get('ema') is None or ckpt['epoch'] < 0:
            raise ValueError('Resume needs an unstripped checkpoint with optimizer and EMA')
        provenance = json.loads((self.resume_path.parent.parent / 'weight_remap_report.json').read_text())
        if 'backbone_lr_mult' in provenance and self.backbone_lr_mult != provenance['backbone_lr_mult']:
            raise ValueError('Resume would change backbone LR multiplier')
        raw = ckpt['model'].float()
        self.model = self.get_model(cfg=raw.yaml, weights=raw, verbose=False)
        self.model.load_state_dict(raw.state_dict(), strict=True)
        if getattr(raw, 'ch3_loss_iou', None) == 'wiou_v3' and hasattr(raw, 'criterion'):
            self.model.nc = raw.nc
            self.model.criterion = self.model.init_criterion()
            self.model.criterion.wiou_v3.iou_mean.fill_(getattr(
                raw, 'ch3_wiou_mean', float(raw.criterion.wiou_v3.iou_mean)))
        return ckpt

    def resume_training(self, ckpt):
        super().resume_training(ckpt)
        if not self.resume:
            return
        with self.csv.open() as f:
            rows = list(csv.reader(f))
        if [int(r[0]) for r in rows[1:]] != list(range(1, self.start_epoch + 1)):
            raise ValueError('CSV and checkpoint epochs disagree')
        best = torch.load(self.best, map_location='cpu', weights_only=False)
        if best['best_fitness'] != self.best_fitness or best['epoch'] > ckpt['epoch']:
            raise ValueError('Inconsistent best checkpoint')
        self.stopper.best_epoch = best['epoch'] + 1
        self.stopper.best_fitness = self.best_fitness
        self.stopper.possible_stop = self.start_epoch - self.stopper.best_epoch >= self.stopper.patience - 1
        record = dict(variant=self.ch3_variant, completed=self.start_epoch, next_epoch=self.start_epoch + 1,
                      best_epoch=self.stopper.best_epoch, best_fitness=self.best_fitness, ema_updates=ckpt['updates'],
                      optimizer_states=len(ckpt['optimizer']['state']), lr=self.optimizer.param_groups[0]['lr'],
                      restored='raw weights, Adam moments, EMA, LR, early stopping',
                      limitation='RNG, sampler state and partial accumulated gradients unavailable')
        with (self.save_dir / 'resume_history.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        LOGGER.info(f'[Resume] {record}')

    def _apply_ch3_training_config(self, model) -> dict:
        spec = VARIANT_REGISTRY[self.ch3_variant]
        o2m_nq = int(self.ch3_training_overrides.get('o2m_num_queries', spec.o2m_num_queries))
        o2m_k = int(self.ch3_training_overrides.get('o2m_k', spec.o2m_k))
        o2m_w = float(self.ch3_training_overrides.get('o2m_loss_weight', spec.o2m_loss_weight))
        o2m_anneal = bool(self.ch3_training_overrides.get('o2m_anneal', spec.o2m_anneal))
        o2m_w_end = float(self.ch3_training_overrides.get('o2m_weight_end', spec.o2m_weight_end))
        o2m_ratio = float(self.ch3_training_overrides.get('o2m_anneal_ratio', spec.o2m_anneal_ratio))
        o2m_align_bias = bool(self.ch3_training_overrides.get('o2m_align_bias', spec.o2m_align_bias))
        loss_cls = str(self.ch3_training_overrides.get('loss_cls', spec.loss_cls))
        loss_iou = str(self.ch3_training_overrides.get('loss_iou', spec.loss_iou))
        inner_ratio = float(self.ch3_training_overrides.get('inner_ratio', spec.inner_ratio))
        coms_w = float(self.ch3_training_overrides.get('coms_weight', spec.coms_weight))
        coms_mode = str(self.ch3_training_overrides.get('coms_mode', spec.coms_mode))
        coms_anneal = bool(self.ch3_training_overrides.get('coms_anneal', spec.coms_anneal))
        coms_w_end = float(self.ch3_training_overrides.get('coms_weight_end', spec.coms_weight_end))
        coms_ratio = float(self.ch3_training_overrides.get('coms_anneal_ratio', spec.coms_anneal_ratio))
        fr_crr_mode = str(self.ch3_training_overrides.get('fr_crr_mode', spec.fr_crr_mode))
        fr_crr_dim = int(self.ch3_training_overrides.get('fr_crr_dim', spec.fr_crr_dim))
        fr_crr_drop = float(self.ch3_training_overrides.get('fr_crr_dropout', spec.fr_crr_dropout))

        if o2m_nq < 0 or (o2m_nq and (o2m_k < 2 or o2m_w <= 0)) or inner_ratio <= 0 or coms_w < 0:
            raise ValueError('Invalid O2M, Inner-MPDIoU, or COMS parameters')
        if coms_mode not in ('v1', 'v2'):
            raise ValueError(f'Invalid COMS mode: {coms_mode}')
        if coms_anneal and (coms_w_end < 0 or coms_w_end > coms_w or not (0.0 < coms_ratio <= 1.0)):
            raise ValueError('Invalid COMS annealing parameters')
        if fr_crr_mode not in ('off', 'center_ring', 'avg') or fr_crr_dim <= 0 or not (0.0 <= fr_crr_drop < 1.0):
            raise ValueError('Invalid FR-CRR parameters')
        if o2m_anneal and (o2m_w_end < 0 or o2m_w_end > o2m_w or not (0.0 < o2m_ratio <= 1.0)):
            raise ValueError('Invalid O2M annealing parameters')
        model.model[-1].configure_o2m(o2m_nq, shared=spec.o2m_shared, align_bias=o2m_align_bias)
        model.model[-1].o2m_active = True
        model.model[-1].configure_coms(coms_w > 0.0, mode=coms_mode)
        model.model[-1].configure_fr_crr(mode=fr_crr_mode, bottleneck_dim=fr_crr_dim, dropout=fr_crr_drop)
        model.ch3_variant = self.ch3_variant
        model.ch3_o2m_k = o2m_k
        model.ch3_o2m_scale_aware = spec.o2m_scale_aware
        model.ch3_o2m_weight = o2m_w
        model.ch3_o2m_weight_start = o2m_w
        model.ch3_o2m_weight_end = o2m_w_end
        model.ch3_o2m_anneal = o2m_anneal
        model.ch3_o2m_anneal_ratio = o2m_ratio
        model.ch3_o2m_align_bias = o2m_align_bias
        model.ch3_loss_cls = loss_cls
        model.ch3_loss_iou = loss_iou
        model.ch3_inner_ratio = inner_ratio
        model.ch3_coms_weight = coms_w
        model.ch3_coms_mode = coms_mode
        model.ch3_coms_anneal = coms_anneal
        model.ch3_coms_weight_start = coms_w
        model.ch3_coms_weight_end = coms_w_end
        model.ch3_coms_anneal_ratio = coms_ratio
        model.ch3_fr_crr_mode = fr_crr_mode
        model.ch3_fr_crr_dim = fr_crr_dim
        model.ch3_fr_crr_dropout = fr_crr_drop
        for field in ('ordinal_mode', 'ordinal_margin', 'ordinal_weight'):
            value = getattr(spec, field)
            if self.ch3_training_overrides.get(field, value) != value:
                raise ValueError(f'Resume changed {field}')
            setattr(model, 'ch3_' + field, value)
        if hasattr(model, 'criterion'):
            delattr(model, 'criterion')

        cfg_summary = {
            'o2m_num_queries': o2m_nq,
            'o2m_shared': spec.o2m_shared,
            'o2m_k': o2m_k,
            'o2m_scale_aware': spec.o2m_scale_aware,
            'o2m_loss_weight': o2m_w,
            'o2m_anneal': o2m_anneal,
            'o2m_weight_end': o2m_w_end,
            'o2m_anneal_ratio': o2m_ratio,
            'o2m_align_bias': o2m_align_bias,
            'loss_cls': loss_cls,
            'loss_iou': loss_iou,
            'inner_ratio': inner_ratio,
            'ordinal_mode': spec.ordinal_mode,
            'ordinal_weight': spec.ordinal_weight,
            'ordinal_margin': spec.ordinal_margin,
            'coms_weight': coms_w,
            'coms_mode': coms_mode,
            'coms_anneal': coms_anneal,
            'coms_weight_end': coms_w_end,
            'coms_anneal_ratio': coms_ratio,
            'fr_crr_mode': fr_crr_mode,
            'fr_crr_dim': fr_crr_dim,
            'fr_crr_dropout': fr_crr_drop,
        }
        model.ch3_training_config = cfg_summary
        if RANK in (-1, 0):
            LOGGER.info(f"[Ch3Config:{self.ch3_variant}] {json.dumps(cfg_summary, ensure_ascii=False)}")
        return cfg_summary

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RTDETRDetectionModel(cfg, nc=self.data['nc'], verbose=verbose and RANK == -1)
        if weights is not None and self.resume:
            if getattr(weights, 'ch3_variant', self.ch3_variant) != self.ch3_variant:
                raise ValueError('Resume checkpoint belongs to a different Chapter 3 variant')
            saved = getattr(weights, 'ch3_training_config', None)
            if saved is not None:
                if any(saved[k] != v for k, v in self.ch3_training_overrides.items()):
                    raise ValueError('Resume would change the saved supervision configuration')
                self.ch3_training_overrides = dict(saved)
        ch3_cfg = self._apply_ch3_training_config(model)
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
            self.remap_report['backbone_lr_mult'] = self.backbone_lr_mult
            self.remap_report['ch3_training_config'] = ch3_cfg
            if RANK in (-1, 0):
                self.save_dir.mkdir(parents=True, exist_ok=True)
                (self.save_dir / 'weight_remap_report.json').write_text(
                    json.dumps(self.remap_report, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8',
                )
        return model

    def save_model(self):
        raw = de_parallel(self.model)
        if getattr(raw, 'ch3_loss_iou', None) == 'wiou_v3':
            raw.ch3_wiou_mean = float(raw.criterion.wiou_v3.iou_mean)
        super().save_model()

    def validate(self):
        raw = de_parallel(self.model)
        if getattr(raw, 'ch3_loss_iou', None) == 'wiou_v3':
            ema = self.ema.ema
            if not hasattr(ema, 'criterion'):
                ema.criterion = ema.init_criterion().eval()
            ema.criterion.wiou_v3.iou_mean.copy_(raw.criterion.wiou_v3.iou_mean)
        return super().validate()

    def get_validator(self):
        validator = super().get_validator()
        if self.model.ch3_loss_iou == 'inner_mpdiou':
            self.loss_names = 'inner_mpdiou_loss', 'cls_loss', 'l1_loss'
        elif self.model.ch3_loss_iou == 'wiou_v3':
            self.loss_names = 'wiou_v3_loss', 'cls_loss', 'l1_loss'
        return validator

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
    parser.add_argument('--o2m-queries', type=int, default=None)
    parser.add_argument('--o2m-k', type=int, default=None)
    parser.add_argument('--o2m-weight', type=float, default=None)
    parser.add_argument('--o2m-anneal-ratio', type=float, default=None)
    parser.add_argument('--loss-cls', choices=('vfl', 'mal'), default=None)
    parser.add_argument('--loss-iou', choices=('giou', 'inner_mpdiou', 'wiou_v3'), default=None)
    parser.add_argument('--inner-ratio', type=float, default=None)
    parser.add_argument('--coms-weight', type=float, default=None)
    parser.add_argument('--coms-mode', choices=('v1', 'v2'), default=None)
    parser.add_argument('--coms-weight-end', type=float, default=None)
    parser.add_argument('--coms-anneal-ratio', type=float, default=None)
    parser.add_argument('--fr-crr-mode', choices=('off', 'center_ring', 'avg'), default=None)
    parser.add_argument('--fr-crr-dim', type=int, default=None)
    parser.add_argument('--fr-crr-dropout', type=float, default=None)
    for key in ('epochs', 'patience', 'batch', 'imgsz', 'workers', 'seed'):
        parser.add_argument('--' + key, type=int)
    parser.add_argument('--project', default=str(ROOT / 'runs_ch3'))
    parser.add_argument('--name', required=True)
    parser.add_argument('--letterbox', action='store_true')
    args = parser.parse_args()
    import ultralytics.models.rtdetr.val as geometry
    geometry.LETTERBOX = args.letterbox

    overrides = yaml_load(str(Path(args.cfg).resolve()))
    overrides['data'] = str(Path(args.data).resolve())
    overrides['device'] = args.device
    overrides['project'] = str(Path(args.project).resolve())
    overrides['name'] = args.name
    overrides['mode'] = 'train'
    overrides['task'] = 'detect'
    # Storage policy: retain best.pt and last.pt only; leave frozen recipe files unchanged.
    overrides['save_period'] = -1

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

    ch3_overrides = {}
    if args.o2m_queries is not None:
        ch3_overrides['o2m_num_queries'] = args.o2m_queries
    if args.o2m_k is not None:
        ch3_overrides['o2m_k'] = args.o2m_k
    if args.o2m_weight is not None:
        ch3_overrides['o2m_loss_weight'] = args.o2m_weight
    if args.o2m_anneal_ratio is not None:
        ch3_overrides['o2m_anneal_ratio'] = args.o2m_anneal_ratio
    if args.loss_cls is not None:
        ch3_overrides['loss_cls'] = args.loss_cls
    if args.loss_iou is not None:
        ch3_overrides['loss_iou'] = args.loss_iou
    if args.inner_ratio is not None:
        ch3_overrides['inner_ratio'] = args.inner_ratio
    if args.coms_weight is not None:
        ch3_overrides['coms_weight'] = args.coms_weight
    if args.coms_mode is not None:
        ch3_overrides['coms_mode'] = args.coms_mode
    if args.coms_weight_end is not None:
        ch3_overrides['coms_weight_end'] = args.coms_weight_end
    if args.coms_anneal_ratio is not None:
        ch3_overrides['coms_anneal_ratio'] = args.coms_anneal_ratio
    if args.fr_crr_mode is not None:
        ch3_overrides['fr_crr_mode'] = args.fr_crr_mode
    if args.fr_crr_dim is not None:
        ch3_overrides['fr_crr_dim'] = args.fr_crr_dim
    if args.fr_crr_dropout is not None:
        ch3_overrides['fr_crr_dropout'] = args.fr_crr_dropout

    trainer = Ch3RTDETRTrainer(
        overrides=overrides,
        ch3_variant=args.variant,
        ch3_pretrained=pretrained,
        backbone_lr_mult=args.backbone_lr_mult,
        ch3_training_overrides=ch3_overrides,
    )
    trainer.train()


if __name__ == '__main__':
    main()
