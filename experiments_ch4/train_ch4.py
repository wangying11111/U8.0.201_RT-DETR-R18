"""Chapter 4 unified fine-tuning & distillation trainer for structurally pruned RT-DETR-R18 models.

Key design guarantees (zero modifications to `ultralytics/`):
  1. Direct deserialization of variable-channel pruned nn.Module (NEVER rebuilds from YAML).
  2. Preserves all Chapter 3 training attributes & heads (ch3_loss_cls, ch3_loss_iou, O2M-T, COMS, FR-CRR),
     while keeping Teacher strictly in eval() (zero COMS / O2M / DN execution, frozen weights & BN stats).
  3. Teacher model is owned strictly by Trainer (NEVER registered as child of student model);
     hooks attach at `on_train_epoch_start` and detach at `on_train_epoch_end` (before EMA/val/save).
  4. Sampled shared-parameter gradient-ratio telemetry (T1) written to `kd_losses.csv`:
     epoch, iteration, det_loss, kd_feat, kd_resp, weighted_kd_feat, weighted_kd_resp,
     grad_norm_det, grad_norm_feat, grad_norm_resp, grad_ratio_feat, grad_ratio_resp,
     rms_teacher, rms_student, peak_memory_gb.
  5. Saves best.pt & last.pt strictly in FP32 (NEVER .half()) both during save_model() and final_eval(),
     eliminating RT-DETR FP16 serialization precision collapse.
  6. Strictly follows AGENTS.md: save_period=-1 (only best.pt & last.pt), val-only evaluation, test sealed.

Usage:
    python -u -m experiments_ch4.train_ch4 \
        --student runs_ch4/pruned_30_taylor.pt \
        --teacher path/to/ch3_final_best.pt \
        --distill-mode feat_d2 \
        --data /home/esir/ssd_2t/wy/u_RTdetr_v18/dataset/tomato_clean_v2/tomato_clean_v2.yaml \
        --cfg configs/train-r18-v2-e150-p40.yaml \
        --device 0 --seed 0 --project runs_ch4 --name prune30_taylor_feat_d2_seed0
"""
from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from experiments_ch4.distill import Ch4DistillEngine, DistillConfig
from experiments_ch4.pruner import load_source_model_fp32, strip_train_aux, strict_fp32
from ultralytics import __version__
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.utils import LOGGER, RANK, yaml_load
from ultralytics.utils.torch_utils import de_parallel

ROOT = Path(__file__).resolve().parents[1]

KD_CSV_COLUMNS = [
    'epoch',
    'iteration',
    'det_loss',
    'kd_feat',
    'kd_resp',
    'weighted_kd_feat',
    'weighted_kd_resp',
    'grad_norm_det',
    'grad_norm_feat',
    'grad_norm_resp',
    'grad_ratio_feat',
    'grad_ratio_resp',
    'rms_teacher',
    'rms_student',
    'peak_memory_gb',
]


def _peak_memory_gb(device: torch.device) -> float:
    if device.type == 'cuda' and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / 1e9, 4)
    return 0.0


def strip_optimizer_fp32(f: Path) -> None:
    """Strip optimizer state while keeping model & EMA strictly in FP32 (never .half())."""
    ckpt, _ = torch_safe_load(str(f))
    if ckpt.get('ema'):
        ckpt['model'] = ckpt['ema']
    for k in ('optimizer', 'best_fitness', 'ema', 'updates'):
        ckpt[k] = None
    ckpt['epoch'] = -1
    ckpt['model'] = ckpt['model'].float()
    for p in ckpt['model'].parameters():
        p.requires_grad_(False)
    torch.save(ckpt, f)


class Ch4PrunedRTDETRTrainer(RTDETRTrainer):
    """RTDETRTrainer for variable-channel pruned models with zero-invasion KD, T1 grad probing & FP32 checkpoints."""

    def __init__(
        self,
        cfg=None,
        overrides=None,
        _callbacks=None,
        student_pt: Optional[str] = None,
        teacher_pt: Optional[str] = None,
        distill_cfg: Optional[DistillConfig] = None,
        grad_clip: float = 10.0,
        disable_student_coms: bool = True,
        disable_student_o2m: bool = True,
    ) -> None:
        self.student_pt = str(student_pt) if student_pt else None
        self.teacher_pt = str(teacher_pt) if teacher_pt else None
        self.distill_cfg = distill_cfg or DistillConfig(mode='none')
        self.grad_clip = float(grad_clip)
        self.disable_student_coms = bool(disable_student_coms)
        self.disable_student_o2m = bool(disable_student_o2m)
        self.kd_engine: Optional[Ch4DistillEngine] = None
        self._global_iter: int = 0

        if cfg is None:
            super().__init__(overrides=overrides, _callbacks=_callbacks)
        else:
            super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

        self.add_callback('on_train_epoch_start', self._ch4_on_epoch_start)
        self.add_callback('on_train_batch_end', self._ch4_on_batch_end)
        self.add_callback('on_train_epoch_end', self._ch4_on_epoch_end)
        self.add_callback('teardown', self._ch4_on_teardown)

    def setup_model(self):
        """Load pruned nn.Module directly without rebuilding architecture from YAML."""
        if isinstance(self.model, nn.Module):
            return None
        pt_path = self.student_pt or str(self.model)
        if not pt_path.endswith('.pt'):
            raise ValueError(f'Ch4PrunedRTDETRTrainer requires a pruned .pt checkpoint, got: {pt_path}')
        ckpt, _ = torch_safe_load(pt_path)
        loaded = (ckpt.get('ema') or ckpt['model']).float()
        if loaded.is_fused():
            raise RuntimeError(f'Cannot train fused checkpoint: {pt_path}')
        self.model = self.get_model(cfg=None, weights=loaded, verbose=RANK == -1)
        return ckpt if self.args.resume else None

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Return deepcopy of the variable-channel pruned model in FP32, preserving Ch3 attrs."""
        if not isinstance(weights, nn.Module):
            raise TypeError(f'Expected loaded pruned nn.Module in weights, got {type(weights)}')
        strict_fp32()
        model = deepcopy(weights).float()
        if self.disable_student_coms and self.disable_student_o2m:
            strip_train_aux(model)
        if not hasattr(model, 'nc'):
            model.nc = int(model.model[-1].nc)
        if self.disable_student_coms:
            model.ch3_coms_weight = 0.0
        if self.disable_student_o2m:
            model.ch3_o2m_weight = 0.0
            if hasattr(model.model[-1], 'o2m_active'):
                model.model[-1].o2m_active = False
        if hasattr(model, 'criterion'):
            delattr(model, 'criterion')
        for p in model.parameters():
            p.requires_grad_(True)
        if verbose and RANK in (-1, 0):
            n_params = sum(p.numel() for p in model.parameters())
            LOGGER.info(f'[Ch4] Loaded pruned FP32 model directly ({n_params:,} params, no YAML rebuild).')
        return model

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        if self.device.type == 'cuda' and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        # Initialize frozen teacher AFTER EMA & optimizer creation so teacher is 100% isolated
        if self.distill_cfg.mode != 'none':
            if not self.teacher_pt:
                raise ValueError(f'--teacher is required when --distill-mode={self.distill_cfg.mode}')
            teacher_model, _ = load_source_model_fp32(Path(self.teacher_pt))
            self.kd_engine = Ch4DistillEngine(teacher=teacher_model, config=self.distill_cfg, device=self.device)
            if RANK in (-1, 0):
                LOGGER.info(
                    f'[Ch4-KD] Mode={self.distill_cfg.mode}, feat_w={self.distill_cfg.feat_weight}, '
                    f'resp_w={self.distill_cfg.resp_weight}, topk_k={self.distill_cfg.topk_k}, '
                    f'rms_floor={self.distill_cfg.rms_floor}, probe_int={self.distill_cfg.grad_probe_interval}, '
                    f'grad_clip={self.grad_clip}'
                )
        if RANK in (-1, 0):
            self.save_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                'student_pt': self.student_pt,
                'teacher_pt': self.teacher_pt,
                'distill_cfg': self.distill_cfg.__dict__,
                'grad_clip': self.grad_clip,
                'disable_student_coms': self.disable_student_coms,
                'disable_student_o2m': self.disable_student_o2m,
                'save_period': self.args.save_period,
            }
            (self.save_dir / 'ch4_run_config.json').write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
            )

    def _append_kd_csv_row(self, row: dict) -> None:
        if RANK not in (-1, 0):
            return
        kd_csv = self.save_dir / 'kd_losses.csv'
        write_hdr = not kd_csv.exists()
        with kd_csv.open('a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(KD_CSV_COLUMNS)
            w.writerow([row.get(col, '') for col in KD_CSV_COLUMNS])

    def _ch4_on_epoch_start(self, _trainer) -> None:
        if self.kd_engine is not None:
            progress = self.epoch / max(self.epochs - 1, 1)
            self.kd_engine.set_epoch_progress(progress)
            self.kd_engine.attach(de_parallel(self.model))

    def _ch4_on_batch_end(self, _trainer) -> None:
        if not torch.isfinite(self.loss):
            raise FloatingPointError('Non-finite training loss')
        self._global_iter += 1
        if self.kd_engine is not None and self.kd_engine.last_probe_stats is not None:
            st = self.kd_engine.last_probe_stats
            self._append_kd_csv_row({
                'epoch': self.epoch + 1,
                'iteration': self._global_iter,
                'det_loss': round(st.get('det_loss', 0.0), 6),
                'kd_feat': round(st.get('kd_feat', 0.0), 6),
                'kd_resp': round(st.get('kd_resp', 0.0), 6),
                'weighted_kd_feat': round(st.get('weighted_kd_feat', 0.0), 6),
                'weighted_kd_resp': round(st.get('weighted_kd_resp', 0.0), 6),
                'grad_norm_det': round(st.get('grad_norm_det', 0.0), 6),
                'grad_norm_feat': round(st.get('grad_norm_feat', 0.0), 6),
                'grad_norm_resp': round(st.get('grad_norm_resp', 0.0), 6),
                'grad_ratio_feat': round(st.get('grad_ratio_feat', 0.0), 6),
                'grad_ratio_resp': round(st.get('grad_ratio_resp', 0.0), 6),
                'rms_teacher': round(st.get('rms_teacher', 0.0), 6),
                'rms_student': round(st.get('rms_student', 0.0), 6),
                'peak_memory_gb': _peak_memory_gb(self.device),
            })
            self.kd_engine.last_probe_stats = None

    def _ch4_on_epoch_end(self, _trainer) -> None:
        if self.kd_engine is not None:
            self.kd_engine.detach()
            st = self.kd_engine.last_stats
            self._append_kd_csv_row({
                'epoch': self.epoch + 1,
                'iteration': self._global_iter,
                'det_loss': round(st.get('det_loss', 0.0), 6),
                'kd_feat': round(st.get('kd_feat', 0.0), 6),
                'kd_resp': round(st.get('kd_resp', 0.0), 6),
                'weighted_kd_feat': round(st.get('weighted_kd_feat', 0.0), 6),
                'weighted_kd_resp': round(st.get('weighted_kd_resp', 0.0), 6),
                'grad_norm_det': round(st.get('grad_norm_det', 0.0), 6),
                'grad_norm_feat': round(st.get('grad_norm_feat', 0.0), 6),
                'grad_norm_resp': round(st.get('grad_norm_resp', 0.0), 6),
                'grad_ratio_feat': round(st.get('grad_ratio_feat', 0.0), 6),
                'grad_ratio_resp': round(st.get('grad_ratio_resp', 0.0), 6),
                'rms_teacher': round(st.get('rms_teacher', 0.0), 6),
                'rms_student': round(st.get('rms_student', 0.0), 6),
                'peak_memory_gb': _peak_memory_gb(self.device),
            })
        else:
            # Pure fine-tuning baseline (`none`): still log peak_memory_gb cleanly
            det_val = float(self.loss.detach().item())
            self._append_kd_csv_row({
                'epoch': self.epoch + 1,
                'iteration': self._global_iter,
                'det_loss': round(det_val, 6),
                'kd_feat': 0.0, 'kd_resp': 0.0,
                'weighted_kd_feat': 0.0, 'weighted_kd_resp': 0.0,
                'grad_norm_det': 0.0, 'grad_norm_feat': 0.0, 'grad_norm_resp': 0.0,
                'grad_ratio_feat': 0.0, 'grad_ratio_resp': 0.0,
                'rms_teacher': 0.0, 'rms_student': 0.0,
                'peak_memory_gb': _peak_memory_gb(self.device),
            })

    def _ch4_on_teardown(self, _trainer) -> None:
        if self.kd_engine is not None:
            self.kd_engine.detach()

    def optimizer_step(self):
        """Optimizer step with configurable RT-DETR gradient clipping (e.g. 0.1 or 10.0)."""
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip, error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def save_model(self):
        """Save last.pt and best.pt strictly in FP32 (never .half()), with safe hook detachment."""
        import pandas as pd
        if self.kd_engine is not None:
            self.kd_engine.detach()

        metrics = {**self.metrics, **{'fitness': self.fitness}}
        results = {k.strip(): v for k, v in pd.read_csv(self.csv).to_dict(orient='list').items()}
        try:
            model_copy = deepcopy(de_parallel(self.model)).float()
        except Exception:
            model_copy = de_parallel(self.model).float()
        ema_copy = deepcopy(self.ema.ema).float()

        ckpt = {
            'epoch': self.epoch,
            'best_fitness': self.best_fitness,
            'model': model_copy,
            'ema': ema_copy,
            'updates': self.ema.updates,
            'optimizer': self.optimizer.state_dict(),
            'train_args': vars(self.args),
            'train_metrics': metrics,
            'train_results': results,
            'date': datetime.now().isoformat(),
            'version': __version__,
        }
        torch.save(ckpt, self.last)
        if self.best_fitness == self.fitness:
            torch.save(ckpt, self.best)

    def final_eval(self):
        """Strip optimizer strictly in FP32 and evaluate best.pt on val only."""
        if self.kd_engine is not None:
            self.kd_engine.detach()
        for f in (self.last, self.best):
            if f.exists():
                strip_optimizer_fp32(f)
                if f is self.best:
                    LOGGER.info(f'\nValidating FP32 {f}...')
                    self.validator.args.plots = self.args.plots
                    self.metrics = self.validator(model=f)


def main() -> None:
    parser = argparse.ArgumentParser(description='Train/distill a structurally pruned RT-DETR-R18 model (Chapter 4).')
    parser.add_argument('--student', required=True, help='Pruned FP32 .pt checkpoint produced by experiments_ch4.pruner')
    parser.add_argument('--teacher', default=None, help='Frozen teacher .pt checkpoint (required for KD modes)')
    parser.add_argument('--data', required=True, help='Dataset YAML (tomato_clean_v2.yaml)')
    parser.add_argument('--cfg', default=str(ROOT / 'configs/train-r18-v2-e150-p40.yaml'))
    parser.add_argument('--distill-mode', choices=Ch4DistillEngine.VALID_MODES, default='none')
    parser.add_argument('--feat-weight', type=float, default=0.5)
    parser.add_argument('--resp-weight', type=float, default=0.5)
    parser.add_argument('--topk-k', type=int, default=100)
    parser.add_argument('--min-teacher-iou', type=float, default=0.30)
    parser.add_argument('--min-teacher-conf', type=float, default=0.10)
    parser.add_argument('--temperature', type=float, default=2.0)
    parser.add_argument('--bg-weight', type=float, default=0.05)
    parser.add_argument('--rms-floor', type=float, default=0.25)
    parser.add_argument('--kd-decay', choices=('none', 'cosine', 'linear'), default='none')
    parser.add_argument('--grad-probe-interval', type=int, default=50)
    parser.add_argument('--grad-clip', type=float, default=10.0)
    parser.add_argument('--disable-student-coms', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--disable-student-o2m', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--device', default='0')
    for key in ('epochs', 'patience', 'batch', 'imgsz', 'workers', 'seed'):
        parser.add_argument('--' + key, type=int, default=None)
    parser.add_argument('--lr0', type=float, default=None)
    parser.add_argument('--project', default=str(ROOT / 'runs_ch4'))
    parser.add_argument('--name', required=True)
    args = parser.parse_args()

    overrides = yaml_load(str(Path(args.cfg).resolve()))
    overrides['model'] = str(Path(args.student).resolve())
    overrides['data'] = str(Path(args.data).resolve())
    overrides['device'] = args.device
    overrides['project'] = str(Path(args.project).resolve())
    overrides['name'] = args.name
    overrides['mode'] = 'train'
    overrides['task'] = 'detect'
    overrides['resume'] = False
    overrides['amp'] = False
    overrides['save_period'] = -1  # AGENTS.md: keep only best.pt & last.pt

    for key in ('epochs', 'patience', 'batch', 'imgsz', 'workers', 'seed'):
        val = getattr(args, key)
        if val is not None:
            overrides[key] = val
    if args.lr0 is not None:
        overrides['lr0'] = args.lr0

    distill_cfg = DistillConfig(
        mode=args.distill_mode,
        feat_weight=args.feat_weight,
        resp_weight=args.resp_weight,
        topk_k=args.topk_k,
        min_teacher_iou=args.min_teacher_iou,
        min_teacher_conf=args.min_teacher_conf,
        temperature=args.temperature,
        bg_weight=args.bg_weight,
        rms_floor=args.rms_floor,
        decay=args.kd_decay,
        grad_probe_interval=args.grad_probe_interval,
    )

    trainer = Ch4PrunedRTDETRTrainer(
        overrides=overrides,
        student_pt=str(Path(args.student).resolve()),
        teacher_pt=str(Path(args.teacher).resolve()) if args.teacher else None,
        distill_cfg=distill_cfg,
        grad_clip=args.grad_clip,
        disable_student_coms=args.disable_student_coms,
        disable_student_o2m=args.disable_student_o2m,
    )
    trainer.train()


if __name__ == '__main__':
    main()
