"""Chapter 4: Hardware-aligned coupled structural pruning and RT-DETR set-prediction distillation.

Zero-invasion package: touches ZERO existing files in `ultralytics/`, `experiments_ch3/`, or repo root.
Compatible with baseline, IA-SFFM, HiLo-AIFI, COMS, O2M-T, P4-MSC, P4-CGF, and FR-CRR variants.
"""
from __future__ import annotations

__all__ = (
    'pruner',
    'distill',
    'train_ch4',
    'verify_ch4',
)
