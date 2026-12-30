"""Exact semantic layer-index pretrained weight remapping for Chapter 3 RT-DETR-R18 variants.

Prevents silent partial loading when inserting IASFFM / DySample / EMA shifts downstream layer indices.
Every variant MUST transfer all 524/524 compatible pretrained tensors from weights/rtdetr-r18.pt
(skipping ONLY the 9 nc-dependent classification head tensors and newly added module parameters).
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Set, Tuple, Union

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]

# Exact 9 nc-dependent suffixes in RTDETRDecoder (for ndl=3, nc=80 -> nc=3)
EXPECTED_NC_SKIP_SUFFIXES: Tuple[str, ...] = (
    'denoising_class_embed.weight',
    'enc_score_head.weight',
    'enc_score_head.bias',
    'dec_score_head.0.weight',
    'dec_score_head.0.bias',
    'dec_score_head.1.weight',
    'dec_score_head.1.bias',
    'dec_score_head.2.weight',
    'dec_score_head.2.bias',
)

EXPECTED_BASELINE_TOTAL_ITEMS = 533
EXPECTED_TRANSFERRED_ITEMS = EXPECTED_BASELINE_TOTAL_ITEMS - len(EXPECTED_NC_SKIP_SUFFIXES)  # 524


@dataclass(frozen=True)
class VariantSpec:
    name: str
    yaml_rel: str
    num_layers: int
    decoder_idx: int
    # Mapping: target_layer_idx -> baseline_layer_idx (only parameterized/semantic layers that exist in baseline)
    layer_map: Dict[int, int]
    # Layer indices belonging to newly introduced modules (fresh init expected)
    new_layers: Set[int]
    description: str
    # Optional mapping: target_layer_idx -> wrapped submodule prefix (e.g. 'main.' for CGD)
    # Keys starting with prefix map to baseline layer_map[tgt_idx]; other keys in that layer are new.
    wrapped_conv_layers: Dict[int, str] = field(default_factory=dict)
    # Optional partial-layer remapping: target_layer_idx -> tuple of fresh-init prefixes
    partial_layer_new_prefixes: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    # Optional lossless head-partitioned AIFI -> HiLoAIFI remapping: target_layer_idx -> source_aifi_layer_idx
    hilo_aifi_layers: Dict[int, int] = field(default_factory=dict)
    # Training-only supervision & loss configuration (zero inference overhead when architecture unchanged)
    o2m_num_queries: int = 0
    o2m_shared: bool = False
    o2m_k: int = 4
    o2m_loss_weight: float = 1.0
    o2m_anneal: bool = False
    o2m_weight_end: float = 0.0
    o2m_anneal_ratio: float = 0.6
    o2m_align_bias: bool = False
    o2m_scale_aware: bool = False
    loss_cls: str = 'vfl'
    loss_iou: str = 'giou'
    inner_ratio: float = 0.8
    ordinal_mode: str = 'off'
    ordinal_weight: float = 0.0
    ordinal_margin: float = 0.5
    coms_weight: float = 0.0
    coms_mode: str = 'v1'
    coms_anneal: bool = False
    coms_weight_end: float = 0.02
    coms_anneal_ratio: float = 0.25
    fr_crr_mode: str = 'off'
    fr_crr_dim: int = 48
    fr_crr_dropout: float = 0.1

    @property
    def yaml_path(self) -> Path:
        return ROOT / self.yaml_rel


def _identity_map(indices) -> Dict[int, int]:
    return {i: i for i in indices}


VARIANT_REGISTRY: Dict[str, VariantSpec] = {
    'baseline': VariantSpec(
        name='baseline',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        description='Native U8.0.201_RT-DETR-R18 baseline',
    ),
    'iasffm': VariantSpec(
        name='iasffm',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm.yaml',
        num_layers=28,
        decoder_idx=27,
        layer_map={
            **_identity_map(range(20)),
            21: 20,  # downsample_convs.0
            22: 21,  # Concat [-1, 15]
            23: 22,  # F4 RepC3
            24: 23,  # downsample_convs.1
            25: 24,  # Concat [-1, 10]
            26: 25,  # F5 RepC3
            27: 26,  # RTDETRDecoder
        },
        new_layers={20},  # IASFFM
        description='RT-DETR-R18 + IA-SFFM (layer 20)',
    ),
    'dysample': VariantSpec(
        name='dysample',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-dysample.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map={i: i for i in range(27) if i not in (11, 16)},
        new_layers={11, 16},  # DySample x2
        description='RT-DETR-R18 + DySample (Top-Down layers 11, 16)',
    ),
    'ema': VariantSpec(
        name='ema',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-ema.yaml',
        num_layers=29,
        decoder_idx=28,
        layer_map={
            **_identity_map(range(21)),  # 0..20 unchanged
            22: 21,  # Concat [-1, 15]
            23: 22,  # F4 RepC3
            24: 23,  # downsample_convs.1
            26: 24,  # Concat [-1, 10]
            27: 25,  # F5 RepC3
            28: 26,  # RTDETRDecoder
        },
        new_layers={21, 25},  # EMA x2
        description='RT-DETR-R18 + EMA (Bottom-Up layers 21, 25)',
    ),
    'adcff': VariantSpec(
        name='adcff',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-adcff.yaml',
        num_layers=29,
        decoder_idx=28,
        layer_map={
            **{i: i for i in range(21) if i not in (11, 16)},
            22: 21,  # Concat [-1, 15]
            23: 22,  # F4 RepC3
            24: 23,  # downsample_convs.1
            26: 24,  # Concat [-1, 10]
            27: 25,  # F5 RepC3
            28: 26,  # RTDETRDecoder
        },
        new_layers={11, 16, 21, 25},  # DySample x2 + EMA x2
        description='RT-DETR-R18 + ADCFF (Top-Down DySample + Bottom-Up EMA)',
    ),
    'adcff_iasffm': VariantSpec(
        name='adcff_iasffm',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-adcff-iasffm.yaml',
        num_layers=30,
        decoder_idx=29,
        layer_map={
            **{i: i for i in range(20) if i not in (11, 16)},
            21: 20,  # downsample_convs.0
            23: 21,  # Concat [-1, 15]
            24: 22,  # F4 RepC3
            25: 23,  # downsample_convs.1
            27: 24,  # Concat [-1, 10]
            28: 25,  # F5 RepC3
            29: 26,  # RTDETRDecoder
        },
        new_layers={11, 16, 20, 22, 26},  # DySample x2 + IASFFM + EMA x2
        description='RT-DETR-R18 + ADCFF (v1 EMA) + IA-SFFM',
    ),
    'cgd': VariantSpec(
        name='cgd',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-cgd.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        wrapped_conv_layers={20: 'main.', 23: 'main.'},
        description='RT-DETR-R18 + CGD (Bottom-Up Contrast-Guided Residual Downsampling at layers 20, 23)',
    ),
    'adcff_v2': VariantSpec(
        name='adcff_v2',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-adcff-v2.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map={i: i for i in range(27) if i not in (11, 16)},
        new_layers={11, 16},
        wrapped_conv_layers={20: 'main.', 23: 'main.'},
        description='Section 3.1 ADCFF v2: Top-Down DySample (11, 16) + Bottom-Up CGD (20, 23)',
    ),
    'adcff_v2_iasffm': VariantSpec(
        name='adcff_v2_iasffm',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-adcff-v2-iasffm.yaml',
        num_layers=28,
        decoder_idx=27,
        layer_map={
            **{i: i for i in range(20) if i not in (11, 16)},
            21: 20,  # CGD.main <- downsample_convs.0
            22: 21,  # Concat [-1, 15]
            23: 22,  # F4 RepC3
            24: 23,  # CGD.main <- downsample_convs.1
            25: 24,  # Concat [-1, 10]
            26: 25,  # F5 RepC3
            27: 26,  # RTDETRDecoder
        },
        new_layers={11, 16, 20},
        wrapped_conv_layers={21: 'main.', 24: 'main.'},
        description='RT-DETR-R18 + ADCFF v2 (DySample + CGD) + IA-SFFM',
    ),
    # --- Section 3.1 New Candidates (individual mechanisms adapted for the R18 baseline) ---
    'o2m_t': VariantSpec(
        name='o2m_t',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        partial_layer_new_prefixes={26: ('o2m.',)},
        o2m_num_queries=450,
        o2m_k=4,
        o2m_loss_weight=1.0,
        description='Scheme A: RT-DETRv3 O2M-T shared-decoder dense positive supervision (WACV 2025 Oral, 0 inference cost)',
    ),
    'o2m_t_shared': VariantSpec(
        name='o2m_t_shared',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        o2m_num_queries=450,
        o2m_shared=True,
        o2m_k=4,
        o2m_loss_weight=1.0,
        description='A2: patch variant with shared encoder heads and detached shared query content',
    ),
    'mal': VariantSpec(
        name='mal',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        loss_cls='mal',
        loss_iou='giou',
        description='Scheme B1: DEIM Matchability-Aware Loss (CVPR 2025, gamma=1.5, alpha=1.0, 0 inference cost)',
    ),
    'mal_inner_mpdiou': VariantSpec(
        name='mal_inner_mpdiou',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        loss_cls='mal',
        loss_iou='inner_mpdiou',
        inner_ratio=0.8,
        description='Scheme B2: DEIM MAL + Inner-MPDIoU (ratio=0.8) high-IoU precision regression (0 inference cost)',
    ),
    'hilo_aifi': VariantSpec(
        name='hilo_aifi',
        yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-hilo-aifi.yaml',
        num_layers=27,
        decoder_idx=26,
        layer_map=_identity_map(range(27)),
        new_layers=set(),
        hilo_aifi_layers={9: 9},
        description='Scheme C: HiLo-AIFI decoupled high/low-frequency attention at layer 9 (100% lossless head-partitioned AIFI transfer)',
    ),
}


_ia = VARIANT_REGISTRY['iasffm']
_base = VARIANT_REGISTRY['baseline']
VARIANT_REGISTRY.update({
    'iasffm_dysample': replace(
        _ia, name='iasffm_dysample', yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-dysample.yaml',
        layer_map={k: v for k, v in _ia.layer_map.items() if k not in (11, 16)}, new_layers={11, 16, 20},
        description='A1: IA-SFFM plus two DySample upsamplers, native bottom-up path'),
    'iasffm_magnitude': replace(
        _ia, name='iasffm_magnitude', yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-magnitude.yaml',
        description='A3: mean absolute high-frequency response for channel attention only'),
    'ordinal_batch': replace(
        _base, name='ordinal_batch', ordinal_mode='batch', ordinal_weight=0.1,
        description='B1: batch-level adjacent maturity ranking on final matched positives'),
    'ordinal_image': replace(
        _base, name='ordinal_image', ordinal_mode='image', ordinal_weight=0.1,
        description='B2: within-image adjacent maturity ranking with the same pair budget as B1'),
    'iasffm_o2m_t': replace(
        _ia, name='iasffm_o2m_t', partial_layer_new_prefixes={27: ('o2m.',)}, o2m_num_queries=450,
        description='A2: IA-SFFM plus independent O2M selection, 450 queries and k=4'),
})

# --- Slot 2 (Medium-Target P4 Structure: P4-MSC vs P4-CGF) & Slot 3 (Loss: O2M-Anneal vs WIoU-v3) ---
_p4_msc = VariantSpec(
    name='p4_msc',
    yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-p4-msc.yaml',
    num_layers=28,
    decoder_idx=27,
    layer_map={
        **_identity_map(range(23)),
        24: 23,  # downsample_convs.1
        25: 24,  # Concat [-1, 10]
        26: 25,  # F5 RepC3
        27: 26,  # RTDETRDecoder
    },
    new_layers={23},  # P4MSC after F4 RepC3
    description='Slot 2 Candidate 1: P4-MSC multi-scale strip-context module at layer 23 (40x40 F4)',
)
_p4_cgf = VariantSpec(
    name='p4_cgf',
    yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-p4-cgf.yaml',
    num_layers=27,
    decoder_idx=26,
    layer_map={i: i for i in range(27) if i != 21},
    new_layers={21},  # P4CGF replacing F4 Concat
    description='Slot 2 Candidate 2: P4-CGF cross-scale gated fusion at layer 21 (F4 entry)',
)
_iasffm_p4_msc = VariantSpec(
    name='iasffm_p4_msc',
    yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-msc.yaml',
    num_layers=29,
    decoder_idx=28,
    layer_map={
        **_identity_map(range(20)),
        21: 20,  # downsample_convs.0
        22: 21,  # Concat [-1, 15]
        23: 22,  # F4 RepC3
        25: 23,  # downsample_convs.1
        26: 24,  # Concat [-1, 10]
        27: 25,  # F5 RepC3
        28: 26,  # RTDETRDecoder
    },
    new_layers={20, 24},  # IASFFM (P3) + P4MSC (P4)
    description='Slot 1 + Slot 2 (MSC): IA-SFFM (layer 20, P3) + P4-MSC (layer 24, P4)',
)
_iasffm_p4_cgf = VariantSpec(
    name='iasffm_p4_cgf',
    yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-cgf.yaml',
    num_layers=28,
    decoder_idx=27,
    layer_map={
        **_identity_map(range(20)),
        21: 20,  # downsample_convs.0
        23: 22,  # F4 RepC3
        24: 23,  # downsample_convs.1
        25: 24,  # Concat [-1, 10]
        26: 25,  # F5 RepC3
        27: 26,  # RTDETRDecoder
    },
    new_layers={20, 22},  # IASFFM (P3) + P4CGF (F4 entry)
    description='Slot 1 + Slot 2 (CGF): IA-SFFM (layer 20, P3) + P4-CGF (layer 22, F4 fusion)',
)


def _with_o2m_anneal(spec: VariantSpec, name: str, description: str) -> VariantSpec:
    prefixes = dict(spec.partial_layer_new_prefixes)
    prefixes[spec.decoder_idx] = tuple(dict.fromkeys((*prefixes.get(spec.decoder_idx, ()), 'o2m.')))
    return replace(
        spec,
        name=name,
        partial_layer_new_prefixes=prefixes,
        o2m_num_queries=300,
        o2m_shared=False,
        o2m_k=2,
        o2m_loss_weight=0.5,
        o2m_anneal=True,
        o2m_weight_end=0.0,
        o2m_anneal_ratio=0.6,
        description=description,
    )


def _with_wiou_v3(spec: VariantSpec, name: str, description: str) -> VariantSpec:
    return replace(spec, name=name, loss_iou='wiou_v3', description=description)


def _with_coms(spec: VariantSpec, name: str, description: str, coms_weight: float = 0.1) -> VariantSpec:
    prefixes = dict(spec.partial_layer_new_prefixes)
    prefixes[spec.decoder_idx] = tuple(dict.fromkeys((*prefixes.get(spec.decoder_idx, ()), 'coms.')))
    return replace(
        spec,
        name=name,
        partial_layer_new_prefixes=prefixes,
        coms_weight=float(coms_weight),
        description=description,
    )


def _with_fr_crr(
    spec: VariantSpec,
    name: str,
    description: str,
    mode: str = 'center_ring',
    dim: int = 48,
    dropout: float = 0.1,
) -> VariantSpec:
    prefixes = dict(spec.partial_layer_new_prefixes)
    prefixes[spec.decoder_idx] = tuple(dict.fromkeys((*prefixes.get(spec.decoder_idx, ()), 'fr_crr.')))
    return replace(
        spec,
        name=name,
        partial_layer_new_prefixes=prefixes,
        fr_crr_mode=mode,
        fr_crr_dim=int(dim),
        fr_crr_dropout=float(dropout),
        description=description,
    )


VARIANT_REGISTRY.update({
    # Standalone Slot 2 & Slot 3 candidates
    'p4_msc': _p4_msc,
    'p4_cgf': _p4_cgf,
    'o2m_anneal': _with_o2m_anneal(
        _base, 'o2m_anneal',
        'Slot 3 Candidate 1: O2M-Anneal independent O2M (nq=300, k=2, weight 0.5->0.0 cosine over 60% epochs, 0 inference cost)'),
    'wiou_v3': _with_wiou_v3(
        _base, 'wiou_v3',
        'Slot 3 Candidate 2: WIoU-v3 dynamic non-monotonic focusing regression loss (preserves VFL, 0 inference cost)'),
    # Pairings with IA-SFFM (Slot 1 + Slot 2 / Slot 1 + Slot 3)
    'iasffm_p4_msc': _iasffm_p4_msc,
    'iasffm_p4_cgf': _iasffm_p4_cgf,
    'iasffm_o2m_anneal': _with_o2m_anneal(
        _ia, 'iasffm_o2m_anneal',
        'Slot 1 + Slot 3 (O2M-Anneal): IA-SFFM (P3) + progressive annealed independent O2M'),
    'iasffm_wiou_v3': _with_wiou_v3(
        _ia, 'iasffm_wiou_v3',
        'Slot 1 + Slot 3 (WIoU-v3): IA-SFFM (P3) + WIoU-v3 regression loss'),
    # Full 3-Slot combinations (Slot 1 + Slot 2 + Slot 3)
    'iasffm_p4_msc_o2m_anneal': _with_o2m_anneal(
        _iasffm_p4_msc, 'iasffm_p4_msc_o2m_anneal',
        'Full 3-Slot: IA-SFFM (P3) + P4-MSC (P4) + O2M-Anneal'),
    'iasffm_p4_msc_wiou_v3': _with_wiou_v3(
        _iasffm_p4_msc, 'iasffm_p4_msc_wiou_v3',
        'Full 3-Slot: IA-SFFM (P3) + P4-MSC (P4) + WIoU-v3'),
    'iasffm_p4_cgf_o2m_anneal': _with_o2m_anneal(
        _iasffm_p4_cgf, 'iasffm_p4_cgf_o2m_anneal',
        'Full 3-Slot: IA-SFFM (P3) + P4-CGF (F4) + O2M-Anneal'),
    'iasffm_p4_cgf_wiou_v3': _with_wiou_v3(
        _iasffm_p4_cgf, 'iasffm_p4_cgf_wiou_v3',
        'Full 3-Slot: IA-SFFM (P3) + P4-CGF (F4) + WIoU-v3'),
    # --- Innovation 3: Cumulative Ordinal Maturity Supervision (COMS, +514 train-only params, 0 inference cost) ---
    'coms': _with_coms(
        _base, 'coms',
        'Innovation 3: Cumulative Ordinal Maturity Supervision (COMS, w=0.1, final O2O positives only, 0 inference cost)'),
    'iasffm_coms': _with_coms(
        _ia, 'iasffm_coms',
        'Innovation 1 + 3: IA-SFFM (P3) + Cumulative Ordinal Maturity Supervision (COMS, w=0.1, 0 inference cost)'),
})

# --- Innovation 2: Fruit-Region Center-Ring Refinement (FR-CRR, <50K params, Decoder cls-only, ONNX-safe) ---
_fr_crr = _with_fr_crr(
    _base, 'fr_crr',
    'Innovation 2: Lightweight Decoder-side Fruit-Region Center-Ring Refinement (FR-CRR, d=48, cls-only)',
)
_iasffm_fr_crr = _with_fr_crr(
    _ia, 'iasffm_fr_crr',
    'Innovation 1 + 2: IA-SFFM (P3) + FR-CRR (Decoder cls-only center-ring refinement)',
)
VARIANT_REGISTRY.update({
    'fr_crr': _fr_crr,
    'iasffm_fr_crr': _iasffm_fr_crr,
    'fr_crr_coms': _with_coms(
        _fr_crr, 'fr_crr_coms',
        'Innovation 2 + 3: FR-CRR (Decoder cls-only) + COMS (w=0.1 on refined cls query)',
    ),
    'iasffm_fr_crr_coms': _with_coms(
        _iasffm_fr_crr, 'iasffm_fr_crr_coms',
        'Full 3-Innovation Model: IA-SFFM (P3) + FR-CRR (Decoder cls-only) + COMS (w=0.1)',
    ),
    # Scientific ablation control: uniform 13-point RoI average (no center/ring split or contrast)
    'fr_avg': _with_fr_crr(
        _base, 'fr_avg',
        'Ablation Control for Innovation 2: Uniform 13-point P3 fruit-region average (no center-ring contrast)',
        mode='avg',
    ),
    'iasffm_fr_avg': _with_fr_crr(
        _ia, 'iasffm_fr_avg',
        'Ablation Control for Innovation 1+2: IA-SFFM (P3) + Uniform 13-point fruit-region average',
        mode='avg',
    ),
})


# --- V2 Synergy Candidates (fixing code/topology defects audited directly on GitHub ch3-code@212fa7c) ---
def _with_coms_v2(
    spec: VariantSpec,
    name: str,
    description: str,
    coms_weight: float = 0.08,
    coms_weight_end: float = 0.02,
    coms_anneal_ratio: float = 0.25,
) -> VariantSpec:
    prefixes = dict(spec.partial_layer_new_prefixes)
    prefixes[spec.decoder_idx] = tuple(dict.fromkeys((*prefixes.get(spec.decoder_idx, ()), 'coms.')))
    return replace(
        spec,
        name=name,
        partial_layer_new_prefixes=prefixes,
        coms_weight=float(coms_weight),
        coms_mode='v2',
        coms_anneal=True,
        coms_weight_end=float(coms_weight_end),
        coms_anneal_ratio=float(coms_anneal_ratio),
        description=description,
    )


def _with_o2m_anneal_v2(spec: VariantSpec, name: str, description: str) -> VariantSpec:
    prefixes = dict(spec.partial_layer_new_prefixes)
    prefixes[spec.decoder_idx] = tuple(dict.fromkeys((*prefixes.get(spec.decoder_idx, ()), 'o2m.')))
    return replace(
        spec,
        name=name,
        partial_layer_new_prefixes=prefixes,
        o2m_num_queries=300,
        o2m_shared=False,
        o2m_k=2,
        o2m_loss_weight=0.4,
        o2m_anneal=True,
        o2m_weight_end=0.0,
        o2m_anneal_ratio=0.20,
        o2m_align_bias=True,
        description=description,
    )


_p4_msc_v2 = replace(
    _p4_msc,
    name='p4_msc_v2',
    yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-p4-msc-v2.yaml',
    description='Synergy Candidate 2 Control: P4-MSC-v2 (BN-free, Decoder-P4 bypass, k=3/5/7, ~26.8K params)',
)
_iasffm_p4_msc_v2 = replace(
    _iasffm_p4_msc,
    name='iasffm_p4_msc_v2',
    yaml_rel='ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-msc-v2.yaml',
    description='Synergy Candidate 2: IA-SFFM (P3) + P4-MSC-v2 (BN-free Decoder-P4 bypass, k=3/5/7, zero F5 cascade)',
)

VARIANT_REGISTRY.update({
    'coms_v2': _with_coms_v2(
        _base, 'coms_v2',
        'Synergy Candidate 1 Control: COMS-v2 (IoU-aligned conditional NLL + 64d MLP buffer + 0.08->0.02 anneal over 25%)',
    ),
    'iasffm_coms_v2': _with_coms_v2(
        _ia, 'iasffm_coms_v2',
        'Synergy Candidate 1: IA-SFFM (P3) + COMS-v2 (IoU-aligned conditional NLL + 64d MLP + 0.08->0.02 anneal)',
    ),
    'p4_msc_v2': _p4_msc_v2,
    'iasffm_p4_msc_v2': _iasffm_p4_msc_v2,
    'o2m_anneal_v2': _with_o2m_anneal_v2(
        _base, 'o2m_anneal_v2',
        'Synergy Candidate 3 Control: O2M-Anneal-v2 (k=2, w 0.4->0.0 over 20%/30ep, aligned enc_score bias)',
    ),
    'iasffm_o2m_anneal_v2': _with_o2m_anneal_v2(
        _ia, 'iasffm_o2m_anneal_v2',
        'Synergy Candidate 3: IA-SFFM (P3) + O2M-Anneal-v2 (k=2, w 0.4->0.0 over 20%/30ep, aligned enc_score bias)',
    ),
    'iasffm_p4_msc_v2_coms_v2': _with_coms_v2(
        _iasffm_p4_msc_v2, 'iasffm_p4_msc_v2_coms_v2',
        'Full 3-Component Synergy: IA-SFFM (P3) + P4-MSC-v2 (P4 bypass) + COMS-v2 (conditional IoU-aligned ordinal)',
    ),
})


for _mode in ('no_hf', 'no_lf', 'std', 'no_res'):
    _name = f'iasffm_{_mode}'
    VARIANT_REGISTRY[_name] = replace(
        _ia, name=_name, description=f'IA-SFFM internal ablation: {_mode}',
        yaml_rel=f"ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-{_mode.replace('_', '-')}.yaml")
VARIANT_REGISTRY['iasffm_o2m_v3'] = replace(
    VARIANT_REGISTRY['iasffm_o2m_anneal_v2'], name='iasffm_o2m_v3', o2m_scale_aware=True,
    description='IA-SFFM + O2M-v3: one auxiliary copy for small targets, two otherwise')


def _extract_source_state_dict(source: Union[str, Path, dict, nn.Module]) -> Dict[str, torch.Tensor]:
    if isinstance(source, (str, Path)):
        ckpt = torch.load(str(source), map_location='cpu', weights_only=False)
        model = ckpt.get('ema') or ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        if isinstance(model, nn.Module):
            return model.float().state_dict()
        if isinstance(model, dict):
            return {k: v.float() if torch.is_tensor(v) else v for k, v in model.items()}
        raise TypeError(f'Unsupported checkpoint payload type: {type(model)}')
    if isinstance(source, nn.Module):
        return source.float().state_dict()
    if isinstance(source, dict):
        if 'model' in source and isinstance(source['model'], nn.Module):
            return (source.get('ema') or source['model']).float().state_dict()
        return {k: v.float() if torch.is_tensor(v) else v for k, v in source.items()}
    raise TypeError(f'Unsupported source type: {type(source)}')


def load_remapped_r18_weights(
    target_model: nn.Module,
    source: Union[str, Path, dict, nn.Module],
    variant_name: str,
    strict_verify: bool = True,
    verbose: bool = True,
) -> dict:
    """Load pretrained rtdetr-r18.pt weights into a Chapter 3 variant using exact semantic layer remapping.

    Returns a detailed transfer report dict suitable for provenance logging.
    Raises RuntimeError if strict_verify=True and any expected pretrained tensor is missing or mismatched.
    """
    if variant_name not in VARIANT_REGISTRY:
        raise KeyError(f'Unknown variant "{variant_name}". Valid: {sorted(VARIANT_REGISTRY)}')
    spec = VARIANT_REGISTRY[variant_name]
    if len(target_model.model) != spec.num_layers:
        raise RuntimeError(
            f'Variant "{variant_name}" expects {spec.num_layers} layers, got {len(target_model.model)}'
        )

    src_sd = _extract_source_state_dict(source)
    tgt_sd = target_model.state_dict()

    if strict_verify and len(src_sd) != EXPECTED_BASELINE_TOTAL_ITEMS:
        raise RuntimeError(
            f'Expected {EXPECTED_BASELINE_TOTAL_ITEMS} state_dict items in pretrained rtdetr-r18.pt, got {len(src_sd)}'
        )

    transferred: Dict[str, torch.Tensor] = {}
    transferred_pairs = []
    transferred_src_keys: Set[str] = set()
    skipped_nc_head = []
    new_module_keys = []
    unexpected_missing = []
    shape_mismatches = []

    target_nc = int(getattr(target_model.model[spec.decoder_idx], 'nc', -1))
    nc_skip_set = set(EXPECTED_NC_SKIP_SUFFIXES)

    # Pre-build exact head-partitioned AIFI -> HiLoAIFI attention tensor mappings (0 dropped weights)
    hilo_precomputed: Dict[str, Tuple[str, torch.Tensor]] = {}
    for tgt_idx, src_aifi_idx in spec.hilo_aifi_layers.items():
        hilo_mod = target_model.model[tgt_idx]
        c1 = int(hilo_mod.c1)
        h_dim = int(hilo_mod.h_dim)
        in_w_key = f'model.{src_aifi_idx}.ma.in_proj_weight'
        in_b_key = f'model.{src_aifi_idx}.ma.in_proj_bias'
        out_w_key = f'model.{src_aifi_idx}.ma.out_proj.weight'
        out_b_key = f'model.{src_aifi_idx}.ma.out_proj.bias'
        if all(k in src_sd for k in (in_w_key, in_b_key, out_w_key, out_b_key)):
            wq, wk, wv = src_sd[in_w_key].split(c1, dim=0)
            bq, bk, bv = src_sd[in_b_key].split(c1, dim=0)
            p = f'model.{tgt_idx}'
            hilo_precomputed.update({
                f'{p}.h_q.weight': (in_w_key, wq[:h_dim].clone()),
                f'{p}.h_q.bias': (in_b_key, bq[:h_dim].clone()),
                f'{p}.h_k.weight': (in_w_key, wk[:h_dim].clone()),
                f'{p}.h_k.bias': (in_b_key, bk[:h_dim].clone()),
                f'{p}.h_v.weight': (in_w_key, wv[:h_dim].clone()),
                f'{p}.h_v.bias': (in_b_key, bv[:h_dim].clone()),
                f'{p}.l_q.weight': (in_w_key, wq[h_dim:].clone()),
                f'{p}.l_q.bias': (in_b_key, bq[h_dim:].clone()),
                f'{p}.l_k.weight': (in_w_key, wk[h_dim:].clone()),
                f'{p}.l_k.bias': (in_b_key, bk[h_dim:].clone()),
                f'{p}.l_v.weight': (in_w_key, wv[h_dim:].clone()),
                f'{p}.l_v.bias': (in_b_key, bv[h_dim:].clone()),
                f'{p}.out_proj.weight': (out_w_key, src_sd[out_w_key].clone()),
                f'{p}.out_proj.bias': (out_b_key, src_sd[out_b_key].clone()),
            })

    for tgt_key, tgt_tensor in tgt_sd.items():
        if tgt_key in hilo_precomputed:
            src_key, sliced_tensor = hilo_precomputed[tgt_key]
            if sliced_tensor.shape != tgt_tensor.shape:
                shape_mismatches.append((src_key, list(sliced_tensor.shape), tgt_key, list(tgt_tensor.shape)))
            else:
                transferred[tgt_key] = sliced_tensor.to(dtype=tgt_tensor.dtype)
                transferred_pairs.append((src_key, tgt_key))
                transferred_src_keys.add(src_key)
            continue

        parts = tgt_key.split('.', 2)
        if len(parts) < 3 or parts[0] != 'model' or not parts[1].isdigit():
            unexpected_missing.append((tgt_key, 'unrecognized_key_format'))
            continue
        tgt_idx = int(parts[1])
        suffix = parts[2]

        if tgt_idx in spec.new_layers:
            new_module_keys.append(tgt_key)
            continue

        if tgt_idx not in spec.layer_map:
            unexpected_missing.append((tgt_key, f'layer_{tgt_idx}_not_in_layer_map'))
            continue

        src_idx = spec.layer_map[tgt_idx]
        if tgt_idx in spec.partial_layer_new_prefixes:
            if suffix.startswith(spec.partial_layer_new_prefixes[tgt_idx]):
                new_module_keys.append(tgt_key)
                continue
        if tgt_idx in spec.wrapped_conv_layers:
            wrap_prefix = spec.wrapped_conv_layers[tgt_idx]
            if suffix.startswith(wrap_prefix):
                src_suffix = suffix[len(wrap_prefix):]
            else:
                new_module_keys.append(tgt_key)
                continue
        else:
            src_suffix = suffix
        src_key = f'model.{src_idx}.{src_suffix}'

        if tgt_idx == spec.decoder_idx and suffix in nc_skip_set:
            if src_key in src_sd and src_sd[src_key].shape == tgt_tensor.shape:
                # Only happens when nc == 80 (same as COCO)
                transferred[tgt_key] = src_sd[src_key].to(dtype=tgt_tensor.dtype)
                transferred_pairs.append((src_key, tgt_key))
                transferred_src_keys.add(src_key)
            else:
                skipped_nc_head.append((tgt_key, list(src_sd[src_key].shape) if src_key in src_sd else None, list(tgt_tensor.shape)))
            continue

        if src_key not in src_sd:
            unexpected_missing.append((tgt_key, f'missing_source_key:{src_key}'))
            continue

        src_tensor = src_sd[src_key]
        if src_tensor.shape != tgt_tensor.shape:
            shape_mismatches.append((src_key, list(src_tensor.shape), tgt_key, list(tgt_tensor.shape)))
            continue

        transferred[tgt_key] = src_tensor.to(dtype=tgt_tensor.dtype)
        transferred_pairs.append((src_key, tgt_key))
        transferred_src_keys.add(src_key)

    if strict_verify:
        if unexpected_missing:
            raise RuntimeError(f'Unexpected missing keys during remapping ({variant_name}): {unexpected_missing[:10]}')
        if shape_mismatches:
            raise RuntimeError(f'Shape mismatches during remapping ({variant_name}): {shape_mismatches[:10]}')
        expected_tx = (
            EXPECTED_BASELINE_TOTAL_ITEMS if target_nc == 80 else EXPECTED_TRANSFERRED_ITEMS
        )
        remaining = set(src_sd) - transferred_src_keys
        expected_remaining = {f'model.26.{suffix}' for suffix in nc_skip_set} if target_nc != 80 else set()
        if remaining != expected_remaining:
            raise RuntimeError(f'Unexpected unused source tensors for {variant_name}: {remaining}')
        # Each fused in-projection (weight and bias) maps to six slices, all other tensors map once.
        split_sources = {f'model.{idx}.ma.in_proj_{kind}' for idx in spec.hilo_aifi_layers.values()
                         for kind in ('weight', 'bias')}
        for key, count in Counter(src for src, _ in transferred_pairs).items():
            if count != (6 if key in split_sources else 1):
                raise RuntimeError(f'Unexpected source mapping count for {key}: {count}')
        expected_nc_skips = 0 if target_nc == 80 else len(EXPECTED_NC_SKIP_SUFFIXES)
        if len(transferred_src_keys) != expected_tx:
            raise RuntimeError(
                f'Expected exactly {expected_tx} transferred pretrained source items for {variant_name} (nc={target_nc}), '
                f'got {len(transferred_src_keys)}'
            )
        if len(skipped_nc_head) != expected_nc_skips:
            raise RuntimeError(
                f'Expected exactly {expected_nc_skips} nc-head skips for {variant_name} (nc={target_nc}), '
                f'got {len(skipped_nc_head)}: {skipped_nc_head}'
            )

    missing_after, unexpected_after = target_model.load_state_dict(transferred, strict=False)
    if strict_verify:
        if unexpected_after:
            raise RuntimeError(f'Unexpected keys returned by load_state_dict: {unexpected_after}')
        # PyTorch BatchNorm._load_from_state_dict intentionally omits 'num_batches_tracked' from missing_keys
        expected_missing_set = {
            k for k in (set(new_module_keys) | {k for k, _, _ in skipped_nc_head})
            if not k.endswith('.num_batches_tracked')
        }
        if set(missing_after) != expected_missing_set:
            raise RuntimeError(
                f'load_state_dict missing keys mismatch! diff={set(missing_after).symmetric_difference(expected_missing_set)}'
            )

    report = {
        'variant': variant_name,
        'yaml': spec.yaml_rel,
        'target_nc': target_nc,
        'source_items': len(src_sd),
        'target_items': len(tgt_sd),
        'transferred_count': len(transferred_src_keys),
        'transferred_target_tensors': len(transferred),
        'skipped_nc_head_count': len(skipped_nc_head),
        'skipped_nc_head_keys': [k for k, _, _ in skipped_nc_head],
        'new_module_layers': sorted(spec.new_layers),
        'new_module_keys_count': len(new_module_keys),
        'new_module_keys': new_module_keys,
        'decoder_remapped': f'model.26 -> model.{spec.decoder_idx}',
        'strict_verified': strict_verify,
    }
    if verbose:
        print(
            f'[Remap:{variant_name}] Transferred {report["transferred_count"]}/{report["source_items"]} pretrained items '
            f'| skipped nc-head: {report["skipped_nc_head_count"]} '
            f'| fresh new-module items: {report["new_module_keys_count"]} '
            f'| decoder: {report["decoder_remapped"]}',
            flush=True,
        )
    return report


if __name__ == '__main__':
    print(json.dumps({k: v.description for k, v in VARIANT_REGISTRY.items()}, indent=2, ensure_ascii=False))
