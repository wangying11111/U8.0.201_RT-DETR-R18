"""Native PyTorch DepGraph-style hardware-aligned coupled structural pruner for U8.0.201_RT-DETR-R18.

Zero third-party pruning dependency; zero modifications to `ultralytics/`.
Supports:
  - Dynamic topology discovery: automatically protects AIFI/HiLoAIFI, IASFFM, P4MSC/P4MSCv2,
    P4CGF, EMA, DySample, CGD, RTDETRDecoder (including COMS/O2M/FR-CRR) and all 256-dim interfaces.
  - Coupled dependency groups (Plan A):
      * G1: Stem sequential ConvNormLayer groups
      * G2: ResNet-18-vd BasicBlock internal groups (branch2a -> branch2b)
      * G3: ResNet-18-vd Blocks outer residual coupled groups (short + branch2b + next stage + neck proj)
      * G4: RepC3(256, 0.5) internal bottleneck coupled groups (cv1 + cv2 + RepConv*n + cv3.in)
      * G5 (optional, --include-neck-convs): non-interface Neck Conv groups feeding Concat -> RepC3
  - Three group-level importance criteria: `l1`, `lamp`, `taylor` (first-order |w * grad| on train batches).
  - Hardware channel alignment for GTX 1660 SUPER (TU116 4/32/64) + Intel i7-10870H (AVX2 8/16):
      `none`, `align8`, `align16`, `tiered_16_32` (default: 16 for C<=64, 32 for C>=128).
  - Exact fused Conv+Linear FLOPs binary search + mandatory post-prune fuse() & interface checks.
  - Strictly saves pruned checkpoints in FP32 (never .half()) to avoid RT-DETR FP16 overflow.

Usage:
    python -m experiments_ch4.pruner \
        --weights path/to/teacher_best.pt \
        --output runs_ch4/pruned_30_taylor.pt \
        --criterion taylor --target-flops-drop 0.30 --align-mode tiered_16_32 \
        --data path/to/tomato_clean_v2.yaml --taylor-batches 64
"""
from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer, RepC3
from ultralytics.nn.modules.conv import Concat, Conv, RepConv
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel, torch_safe_load

PROTECTED_CLASS_NAMES = frozenset({
    'AIFI',
    'HiLoAIFI',
    'IASFFM',
    'P4MSC',
    'P4MSCv2',
    'P4CGF',
    'EMA',
    'DySample',
    'CGD',
    'RTDETRDecoder',
    'FruitRegionCenterRingRefiner',
})


@dataclass
class OutOp:
    """Output-channel pruning target: slices conv weight dim 0 (+ bias) and paired BN."""
    parent: nn.Module
    conv_attr: str
    bn_attr: Optional[str] = None

    @property
    def conv(self) -> nn.Conv2d:
        return getattr(self.parent, self.conv_attr)

    @property
    def bn(self) -> Optional[nn.BatchNorm2d]:
        return getattr(self.parent, self.bn_attr) if self.bn_attr and hasattr(self.parent, self.bn_attr) else None


@dataclass
class InOp:
    """Input-channel pruning target: slices conv weight dim 1 at [offset : offset + group_ch]."""
    parent: nn.Module
    conv_attr: str
    offset: int = 0

    @property
    def conv(self) -> nn.Conv2d:
        return getattr(self.parent, self.conv_attr)


@dataclass
class DepGroup:
    """One coupled channel dependency group (DepGraph equivalent for U8.0.201 RT-DETR-R18)."""
    name: str
    kind: str  # 'G1_stem' | 'G2_bb_inner' | 'G3_bb_outer' | 'G4_repc3_inner' | 'G5_neck_conv'
    layer_idx: int
    orig_channels: int
    out_ops: List[OutOp] = field(default_factory=list)
    in_ops: List[InOp] = field(default_factory=list)
    extra_bns: List[Tuple[nn.Module, str]] = field(default_factory=list)
    repconv_sync: List[RepConv] = field(default_factory=list)


def _get_short_cnl(block: BasicBlock) -> Optional[ConvNormLayer]:
    """Return the ConvNormLayer inside BasicBlock.short (supports variant='d' Sequential or direct)."""
    if getattr(block, 'shortcut', True):
        return None
    short = getattr(block, 'short', None)
    if isinstance(short, ConvNormLayer):
        return short
    if isinstance(short, nn.Sequential):
        for sub in short.modules():
            if isinstance(sub, ConvNormLayer):
                return sub
    return None


def _is_protected_layer(mod: nn.Module) -> bool:
    return type(mod).__name__ in PROTECTED_CLASS_NAMES


def _layer_out_channels(mod: nn.Module, layer_chs: Dict[int, int]) -> int:
    """Infer output channels of a top-level layer m in model.model."""
    if isinstance(mod, ConvNormLayer):
        return int(mod.conv.out_channels)
    if isinstance(mod, Conv):
        return int(mod.conv.out_channels)
    if isinstance(mod, Blocks):
        return int(mod.blocks[-1].branch2b.conv.out_channels)
    if isinstance(mod, RepC3):
        if isinstance(mod.cv3, Conv):
            return int(mod.cv3.conv.out_channels)
        return int(mod.cv1.conv.out_channels)
    if isinstance(mod, Concat):
        srcs = mod.f if isinstance(mod.f, (list, tuple)) else [mod.f]
        return sum(layer_chs[s if s >= 0 else mod.i + s] for s in srcs)
    if type(mod).__name__ == 'P4CGF':
        srcs = mod.f if isinstance(mod.f, (list, tuple)) else [mod.f]
        return sum(layer_chs[s if s >= 0 else mod.i + s] for s in srcs)
    # Upsample, MaxPool2d, AIFI, HiLoAIFI, IASFFM, P4MSC, P4MSCv2 preserve input channels
    src = mod.f if isinstance(mod.f, int) else mod.f[0]
    src_idx = src if src >= 0 else mod.i + src
    return layer_chs.get(src_idx, 0)


def _resolve_sources(layer: nn.Module, idx: int) -> List[int]:
    f = getattr(layer, 'f', -1)
    if isinstance(f, int):
        return [f if f >= 0 else idx + f]
    return [j if j >= 0 else idx + j for j in f]


def discover_prunable_groups(
    model: RTDETRDetectionModel,
    include_neck_convs: bool = False,
) -> List[DepGroup]:
    """Dynamically build exact coupled dependency groups while locking all 256-dim protected interfaces."""
    if model.is_fused():
        raise RuntimeError('Pruning MUST be executed BEFORE BaseModel.fuse(). Load an unfused checkpoint.')

    layers = list(model.model)
    n_layers = len(layers)
    consumers: Dict[int, List[int]] = {i: [] for i in range(n_layers)}
    layer_chs: Dict[int, int] = {}

    for i, m in enumerate(layers):
        for s in _resolve_sources(m, i):
            if 0 <= s < n_layers:
                consumers[s].append(i)
        if not isinstance(m, RTDETRDecoder):
            layer_chs[i] = _layer_out_channels(m, layer_chs)

    groups: List[DepGroup] = []

    # ------------------------------------------------------------------
    # G1: Stem sequential ConvNormLayer groups (0 -> 1 -> 2 -> MaxPool -> Stage 2)
    # ------------------------------------------------------------------
    for i, m in enumerate(layers):
        if not isinstance(m, ConvNormLayer):
            continue
        cons = consumers[i]
        if len(cons) != 1:
            continue
        nxt_idx = cons[0]
        nxt = layers[nxt_idx]
        if isinstance(nxt, ConvNormLayer):
            groups.append(DepGroup(
                name=f'stem.L{i}',
                kind='G1_stem',
                layer_idx=i,
                orig_channels=int(m.conv.out_channels),
                out_ops=[OutOp(m, 'conv', 'norm')],
                in_ops=[InOp(nxt, 'conv', 0)],
            ))
        elif isinstance(nxt, nn.MaxPool2d):
            pool_cons = consumers[nxt_idx]
            if len(pool_cons) == 1 and isinstance(layers[pool_cons[0]], Blocks):
                st2 = layers[pool_cons[0]]
                b0 = st2.blocks[0]
                short_cnl = _get_short_cnl(b0)
                if short_cnl is not None:
                    groups.append(DepGroup(
                        name=f'stem.L{i}',
                        kind='G1_stem',
                        layer_idx=i,
                        orig_channels=int(m.conv.out_channels),
                        out_ops=[OutOp(m, 'conv', 'norm')],
                        in_ops=[InOp(b0.branch2a, 'conv', 0), InOp(short_cnl, 'conv', 0)],
                    ))

    # ------------------------------------------------------------------
    # G2 & G3: ResNet-18-vd BasicBlock inner + Stage outer residual coupled groups
    # ------------------------------------------------------------------
    for i, m in enumerate(layers):
        if not isinstance(m, Blocks):
            continue

        # G2: internal branch2a -> branch2b per BasicBlock
        for b_idx, blk in enumerate(m.blocks):
            if not isinstance(blk, BasicBlock):
                continue
            groups.append(DepGroup(
                name=f'backbone.L{i}.b{b_idx}.inner',
                kind='G2_bb_inner',
                layer_idx=i,
                orig_channels=int(blk.branch2a.conv.out_channels),
                out_ops=[OutOp(blk.branch2a, 'conv', 'norm')],
                in_ops=[InOp(blk.branch2b, 'conv', 0)],
            ))

        # G3: outer residual coupled group across all blocks in stage i + downstream consumers
        b0 = m.blocks[0]
        short_cnl = _get_short_cnl(b0)
        if short_cnl is None:
            continue

        # Verify every downstream consumer of stage i can absorb channel reduction cleanly
        cons = consumers[i]
        in_ops: List[InOp] = []
        safe = len(cons) > 0
        for blk in m.blocks[1:]:
            if getattr(blk, 'shortcut', False):
                in_ops.append(InOp(blk.branch2a, 'conv', 0))
            else:
                safe = False
                break

        for c_idx in cons:
            cm = layers[c_idx]
            if isinstance(cm, Blocks):
                cb0 = cm.blocks[0]
                c_short = _get_short_cnl(cb0)
                if c_short is None:
                    safe = False
                    break
                in_ops.append(InOp(cb0.branch2a, 'conv', 0))
                in_ops.append(InOp(c_short, 'conv', 0))
            elif isinstance(cm, Conv) and not _is_protected_layer(cm):
                # Neck 1x1 lateral/input projection (e.g. layers 17, 12, 8) cleanly absorbs backbone width
                in_ops.append(InOp(cm, 'conv', 0))
            else:
                safe = False
                break

        if safe:
            out_ops: List[OutOp] = [OutOp(short_cnl, 'conv', 'norm')]
            for blk in m.blocks:
                out_ops.append(OutOp(blk.branch2b, 'conv', 'norm'))
            groups.append(DepGroup(
                name=f'backbone.L{i}.outer',
                kind='G3_bb_outer',
                layer_idx=i,
                orig_channels=int(short_cnl.conv.out_channels),
                out_ops=out_ops,
                in_ops=in_ops,
            ))

    # ------------------------------------------------------------------
    # G4: RepC3(256, 0.5) internal bottleneck coupled groups
    # ------------------------------------------------------------------
    for i, m in enumerate(layers):
        if not isinstance(m, RepC3):
            continue
        # Only prune RepC3 internal channels when cv3 is a real Conv (e != 1.0), keeping outer 256 locked
        if not isinstance(m.cv3, Conv):
            continue
        c_hidden = int(m.cv1.conv.out_channels)
        out_ops = [OutOp(m.cv1, 'conv', 'bn'), OutOp(m.cv2, 'conv', 'bn')]
        in_ops = [InOp(m.cv3, 'conv', 0)]
        extra_bns: List[Tuple[nn.Module, str]] = []
        repconvs: List[RepConv] = []
        valid_repc3 = True
        for sub in m.m:
            if not isinstance(sub, RepConv):
                valid_repc3 = False
                break
            repconvs.append(sub)
            out_ops.append(OutOp(sub.conv1, 'conv', 'bn'))
            out_ops.append(OutOp(sub.conv2, 'conv', 'bn'))
            in_ops.append(InOp(sub.conv1, 'conv', 0))
            in_ops.append(InOp(sub.conv2, 'conv', 0))
            if getattr(sub, 'bn', None) is not None:
                extra_bns.append((sub, 'bn'))
        if valid_repc3:
            groups.append(DepGroup(
                name=f'neck.L{i}.repc3.inner',
                kind='G4_repc3_inner',
                layer_idx=i,
                orig_channels=c_hidden,
                out_ops=out_ops,
                in_ops=in_ops,
                extra_bns=extra_bns,
                repconv_sync=repconvs,
            ))

    # ------------------------------------------------------------------
    # G5 (Optional): Neck non-interface Conv outputs feeding Concat -> RepC3.cv1/cv2
    # Strictly excludes layer 8 (feeds AIFI/HiLoAIFI) and any Conv feeding protected modules.
    # ------------------------------------------------------------------
    if include_neck_convs:
        # Trace Conv outputs that ONLY reach standard Concat -> RepC3 (via direct or Upsample)
        def _collect_conv_consumers(src_idx: int) -> Optional[List[InOp]]:
            result: List[InOp] = []
            for c_idx in consumers[src_idx]:
                cm = layers[c_idx]
                if _is_protected_layer(cm):
                    return None
                if isinstance(cm, nn.Upsample):
                    sub = _collect_conv_consumers(c_idx)
                    if sub is None:
                        return None
                    result.extend(sub)
                elif isinstance(cm, Concat):
                    cat_srcs = _resolve_sources(cm, c_idx)
                    # Determine exact channel offset(s) of src_idx inside Concat
                    offsets = []
                    cur_off = 0
                    for cs in cat_srcs:
                        if cs == src_idx:
                            offsets.append(cur_off)
                        cur_off += layer_chs[cs]
                    if not offsets:
                        return None
                    # Every consumer of Concat must be a RepC3 (with Conv cv1 & cv2)
                    for cc_idx in consumers[c_idx]:
                        ccm = layers[cc_idx]
                        if _is_protected_layer(ccm) or not isinstance(ccm, RepC3):
                            return None
                        for off in offsets:
                            result.append(InOp(ccm.cv1, 'conv', off))
                            result.append(InOp(ccm.cv2, 'conv', off))
                else:
                    return None
            return result if result else None

        # Only consider Neck Conv layers (idx > max backbone Blocks idx)
        bb_max = max((i for i, m in enumerate(layers) if isinstance(m, Blocks)), default=7)
        for i, m in enumerate(layers):
            if i <= bb_max or not isinstance(m, Conv):
                continue
            # Ensure output is never sent to any protected module (AIFI, IASFFM, Decoder, P4CGF...)
            c_ops = _collect_conv_consumers(i)
            if c_ops is not None:
                groups.append(DepGroup(
                    name=f'neck.L{i}.conv',
                    kind='G5_neck_conv',
                    layer_idx=i,
                    orig_channels=int(m.conv.out_channels),
                    out_ops=[OutOp(m, 'conv', 'bn')],
                    in_ops=c_ops,
                ))

    return groups


def _profile_conv_linear_shapes(model: RTDETRDetectionModel, imgsz: int = 640) -> Tuple[Dict[int, Tuple[int, int]], float]:
    """Run one eval forward pass on unfused model to record spatial (H_out, W_out) of every Conv2d
    and total fused-equivalent Conv+Linear FLOPs (excluding RepConv.conv2 which merges into conv1)."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    was_training = model.training
    model.eval()

    # Identify all RepConv.conv2.conv modules so they are excluded from fused FLOPs
    rep_conv2_ids = set()
    for mod in model.modules():
        if isinstance(mod, RepConv) and hasattr(mod, 'conv2') and hasattr(mod.conv2, 'conv'):
            rep_conv2_ids.add(id(mod.conv2.conv))

    conv_hw: Dict[int, Tuple[int, int]] = {}
    other_flops = 0.0
    hooks = []

    def _hook(mod, inp, out):
        nonlocal other_flops
        if isinstance(mod, nn.Conv2d):
            if id(mod) in rep_conv2_ids:
                return
            conv_hw[id(mod)] = (int(out.shape[2]), int(out.shape[3]))
        elif isinstance(mod, nn.ConvTranspose2d):
            x = inp[0]
            h, w = int(x.shape[2]), int(x.shape[3])
            other_flops += 2.0 * (mod.in_channels // mod.groups) * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1] * h * w
        elif isinstance(mod, nn.Linear):
            x = inp[0]
            tokens = int(x.numel() // x.shape[-1])
            other_flops += 2.0 * tokens * mod.in_features * mod.out_features

    for sub in model.modules():
        if isinstance(sub, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            hooks.append(sub.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=dtype)
            model(dummy)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return conv_hw, other_flops


def compute_exact_fused_flops(model: RTDETRDetectionModel, imgsz: int = 640) -> Tuple[float, int]:
    """Compute exact fused Conv+Linear FLOPs (in GFLOPs) and unfused parameter count."""
    conv_hw, other_flops = _profile_conv_linear_shapes(model, imgsz=imgsz)
    rep_conv2_ids = {
        id(mod.conv2.conv)
        for mod in model.modules()
        if isinstance(mod, RepConv) and hasattr(mod, 'conv2') and hasattr(mod.conv2, 'conv')
    }
    total = other_flops
    for sub in model.modules():
        if isinstance(sub, nn.Conv2d) and id(sub) not in rep_conv2_ids and id(sub) in conv_hw:
            h, w = conv_hw[id(sub)]
            total += 2.0 * (sub.in_channels // sub.groups) * sub.out_channels * sub.kernel_size[0] * sub.kernel_size[1] * h * w
    params = sum(p.numel() for p in model.parameters())
    return total / 1e9, int(params)


def compute_layer_breakdown(
    model: RTDETRDetectionModel,
    groups: Sequence[DepGroup],
    imgsz: int = 640,
) -> Tuple[List[dict], float]:
    """Compute per-top-level-layer fused GFLOPs, params, and exact prunable FLOPs ratio."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    was_training = model.training
    model.eval()

    rep_conv2_ids = {
        id(mod.conv2.conv)
        for mod in model.modules()
        if isinstance(mod, RepConv) and hasattr(mod, 'conv2') and hasattr(mod.conv2, 'conv')
    }
    touched_conv_ids = set()
    for g in groups:
        for op in g.out_ops:
            touched_conv_ids.add(id(op.conv))
        for op in g.in_ops:
            touched_conv_ids.add(id(op.conv))

    sub_to_layer: Dict[int, int] = {}
    for i, m in enumerate(model.model):
        for sub in m.modules():
            if isinstance(sub, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                sub_to_layer[id(sub)] = i

    layer_flops = [0.0 for _ in range(len(model.model))]
    prunable_flops = 0.0
    hooks = []

    def _hook(mod, inp, out):
        nonlocal prunable_flops
        lidx = sub_to_layer.get(id(mod), -1)
        if lidx < 0:
            return
        if isinstance(mod, nn.Conv2d):
            if id(mod) in rep_conv2_ids:
                return
            h, w = int(out.shape[2]), int(out.shape[3])
            fl = 2.0 * (mod.in_channels // mod.groups) * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1] * h * w
            layer_flops[lidx] += fl
            if id(mod) in touched_conv_ids:
                prunable_flops += fl
        elif isinstance(mod, nn.ConvTranspose2d):
            x = inp[0]
            h, w = int(x.shape[2]), int(x.shape[3])
            fl = 2.0 * (mod.in_channels // mod.groups) * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1] * h * w
            layer_flops[lidx] += fl
        elif isinstance(mod, nn.Linear):
            x = inp[0]
            tokens = int(x.numel() // x.shape[-1])
            fl = 2.0 * tokens * mod.in_features * mod.out_features
            layer_flops[lidx] += fl

    for sub in model.modules():
        if isinstance(sub, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            hooks.append(sub.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=dtype))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    total_flops = max(sum(layer_flops), 1e-12)
    breakdown = []
    for i, m in enumerate(model.model):
        p_cnt = sum(p.numel() for p in m.parameters())
        breakdown.append({
            'layer_idx': i,
            'module': type(m).__name__,
            'protected': _is_protected_layer(m),
            'params': int(p_cnt),
            'fused_gflops': round(layer_flops[i] / 1e9, 5),
            'flops_share_pct': round(100.0 * layer_flops[i] / total_flops, 2),
        })
    return breakdown, round(prunable_flops / total_flops, 4)


def _simulate_fused_flops(
    model: RTDETRDetectionModel,
    groups: Sequence[DepGroup],
    keep_counts: Sequence[int],
    conv_hw: Dict[int, Tuple[int, int]],
    other_flops: float,
) -> float:
    """Fast analytical fused GFLOPs simulation given candidate keep_counts per group (<1 ms)."""
    rep_conv2_ids = {
        id(mod.conv2.conv)
        for mod in model.modules()
        if isinstance(mod, RepConv) and hasattr(mod, 'conv2') and hasattr(mod.conv2, 'conv')
    }
    out_override: Dict[int, int] = {}
    in_delta: Dict[int, int] = {}

    for g, k in zip(groups, keep_counts):
        delta = g.orig_channels - k
        for op in g.out_ops:
            out_override[id(op.conv)] = k
        for op in g.in_ops:
            cid = id(op.conv)
            in_delta[cid] = in_delta.get(cid, 0) + delta

    total = other_flops
    for sub in model.modules():
        if isinstance(sub, nn.Conv2d) and id(sub) not in rep_conv2_ids and id(sub) in conv_hw:
            cid = id(sub)
            c_out = out_override.get(cid, int(sub.out_channels))
            c_in = int(sub.in_channels) - in_delta.get(cid, 0)
            h, w = conv_hw[cid]
            total += 2.0 * (c_in // sub.groups) * c_out * sub.kernel_size[0] * sub.kernel_size[1] * h * w
    return total / 1e9


def get_alignment_spec(orig_channels: int, align_mode: str) -> Tuple[int, int]:
    """Return (round_to, min_channels) for a group based on hardware alignment mode.

    - `none`: round_to=1 (unaligned ablation control)
    - `align8`: round_to=8 (minimum joint GPU DP4A-4 + CPU AVX2-8 floor)
    - `align16`: round_to=16
    - `tiered_16_32` (default): 16 for shallow (C<=64), 32 for mid/deep (C>=128)
      Simultaneously aligns GTX 1660S 4-wide/32-wide INT8, crosses 64-wide Tile steps,
      and satisfies Intel i7-10870H AVX2 8/16 SIMD vectorization.
    """
    if align_mode == 'none':
        return 1, max(8, int(round(orig_channels * 0.25)))
    if align_mode == 'align8':
        rt = 8
        mn = max(rt, (int(orig_channels * 0.25) // rt) * rt)
        return rt, min(mn, orig_channels)
    if align_mode == 'align16':
        rt = 16
        mn = max(rt, (int(orig_channels * 0.25) // rt) * rt)
        return rt, min(mn, orig_channels)
    if align_mode == 'tiered_16_32':
        rt = 16 if orig_channels <= 64 else 32
        mn = max(rt, (int(orig_channels * 0.25) // rt) * rt)
        return rt, min(mn, orig_channels)
    raise ValueError(f'Unsupported align_mode: {align_mode}')


def _round_keep(raw_keep: int, orig_c: int, round_to: int, min_ch: int) -> int:
    if round_to <= 1:
        return max(min_ch, min(orig_c, raw_keep))
    rounded = int(round(raw_keep / round_to) * round_to)
    rounded = max(min_ch, min(orig_c, rounded))
    return rounded


def _compute_group_raw_scores(
    groups: Sequence[DepGroup],
    criterion: str,
    taylor_accum: Optional[Dict[int, torch.Tensor]] = None,
) -> List[torch.Tensor]:
    """Compute per-group channel importance vectors (shape [orig_channels], higher = more important)."""
    scores: List[torch.Tensor] = []
    eps = 1e-12

    for g in groups:
        c = g.orig_channels
        if criterion == 'l1':
            s = torch.zeros(c, dtype=torch.float64)
            n_terms = 0
            for op in g.out_ops:
                w = op.conv.weight.detach().float().cpu()
                s += w.abs().mean(dim=(1, 2, 3)).double()
                n_terms += 1
            for op in g.in_ops:
                w = op.conv.weight.detach().float().cpu()[:, op.offset:op.offset + c]
                s += w.abs().mean(dim=(0, 2, 3)).double()
                n_terms += 1
            s = s / max(n_terms, 1)
            scores.append(s)

        elif criterion == 'lamp':
            energy = torch.zeros(c, dtype=torch.float64)
            for op in g.out_ops:
                w = op.conv.weight.detach().float().cpu()
                energy += w.pow(2).sum(dim=(1, 2, 3)).double()
            for op in g.in_ops:
                w = op.conv.weight.detach().float().cpu()[:, op.offset:op.offset + c]
                energy += w.pow(2).sum(dim=(0, 2, 3)).double()
            # Layer-Adaptive Magnitude Pruning (LAMP) cumulative descending normalization
            order = torch.argsort(energy, descending=True)
            sorted_e = energy[order]
            cumsum_e = torch.cumsum(sorted_e, dim=0).clamp(min=eps)
            lamp_sorted = sorted_e / cumsum_e
            s = torch.zeros_like(energy)
            s[order] = lamp_sorted
            scores.append(s)

        elif criterion == 'taylor':
            if taylor_accum is None:
                raise ValueError('taylor_accum is required for criterion="taylor"')
            sal = torch.zeros(c, dtype=torch.float64)
            for op in g.out_ops:
                wid = id(op.conv.weight)
                if wid in taylor_accum:
                    sal += taylor_accum[wid].sum(dim=(1, 2, 3)).double()
                bn = op.bn
                if bn is not None and bn.weight is not None and id(bn.weight) in taylor_accum:
                    sal += taylor_accum[id(bn.weight)].double()
            for op in g.in_ops:
                wid = id(op.conv.weight)
                if wid in taylor_accum:
                    sal += taylor_accum[wid][:, op.offset:op.offset + c].sum(dim=(0, 2, 3)).double()
            for bn_parent, bn_attr in g.extra_bns:
                bn_mod = getattr(bn_parent, bn_attr, None)
                if isinstance(bn_mod, nn.BatchNorm2d) and bn_mod.weight is not None and id(bn_mod.weight) in taylor_accum:
                    sal += taylor_accum[id(bn_mod.weight)].double()
            # Group-level LAMP-style cumulative normalization makes Taylor scores comparable across depths
            # and guarantees top channels per group stay near 1.0 (layer-collapse-proof).
            order = torch.argsort(sal, descending=True)
            sorted_s = sal[order]
            cumsum_s = torch.cumsum(sorted_s, dim=0).clamp(min=eps)
            norm_sorted = sorted_s / cumsum_s
            s = torch.zeros_like(sal)
            s[order] = norm_sorted
            scores.append(s)

        else:
            raise ValueError(f'Unsupported criterion: {criterion}')

    return scores


def accumulate_taylor_importance(model, dataloader, max_batches=64, device=None):
    """Enable gradients on stripped weights and restore the source BN state after scoring."""
    if device is not None:
        model.to(device)
    flags = [p.requires_grad for p in model.parameters()]
    buffers = [(b, b.clone()) for name, b in model.named_buffers()
               if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
    training = model.training
    try:
        model.requires_grad_(True)
        scores = _taylor_scores(model, dataloader, max_batches, device)
        if not scores or not all(torch.isfinite(v).all() for v in scores.values()):
            raise ValueError('Invalid Taylor scores')
        return scores
    finally:
        model.zero_grad(set_to_none=True)
        model.train(training)
        for param, flag in zip(model.parameters(), flags):
            param.requires_grad_(flag)
        for buf, saved in buffers:
            buf.copy_(saved)


def _taylor_scores(
    model: RTDETRDetectionModel,
    dataloader,
    max_batches: int = 64,
    device: Optional[torch.device] = None,
) -> Dict[int, torch.Tensor]:
    """Accumulate first-order Taylor saliency |w * dL_det/dw| on train batches only.

    Guard: skips single-image batches (bs < 2) to prevent BatchNorm2d crash on 3105 % 8 == 1.
    """
    dev = device or next(model.parameters()).device
    if not hasattr(model, 'nc'):
        model.nc = int(model.model[-1].nc)
    model.to(dev)
    was_training = model.training
    model.train()

    accum: Dict[int, torch.Tensor] = {}
    used_batches = 0

    for batch in dataloader:
        if used_batches >= max_batches:
            break
        imgs = batch['img']
        if imgs.shape[0] < 2:
            continue
        batch_dev = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                if k == 'img':
                    batch_dev[k] = v.to(dev, non_blocking=True).float() / (255.0 if v.dtype == torch.uint8 else 1.0)
                else:
                    batch_dev[k] = v.to(dev, non_blocking=True)
            else:
                batch_dev[k] = v

        model.zero_grad(set_to_none=True)
        loss, _ = model(batch_dev)
        if not torch.isfinite(loss):
            continue
        loss.backward()

        for p in model.parameters():
            if p.grad is None:
                continue
            sal = (p.detach() * p.grad.detach()).abs().float().cpu()
            pid = id(p)
            if pid not in accum:
                accum[pid] = sal
            else:
                accum[pid] += sal
        used_batches += 1

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    if used_batches == 0:
        raise RuntimeError('Taylor accumulation processed 0 valid batches (check dataloader and bs >= 2).')
    for pid in accum:
        accum[pid] /= float(used_batches)
    return accum


def _select_keep_counts_for_flops(
    model: RTDETRDetectionModel,
    groups: Sequence[DepGroup],
    group_scores: Sequence[torch.Tensor],
    target_flops_drop: float,
    align_mode: str,
    imgsz: int = 640,
) -> Tuple[List[int], float, float]:
    """Binary-search global threshold on group scores to hit target fused FLOPs drop under alignment."""
    conv_hw, other_flops = _profile_conv_linear_shapes(model, imgsz=imgsz)
    base_gflops = _simulate_fused_flops(
        model, groups, [g.orig_channels for g in groups], conv_hw, other_flops
    )
    target_gflops = base_gflops * (1.0 - float(target_flops_drop))

    align_specs = [get_alignment_spec(g.orig_channels, align_mode) for g in groups]

    # Flatten all candidate score thresholds
    all_vals = torch.cat([s.flatten() for s in group_scores]).sort().values
    lo = float(all_vals[0].item()) - 1e-12
    hi = float(all_vals[-1].item()) + 1e-12

    def _counts_at(thresh: float) -> List[int]:
        ks = []
        for g, s, (rt, mn) in zip(groups, group_scores, align_specs):
            raw_k = int((s > thresh).sum().item())
            ks.append(_round_keep(raw_k, g.orig_channels, rt, mn))
        return ks

    best_ks = [g.orig_channels for g in groups]
    best_gflops = base_gflops
    best_err = abs(best_gflops - target_gflops)

    # Coarse + fine binary search (higher threshold -> fewer channels -> lower FLOPs)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        ks = _counts_at(mid)
        gf = _simulate_fused_flops(model, groups, ks, conv_hw, other_flops)
        err = abs(gf - target_gflops)
        if err < best_err:
            best_err = err
            best_ks = ks
            best_gflops = gf
        if gf > target_gflops:
            lo = mid
        else:
            hi = mid

    # Greedy single-step alignment refinement (handles discrete 16/32 step jumps cleanly)
    for _ in range(32):
        if abs(best_gflops - target_gflops) / base_gflops <= 0.004:
            break
        need_lower = best_gflops > target_gflops
        improved = False
        best_cand = None
        for idx, (g, s, (rt, mn)) in enumerate(zip(groups, group_scores, align_specs)):
            cur_k = best_ks[idx]
            step = max(rt, 1)
            new_k = (cur_k - step) if need_lower else (cur_k + step)
            if new_k < mn or new_k > g.orig_channels:
                continue
            cand_ks = list(best_ks)
            cand_ks[idx] = new_k
            cand_gf = _simulate_fused_flops(model, groups, cand_ks, conv_hw, other_flops)
            cand_err = abs(cand_gf - target_gflops)
            if cand_err < best_err - 1e-9:
                # Score cost: prefer cutting lowest-importance boundary channels or restoring highest
                s_sorted = torch.sort(s, descending=True).values
                boundary_score = float(s_sorted[new_k - 1].item()) if need_lower else -float(s_sorted[cur_k].item())
                key = (cand_err, boundary_score)
                if best_cand is None or key < best_cand[0]:
                    best_cand = (key, cand_ks, cand_gf, cand_err)
        if best_cand is not None:
            _, best_ks, best_gflops, best_err = best_cand
            improved = True
        if not improved:
            break

    return best_ks, base_gflops, best_gflops


def _slice_conv_out(conv: nn.Conv2d, keep_idx: torch.Tensor) -> nn.Conv2d:
    new_out = int(keep_idx.numel())
    new_conv = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=new_out,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    idx = keep_idx.to(conv.weight.device)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.index_select(0, idx))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias.index_select(0, idx))
    return new_conv


def _slice_bn(bn: nn.BatchNorm2d, keep_idx: torch.Tensor) -> nn.BatchNorm2d:
    new_num = int(keep_idx.numel())
    new_bn = nn.BatchNorm2d(
        num_features=new_num,
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
    ).to(device=bn.weight.device if bn.weight is not None else bn.running_mean.device,
         dtype=bn.weight.dtype if bn.weight is not None else bn.running_mean.dtype)
    idx = keep_idx.to(new_bn.weight.device if new_bn.weight is not None else new_bn.running_mean.device)
    with torch.no_grad():
        if bn.affine:
            new_bn.weight.copy_(bn.weight.index_select(0, idx))
            new_bn.bias.copy_(bn.bias.index_select(0, idx))
        if bn.track_running_stats:
            new_bn.running_mean.copy_(bn.running_mean.index_select(0, idx))
            new_bn.running_var.copy_(bn.running_var.index_select(0, idx))
            new_bn.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new_bn


def _slice_conv_in(conv: nn.Conv2d, keep_in_idx: torch.Tensor) -> nn.Conv2d:
    new_in = int(keep_in_idx.numel())
    new_conv = nn.Conv2d(
        in_channels=new_in,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    idx = keep_in_idx.to(conv.weight.device)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.index_select(1, idx))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


def strip_train_aux(student):
    """Call only on a private copy, before Taylor gradients or parameter counting."""
    head = student.model[-1]
    count = sum(p.numel() for p in student.parameters())
    for key in ('o2m', 'coms'):
        if hasattr(head, key):
            delattr(head, key)
    head.o2m_num_queries = 0
    head.o2m_active = head.coms_enabled = False
    head._last_eval_coms_logits = None
    student.ch3_o2m_weight = student.ch3_coms_weight = 0.0
    if hasattr(student, 'criterion'):
        del student.criterion
    assert not any('.o2m.' in k or '.coms.' in k for k in student.state_dict())
    return count - sum(p.numel() for p in student.parameters())


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32


def apply_structural_pruning(
    model: RTDETRDetectionModel,
    criterion: str = 'lamp',
    target_flops_drop: float = 0.30,
    align_mode: str = 'tiered_16_32',
    include_neck_convs: bool = False,
    taylor_accum: Optional[Dict[int, torch.Tensor]] = None,
    imgsz: int = 640,
) -> Tuple[RTDETRDetectionModel, dict]:
    """Return a newly pruned FP32 RTDETRDetectionModel copy and detailed pruning report."""
    strict_fp32()
    # Compute scores on original model (so parameter ids match taylor_accum)
    orig_groups = discover_prunable_groups(model, include_neck_convs=include_neck_convs)
    base_layer_breakdown, prunable_flops_ratio = compute_layer_breakdown(model, orig_groups, imgsz=imgsz)
    group_scores = _compute_group_raw_scores(orig_groups, criterion=criterion, taylor_accum=taylor_accum)
    keep_counts, base_gflops, sim_gflops = _select_keep_counts_for_flops(
        model, orig_groups, group_scores, target_flops_drop=target_flops_drop, align_mode=align_mode, imgsz=imgsz
    )
    base_params = sum(p.numel() for p in model.parameters())

    # Work on a clean FP32 deepcopy so teacher/source model is never mutated
    pruned = deepcopy(model).float()
    pruned_groups = discover_prunable_groups(pruned, include_neck_convs=include_neck_convs)
    assert len(pruned_groups) == len(orig_groups), 'Group discovery mismatch after deepcopy'

    # Record per-conv input keep masks keyed by stable (id(parent), conv_attr) — NEVER id(conv),
    # because out_ops slicing replaces nn.Conv2d instances and CPython can reuse freed memory addresses!
    conv_in_masks: Dict[Tuple[int, str], Tuple[nn.Module, str, torch.Tensor]] = {}
    group_reports = []

    for g, s, k in zip(pruned_groups, group_scores, keep_counts):
        # Preserve ascending channel order for clean memory access
        keep_idx = torch.sort(torch.topk(s, k=k, largest=True).indices).values.long()
        for op in g.out_ops:
            setattr(op.parent, op.conv_attr, _slice_conv_out(op.conv, keep_idx))
            if op.bn is not None and op.bn_attr is not None:
                setattr(op.parent, op.bn_attr, _slice_bn(op.bn, keep_idx))
        for bn_parent, bn_attr in g.extra_bns:
            bn_mod = getattr(bn_parent, bn_attr, None)
            if isinstance(bn_mod, nn.BatchNorm2d):
                setattr(bn_parent, bn_attr, _slice_bn(bn_mod, keep_idx))
        for op in g.in_ops:
            conv = op.conv
            ckey = (id(op.parent), op.conv_attr)
            if ckey not in conv_in_masks:
                mask = torch.ones(conv.in_channels, dtype=torch.bool)
                conv_in_masks[ckey] = (op.parent, op.conv_attr, mask)
            _, _, mask = conv_in_masks[ckey]
            mask[op.offset:op.offset + g.orig_channels] = False
            mask[op.offset + keep_idx] = True

        rt, mn = get_alignment_spec(g.orig_channels, align_mode)
        group_reports.append({
            'name': g.name,
            'kind': g.kind,
            'layer_idx': g.layer_idx,
            'orig_channels': g.orig_channels,
            'pruned_channels': int(k),
            'kept_ratio': round(k / g.orig_channels, 4),
            'round_to': rt,
            'aligned_4': (k % 4 == 0),
            'aligned_8': (k % 8 == 0),
            'aligned_16': (k % 16 == 0),
            'aligned_32': (k % 32 == 0),
        })

    # Apply aggregated input-channel slicing
    for _, (parent, conv_attr, mask) in conv_in_masks.items():
        conv = getattr(parent, conv_attr)
        keep_in = torch.nonzero(mask, as_tuple=False).view(-1).long()
        setattr(parent, conv_attr, _slice_conv_in(conv, keep_in))

    # Synchronize RepConv.c1 and RepConv.c2 integer attributes (prevent fuse() / serialization mismatch)
    for g, k in zip(pruned_groups, keep_counts):
        for rc in g.repconv_sync:
            rc.c1 = int(rc.conv1.conv.in_channels)
            rc.c2 = int(rc.conv1.conv.out_channels)
            assert rc.c1 == k and rc.c2 == k, f'RepConv sync mismatch: {rc.c1}/{rc.c2} vs {k}'

    # Mandatory post-pruning self-verification (forward finite, fuse equivalence, 256-dim protection)
    verify_info = verify_pruned_model(pruned, imgsz=imgsz)
    pruned_gflops, pruned_params = compute_exact_fused_flops(pruned, imgsz=imgsz)
    pruned_layer_breakdown, _ = compute_layer_breakdown(pruned, [], imgsz=imgsz)
    merged_layers = []
    for b_row, p_row in zip(base_layer_breakdown, pruned_layer_breakdown):
        merged_layers.append({
            'layer_idx': b_row['layer_idx'],
            'module': b_row['module'],
            'protected': b_row['protected'],
            'base_params': b_row['params'],
            'pruned_params': p_row['params'],
            'base_fused_gflops': b_row['fused_gflops'],
            'pruned_fused_gflops': p_row['fused_gflops'],
            'base_flops_share_pct': b_row['flops_share_pct'],
        })

    report = {
        'criterion': criterion,
        'target_flops_drop': float(target_flops_drop),
        'align_mode': align_mode,
        'include_neck_convs': bool(include_neck_convs),
        'imgsz': int(imgsz),
        'prunable_flops_ratio': float(prunable_flops_ratio),
        'base_fused_gflops': round(base_gflops, 4),
        'sim_fused_gflops': round(sim_gflops, 4),
        'pruned_fused_gflops': round(pruned_gflops, 4),
        'actual_flops_drop': round(1.0 - pruned_gflops / base_gflops, 4),
        'base_params': int(base_params),
        'pruned_params': int(pruned_params),
        'actual_params_drop': round(1.0 - pruned_params / base_params, 4),
        'num_groups': len(group_reports),
        'all_aligned_8': all(r['aligned_8'] for r in group_reports),
        'deep_aligned_32': all(r['aligned_32'] for r in group_reports if r['orig_channels'] >= 128),
        'verification': verify_info,
        'groups': group_reports,
        'layer_breakdown': merged_layers,
    }
    return pruned, report


def verify_pruned_model(model: RTDETRDetectionModel, imgsz: int = 640) -> dict:
    """Run mandatory structural, numerical, fuse()-equivalence, and 256-dim boundary assertions."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    # 1. Verify RepConv c1/c2 sync
    for name, mod in model.named_modules():
        if isinstance(mod, RepConv) and hasattr(mod, 'conv1'):
            if mod.c1 != mod.conv1.conv.in_channels or mod.c2 != mod.conv1.conv.out_channels:
                raise AssertionError(f'RepConv {name} stale c1/c2: ({mod.c1},{mod.c2}) vs ({mod.conv1.conv.in_channels},{mod.conv1.conv.out_channels})')

    # 2. Verify all protected 256-dim interfaces remain intact
    decoder = model.model[-1]
    assert isinstance(decoder, RTDETRDecoder), f'Expected RTDETRDecoder at model[-1], got {type(decoder)}'
    for idx, proj in enumerate(decoder.input_proj):
        assert proj[0].in_channels == 256 and proj[0].out_channels == 256, \
            f'Decoder input_proj[{idx}] violated 256-dim interface: {proj[0].in_channels}->{proj[0].out_channels}'

    for m in model.model:
        cname = type(m).__name__
        if cname == 'IASFFM':
            assert m.channels == 256 and m.haar_weight.shape == (1024, 1, 2, 2), 'IASFFM 256-dim contract broken'
        elif cname in ('AIFI', 'HiLoAIFI'):
            if hasattr(m, 'fc1'):
                assert m.fc1.in_features == 256, f'{cname} in_features != 256'

    # 3. Verify unfused forward & fused forward exact equivalence across all Conv/BN/RepConv layers
    # (measured at Decoder._get_encoder_input output `feats`, covering 100% of fused layers while
    # avoiding non-deterministic topk(300) tie-swaps on untrained random weights).
    def _extract_encoder_feats(m_eval: RTDETRDetectionModel, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ys = []
        cur = inp
        for layer in m_eval.model[:-1]:
            if layer.f != -1:
                cur = ys[layer.f] if isinstance(layer.f, int) else [cur if j == -1 else ys[j] for j in layer.f]
            cur = layer(cur)
            ys.append(cur if layer.i in m_eval.save else None)
        hd = m_eval.model[-1]
        neck = [ys[j] for j in hd.f]
        enc_feats, _ = hd._get_encoder_input(neck)
        out = hd(neck)
        pred = out[0] if isinstance(out, tuple) else out
        return enc_feats, pred

    x = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.float32)
    with torch.no_grad():
        feats_unfused, y_unfused = _extract_encoder_feats(model, x)
        assert torch.isfinite(feats_unfused).all() and torch.isfinite(y_unfused).all(), 'Unfused pruned forward produced NaN/Inf'

        fused = deepcopy(model).eval().fuse(verbose=False)
        feats_fused, y_fused = _extract_encoder_feats(fused, x)
        assert torch.isfinite(feats_fused).all() and torch.isfinite(y_fused).all(), 'Fused pruned forward produced NaN/Inf'
        assert y_fused.shape == y_unfused.shape, f'Fused output shape mismatch: {y_fused.shape} vs {y_unfused.shape}'
        max_fuse_diff = float((feats_unfused - feats_fused).abs().max().item())
        assert max_fuse_diff < 1e-4, f'Unfused vs fused pre-topk feature max diff too large: {max_fuse_diff:.3e}'

    model.train(was_training)
    return {
        'output_shape': list(y_unfused.shape),
        'finite': True,
        'fuse_max_abs_diff': max_fuse_diff,
        'protected_interfaces_256_ok': True,
    }


def save_pruned_checkpoint_fp32(
    pruned_model: RTDETRDetectionModel,
    output_path: Path,
    report: dict,
    source_ckpt: Optional[dict] = None,
) -> Path:
    """Save pruned RTDETRDetectionModel strictly in FP32 (NEVER .half()) with provenance report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_model = deepcopy(pruned_model).cpu().float()
    for p in clean_model.parameters():
        p.requires_grad_(True)
    ckpt = {
        'epoch': -1,
        'best_fitness': None,
        'model': clean_model,
        'ema': None,
        'updates': None,
        'optimizer': None,
        'train_args': source_ckpt['train_args'] if (isinstance(source_ckpt, dict) and isinstance(source_ckpt.get('train_args'), dict)) else {},
        'ch4_pruning_report': report,
    }
    torch.save(ckpt, output_path)
    report_path = output_path.with_suffix('.pruning.json')
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return output_path


def load_source_model_fp32(weights_path: Path) -> Tuple[RTDETRDetectionModel, dict]:
    """Load an existing RT-DETR checkpoint cleanly as FP32 unfused RTDETRDetectionModel."""
    ckpt, _ = torch_safe_load(str(weights_path))
    model = (ckpt.get('ema') or ckpt['model']).float()
    if model.is_fused():
        raise RuntimeError(f'{weights_path} is already fused; pruning requires an unfused training checkpoint.')
    return model, ckpt


def export_skeleton_onnx(pruned_pt: Path, imgsz: int = 640, opset: int = 16, simplify: bool = False) -> Path:
    """Export static FP32 ONNX skeleton for 2-minute IPC hardware speed gating before distillation."""
    from ultralytics import RTDETR
    model = RTDETR(str(pruned_pt))
    out = model.export(format='onnx', imgsz=imgsz, batch=1, opset=opset, simplify=simplify, dynamic=False)
    return Path(out)


def main() -> None:
    parser = argparse.ArgumentParser(description='Chapter 4 hardware-aligned coupled structural pruner.')
    parser.add_argument('--weights', required=True, help='Source unfused FP32/FP16 .pt checkpoint')
    parser.add_argument('--output', required=True, help='Output pruned FP32 .pt path')
    parser.add_argument('--criterion', choices=('l1', 'lamp', 'taylor'), default='lamp')
    parser.add_argument('--target-flops-drop', type=float, default=0.30)
    parser.add_argument('--align-mode', choices=('none', 'align8', 'align16', 'tiered_16_32'), default='tiered_16_32')
    parser.add_argument('--include-neck-convs', action='store_true', help='Also prune optional G5 Neck non-interface convs')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--data', default=None, help='Dataset YAML (required only when --criterion taylor)')
    parser.add_argument('--taylor-batches', type=int, default=64)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--strip-train-aux', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--export-skeleton-onnx', action='store_true', help='Also export static FP32 skeleton ONNX')
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--simplify', action='store_true')
    args = parser.parse_args()

    strict_fp32()
    model, ckpt = load_source_model_fp32(Path(args.weights))
    model = deepcopy(model).float()
    removed = strip_train_aux(model) if args.strip_train_aux else 0
    dev = torch.device(f'cuda:{args.device}' if str(args.device).isdigit() and torch.cuda.is_available() else str(args.device))
    model.to(dev)

    taylor_accum = None
    torch.manual_seed(0)
    if args.criterion == 'taylor':
        if not args.data:
            raise ValueError('--data <dataset.yaml> is required for --criterion taylor')
        from ultralytics.cfg import get_cfg
        from ultralytics.data.build import build_dataloader
        from ultralytics.data.utils import check_det_dataset
        from ultralytics.models.rtdetr.val import RTDETRDataset
        data_dict = check_det_dataset(args.data)
        hyp = get_cfg()
        hyp.mosaic = 0.0
        hyp.mixup = 0.0
        dataset = RTDETRDataset(
            img_path=data_dict['train'],
            imgsz=args.imgsz,
            batch_size=args.batch,
            augment=False,
            hyp=hyp,
            rect=False,
            cache=None,
            data=data_dict,
        )
        # drop_last=True avoids 3105 % 8 == 1 single-image BatchNorm crash
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=True,
            num_workers=0,
            collate_fn=getattr(dataset, 'collate_fn', None),
            drop_last=True,
        )
        taylor_accum = accumulate_taylor_importance(model, loader, max_batches=args.taylor_batches, device=dev)

    pruned, report = apply_structural_pruning(
        model=model,
        criterion=args.criterion,
        target_flops_drop=args.target_flops_drop,
        align_mode=args.align_mode,
        include_neck_convs=args.include_neck_convs,
        taylor_accum=taylor_accum,
        imgsz=args.imgsz,
    )
    report.update(stripped_aux_params=removed, strip_train_aux=args.strip_train_aux,
                  taylor_batches=args.taylor_batches if args.criterion == 'taylor' else 0)
    out_pt = save_pruned_checkpoint_fp32(pruned, Path(args.output), report, source_ckpt=ckpt)
    print(json.dumps({
        'saved_pt': str(out_pt),
        'imgsz': report['imgsz'],
        'prunable_flops_ratio': report['prunable_flops_ratio'],
        'base_fused_gflops': report['base_fused_gflops'],
        'pruned_fused_gflops': report['pruned_fused_gflops'],
        'actual_flops_drop': report['actual_flops_drop'],
        'base_params': report['base_params'],
        'pruned_params': report['pruned_params'],
        'actual_params_drop': report['actual_params_drop'],
        'all_aligned_8': report['all_aligned_8'],
        'deep_aligned_32': report['deep_aligned_32'],
        'verification': report['verification'],
    }, ensure_ascii=False, indent=2))

    if args.export_skeleton_onnx:
        onnx_path = export_skeleton_onnx(out_pt, imgsz=args.imgsz, opset=args.opset, simplify=args.simplify)
        print(f'Skeleton ONNX exported: {onnx_path}')


if __name__ == '__main__':
    main()
