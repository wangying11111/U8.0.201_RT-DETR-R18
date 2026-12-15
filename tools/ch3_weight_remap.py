"""Exact semantic layer-index pretrained weight remapping for Chapter 3 RT-DETR-R18 variants.

Prevents silent partial loading when inserting IASFFM / DySample / EMA shifts downstream layer indices.
Every variant MUST transfer all 524/524 compatible pretrained tensors from weights/rtdetr-r18.pt
(skipping ONLY the 9 nc-dependent classification head tensors and newly added module parameters).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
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
}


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
    skipped_nc_head = []
    new_module_keys = []
    unexpected_missing = []
    shape_mismatches = []

    target_nc = int(getattr(target_model.model[spec.decoder_idx], 'nc', -1))
    nc_skip_set = set(EXPECTED_NC_SKIP_SUFFIXES)

    for tgt_key, tgt_tensor in tgt_sd.items():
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

    if strict_verify:
        if unexpected_missing:
            raise RuntimeError(f'Unexpected missing keys during remapping ({variant_name}): {unexpected_missing[:10]}')
        if shape_mismatches:
            raise RuntimeError(f'Shape mismatches during remapping ({variant_name}): {shape_mismatches[:10]}')
        expected_tx = EXPECTED_BASELINE_TOTAL_ITEMS if target_nc == 80 else EXPECTED_TRANSFERRED_ITEMS
        used_keys = [src for src, _ in transferred_pairs]
        remaining = set(src_sd) - set(used_keys)
        expected_remaining = {f'model.26.{suffix}' for suffix in nc_skip_set} if target_nc != 80 else set()
        if len(used_keys) != len(set(used_keys)) or remaining != expected_remaining:
            raise RuntimeError(f'Incomplete or duplicated source mapping for {variant_name}: {remaining}')
        expected_nc_skips = 0 if target_nc == 80 else len(EXPECTED_NC_SKIP_SUFFIXES)
        if len(transferred) != expected_tx:
            raise RuntimeError(
                f'Expected exactly {expected_tx} transferred pretrained items for {variant_name} (nc={target_nc}), '
                f'got {len(transferred)}'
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
        expected_missing_set = set(new_module_keys) | {k for k, _, _ in skipped_nc_head}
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
        'transferred_count': len(transferred),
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
