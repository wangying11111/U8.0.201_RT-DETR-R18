"""Mandatory 6-point pre-flight verification suite for Chapter 3 RT-DETR-R18 modifications.

Verifies:
  1. Orthogonal Haar DWT/IDWT reconstruction error < 1e-5 (both even 80x80 and odd 81x81)
  2. IASFFM zero-init strict identity, DySample zero-offset == F.interpolate(bilinear),
     and EMA exact equivalence against AdaptiveAvgPool2d reference
  3. All 6 model YAMLs build cleanly, run train & eval forward passes at 640x640,
     report exact parameter counts & GFLOPs
  4. Strict semantic layer-index weight remapping transfers 524/524 compatible pretrained tensors
     and skips ONLY the 9 nc-dependent head tensors + registered new module parameters
  5. Simulates ultralytics/engine/trainer.py (lines 218-230) auto-unfreeze loop + ModelEMA update
     + 2 real backward optimizer steps: asserts haar_weight & init_pos are NEVER unfrozen, NEVER
     drift, all new module parameters receive valid finite non-zero gradients, and zero NaNs occur
  6. BaseModel.fuse() safety + optional static 640x640 ONNX export smoke check (--check-onnx)
"""
from __future__ import annotations

import argparse
import io
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.ch3_weight_remap import VARIANT_REGISTRY, load_remapped_r18_weights
from ultralytics.nn.modules.ch3_modules import DySample, EMA, IASFFM
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import ModelEMA, get_flops, get_num_params


class _RefEMA(nn.Module):
    """Original ICASSP 2023 AdaptiveAvgPool2d EMA for exact numerical equivalence testing."""

    def __init__(self, channels: int, factor: int = 32):
        super().__init__()
        self.groups = factor
        c_g = channels // factor
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(c_g, c_g)
        self.conv1x1 = nn.Conv2d(c_g, c_g, 1, 1, 0)
        self.conv3x3 = nn.Conv2d(c_g, c_g, 3, 1, 1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


def check_1_haar_and_modules() -> None:
    print('\n[Check 1 & 2] Haar orthogonality + IASFFM / DySample / EMA math checks...')
    torch.manual_seed(42)

    # 1a. Haar DWT/IDWT reconstruction error < 1e-5
    mod = IASFFM(256)
    x = torch.randn(2, 256, 80, 80)
    f_ll, f_lh, f_hl, f_hh = mod.dwt(x)
    assert f_ll.shape == (2, 256, 40, 40)
    recon = mod.idwt(f_ll, f_lh, f_hl, f_hh)
    err_recon = (x - recon).abs().max().item()
    assert err_recon < 1e-5, f'Haar reconstruction error too large: {err_recon}'
    # Verify LL = 2 * AvgPool2x2(x)
    err_ll = (f_ll - 2.0 * F.avg_pool2d(x, 2, 2)).abs().max().item()
    assert err_ll < 1e-5, f'Haar LL subband mismatch vs 2*AvgPool: {err_ll}'
    # Verify non-persistent buffer (neither in parameters nor in state_dict)
    assert 'haar_weight' not in dict(mod.named_parameters()), 'haar_weight must NOT be an nn.Parameter!'
    assert 'haar_weight' not in mod.state_dict(), 'haar_weight should be non-persistent buffer!'

    # 1b. IASFFM zero-init identity
    y0 = mod(x)
    err_id = (y0 - x).abs().max().item()
    assert err_id < 1e-5, f'IASFFM zero-init identity failed: {err_id}'
    # Odd spatial size safety
    x_odd = torch.randn(1, 256, 81, 81)
    y_odd = mod(x_odd)
    assert y_odd.shape == x_odd.shape, f'IASFFM odd shape mismatch: {y_odd.shape}'

    odd_padded = F.pad(x_odd, (0, 1, 0, 1), mode='replicate')
    odd_recon = mod.idwt(*mod.dwt(odd_padded))[:, :, :81, :81]
    assert (odd_recon - x_odd).abs().max().item() < 1e-5
    assert (y_odd - x_odd).abs().max().item() < 1e-5

    # 1c. DySample zero-offset == exact F.interpolate(bilinear, align_corners=False)
    dy = DySample(256, scale=2, style='lp', groups=4, dyscope=False)
    with torch.no_grad():
        dy.offset.weight.zero_()
        dy.offset.bias.zero_()
    x_dy = torch.randn(2, 256, 20, 20)
    out_dy = dy(x_dy)
    ref_dy = F.interpolate(x_dy, scale_factor=2, mode='bilinear', align_corners=False)
    err_dy = (out_dy - ref_dy).abs().max().item()
    assert err_dy < 1e-5, f'DySample zero-offset != bilinear interpolate: {err_dy}'
    assert 'init_pos' not in dict(dy.named_parameters()), 'init_pos must NOT be an nn.Parameter!'

    # 1d. EMA exact equivalence with AdaptiveAvgPool2d reference
    ema = EMA(256, factor=32)
    ref_ema = _RefEMA(256, factor=32)
    ref_ema.load_state_dict(ema.state_dict(), strict=True)
    x_ema = torch.randn(2, 256, 40, 40)
    err_ema = (ema(x_ema) - ref_ema(x_ema)).abs().max().item()
    assert err_ema < 1e-6, f'EMA ReduceMean vs AdaptiveAvgPool2d mismatch: {err_ema}'

    print(
        f'  [PASS] Haar recon err={err_recon:.2e}, LL=2*AvgPool err={err_ll:.2e}, '
        f'IASFFM zero-init err={err_id:.2e}, DySample bilinear err={err_dy:.2e}, EMA ref err={err_ema:.2e}'
    )


def check_3_and_4_models_and_remapping(weights_path: Path | None) -> dict[str, RTDETRDetectionModel]:
    print('\n[Check 3 & 4] Building all 6 variants, forward pass (640x640), and strict 524/524 weight remapping...')
    if weights_path is None or not weights_path.is_file():
        raise FileNotFoundError(f'Real pretrained weights required: {weights_path}')
    source_weights = weights_path
    print(f'  Using real pretrained checkpoint: {weights_path}')

    torch.manual_seed(0)
    dummy = torch.randn(1, 3, 640, 640)
    models = {}
    print(f'  {"Variant":<15} {"Layers":>6} {"Params":>11} {"GFLOPs":>8} {"Tx/533":>8} {"OutShape":>18}')
    for vname, spec in VARIANT_REGISTRY.items():
        m = RTDETRDetectionModel(str(spec.yaml_path), nc=3, verbose=False)
        report = load_remapped_r18_weights(m, source_weights, vname, strict_verify=True, verbose=False)
        m.eval()
        with torch.no_grad():
            y, _ = m(dummy)
        assert y.shape == (1, 300, 7), f'{vname} unexpected output shape: {y.shape}'
        assert torch.isfinite(y).all(), f'{vname} produced non-finite output!'
        n_params = get_num_params(m)
        flops = get_flops(m, imgsz=640)
        print(
            f'  {vname:<15} {len(m.model):>6} {n_params:>11,} {flops:>8.2f} '
            f'{report["transferred_count"]:>4}/533 {str(tuple(y.shape)):>18}'
        )
        training_copy = deepcopy(m).train()
        with torch.no_grad():
            train_output = training_copy(dummy)
            assert all(t.isfinite().all() for t in train_output if torch.is_tensor(t))
        del training_copy, train_output
        models[vname] = m

    # Verify IASFFM + DySample zero-init survived DetectionModel.__init__ -> initialize_weights()
    full_m = models['adcff_iasffm']
    iasffm = full_m.model[20]
    assert isinstance(iasffm, IASFFM)
    assert iasffm.lf_mlp[-1].weight.abs().max().item() == 0.0, 'initialize_weights overwrote lf_mlp zero init!'
    assert iasffm.hf_eca.weight.abs().max().item() == 0.0, 'initialize_weights overwrote hf_eca zero init!'
    assert iasffm.hf_spatial.weight.abs().max().item() == 0.0, 'initialize_weights overwrote hf_spatial zero init!'
    assert abs(iasffm.res_lambda.item() - 0.1) < 1e-6, f'Unexpected res_lambda={iasffm.res_lambda.item()}'
    print('  [PASS] All 6 variants built, remapped 524/524 exact tensors, and passed 640x640 eval forward.')
    return models


def check_5_trainer_unfreeze_and_backward(full_model: RTDETRDetectionModel) -> None:
    print('\n[Check 5] Simulating trainer.py auto-unfreeze + ModelEMA + 2-step backward on full model (adcff_iasffm)...')
    m = deepcopy(full_model)
    m.nc = 3
    m.train()

    # Simulate exact trainer.py lines 222-230 unfreeze loop
    for k, v in m.named_parameters():
        if not v.requires_grad:
            v.requires_grad = True

    iasffm: IASFFM = m.model[20]
    dy1: DySample = m.model[11]
    haar_before = iasffm.haar_weight.clone()
    init_pos_before = dy1.init_pos.clone()

    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ema_wrapper = ModelEMA(m)

    # Synthetic valid RT-DETR training batch (2 images, 2 boxes each)
    batch = {
        'img': torch.rand(2, 3, 320, 320),
        'cls': torch.tensor([[0.0], [2.0], [1.0], [0.0]]),
        'bboxes': torch.tensor([
            [0.3, 0.3, 0.2, 0.2],
            [0.7, 0.6, 0.15, 0.2],
            [0.4, 0.5, 0.25, 0.25],
            [0.8, 0.2, 0.12, 0.12],
        ]),
        'batch_idx': torch.tensor([0.0, 0.0, 1.0, 1.0]),
    }

    # Run 2 steps so even zero-init downstream layers (lf_mlp[0], res_lambda) receive gradients on step 2
    losses = []
    for step in range(2):
        opt.zero_grad()
        loss, loss_items = m.loss(batch)
        assert torch.isfinite(loss), f'Step {step} loss is non-finite: {loss}'
        loss.backward()
        if step == 1:
            new_indices = (11, 16, 20, 22, 26)
            for idx in new_indices:
                for pname, p in m.model[idx].named_parameters():
                    assert p.grad is not None, f'No gradient on model.{idx}.{pname}'
                    assert torch.isfinite(p.grad).all(), f'Non-finite gradient on model.{idx}.{pname}'
                    assert p.grad.abs().sum().item() > 0.0, f'Zero gradient on model.{idx}.{pname} at step 2!'
        opt.step()
        ema_wrapper.update(m)
        losses.append(float(loss.detach()))

    assert torch.equal(iasffm.haar_weight, haar_before), 'haar_weight mutated during training!'
    assert torch.equal(ema_wrapper.ema.model[20].haar_weight, haar_before), 'EMA haar_weight drifted!'
    assert torch.equal(dy1.init_pos, init_pos_before), 'DySample init_pos mutated during training!'
    # Check 7: Verify Ch3RTDETRTrainer optimizer builder (uniform and differential backbone LR)
    from train_ch3 import Ch3RTDETRTrainer
    from ultralytics.utils import yaml_load

    for cfg_rel in ('configs/train-r18-v2-e150-p40.yaml', 'configs/train-r18-anti-overfit.yaml'):
        cfg_d = yaml_load(str(ROOT / cfg_rel))
        assert cfg_d['optimizer'] == 'AdamW' and cfg_d['batch'] == 8

    # Verify differential backbone LR splitting produces exact 6 groups with 0.1x on model.0..7
    dummy_trainer = object.__new__(Ch3RTDETRTrainer)
    dummy_trainer.backbone_lr_mult = 0.1
    opt_diff = dummy_trainer.build_optimizer(m, name='AdamW', lr=1e-4, momentum=0.9, decay=1e-3)
    lrs = sorted(set(round(g['lr'], 7) for g in opt_diff.param_groups))
    assert lrs == [1e-5, 1e-4], f'Expected differential LRs [1e-5, 1e-4], got {lrs}'
    total_opt_params = sum(len(g['params']) for g in opt_diff.param_groups)
    total_model_params = sum(1 for p in m.parameters() if p.requires_grad)
    assert total_opt_params == total_model_params, f'Optimizer param count mismatch: {total_opt_params} vs {total_model_params}'
    print(f'  [PASS] 2-step losses={[round(x, 4) for x in losses]}; all 5 new modules got finite non-zero grads; '
          f'buffers untouched; differential LR split verified ({total_opt_params} params).')


def _extract_decoder_inputs(model: RTDETRDetectionModel, x: torch.Tensor) -> list[torch.Tensor]:
    y = []
    for m in model.model[:-1]:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in model.save else None)
    head = model.model[-1]
    return [y[j] for j in head.f]


def check_6_fuse_and_onnx(full_model: RTDETRDetectionModel, check_onnx: bool) -> None:
    print('\n[Check 6] Verifying BaseModel.fuse() safety and ONNX export compatibility...')
    m = deepcopy(full_model).eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        feats_pre = _extract_decoder_inputs(m, x)
        y_pre, _ = m(x)
    m.fuse(verbose=False)
    with torch.no_grad():
        feats_post = _extract_decoder_inputs(m, x)
        y_post, _ = m(x)
    feat_diffs = [(a - b).abs().max().item() for a, b in zip(feats_pre, feats_post)]
    max_feat_diff = max(feat_diffs)
    assert max_feat_diff < 1e-4, f'fuse() altered pre-decoder features too much: {feat_diffs}'
    assert y_post.shape == y_pre.shape and torch.isfinite(y_post).all(), 'Fused model produced invalid output!'
    print(f'  [PASS] fuse() pre-decoder feature max abs diffs={[round(d, 7) for d in feat_diffs]}; fused output finite & valid.')

    if check_onnx:
        import onnx
        m.model[-1].export = True
        buf = io.BytesIO()
        torch.onnx.export(
            m,
            x,
            buf,
            opset_version=16,
            do_constant_folding=True,
            input_names=['images'],
            output_names=['output0'],
        )
        onnx_bytes = buf.getvalue()
        model_proto = onnx.load_from_string(onnx_bytes)
        onnx.checker.check_model(model_proto)
        print(f'  [PASS] Static 640x640 ONNX opset 16 export & checker passed ({len(onnx_bytes) / 1e6:.2f} MB).')


def main() -> None:
    parser = argparse.ArgumentParser(description='6-point pre-flight verification for Chapter 3 models.')
    parser.add_argument('--weights', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    parser.add_argument('--check-onnx', action='store_true')
    args = parser.parse_args()

    check_1_haar_and_modules()
    weights_path = Path(args.weights) if args.weights else None
    models = check_3_and_4_models_and_remapping(weights_path)
    check_5_trainer_unfreeze_and_backward(models['adcff_iasffm'])
    check_6_fuse_and_onnx(models['adcff_iasffm'], check_onnx=args.check_onnx)
    print('\n=== ALL CHAPTER 3 PRE-FLIGHT CHECKS PASSED ===')


if __name__ == '__main__':
    main()
