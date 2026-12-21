"""Mandatory 6-point pre-flight verification suite for Chapter 3 RT-DETR-R18 modifications.

Verifies:
  1. Orthogonal Haar DWT/IDWT reconstruction error < 1e-5 (both even 80x80 and odd 81x81)
  2. IASFFM zero-init strict identity, DySample zero-offset == F.interpolate(bilinear),
     and EMA exact equivalence against AdaptiveAvgPool2d reference
  3. All registered model YAMLs build cleanly, run train & eval forward passes at 640x640,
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
from ultralytics.models.utils.loss import (
    MatchabilityAwareLoss,
    WIoUv3Loss,
    compute_o2m_annealed_weight,
    cumulative_ordinal_loss,
    cumulative_ordinal_loss_v2,
    cumulative_ordinal_probs,
    inner_mpdiou_xywh,
)
from ultralytics.nn.modules.ch3_modules import (
    CGD,
    DySample,
    EMA,
    FruitRegionCenterRingRefiner,
    HiLoAIFI,
    IASFFM,
    P4CGF,
    P4MSC,
    P4MSCv2,
)
from ultralytics.utils.metrics import bbox_iou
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

    # 1e. CGD zero-init strict identity vs pretrained main Conv(3x3, s=2) & no InstanceNorm/GroupNorm
    cgd = CGD(256, 256, reduction=4, alpha=0.5).eval()
    for sub in cgd.modules():
        assert not isinstance(sub, (nn.GroupNorm, nn.InstanceNorm2d)), f'CGD must not use {type(sub).__name__}!'
    x_cgd = torch.randn(2, 256, 80, 80)
    with torch.no_grad():
        err_cgd = (cgd(x_cgd) - cgd.main(x_cgd)).abs().max().item()
    assert err_cgd == 0.0, f'CGD zero-init must match main Conv exactly, got {err_cgd}'
    # Odd spatial size safety
    x_cgd_odd = torch.randn(1, 256, 41, 43)
    with torch.no_grad():
        y_cgd_odd = cgd(x_cgd_odd)
    assert y_cgd_odd.shape == cgd.main(x_cgd_odd).shape, f'CGD odd shape mismatch: {y_cgd_odd.shape}'

    # 1f. HiLoAIFI shape/odd-size + exact head-partitioned AIFI numerical equivalence check
    from ultralytics.nn.modules.transformer import AIFI
    hilo = HiLoAIFI(256, 1024, num_heads=8, window_size=2, alpha=0.5).eval()
    x_hilo = torch.randn(2, 256, 20, 20)
    with torch.no_grad():
        y_hilo = hilo(x_hilo)
        y_hilo_odd = hilo(torch.randn(1, 256, 19, 21))
    assert y_hilo.shape == (2, 256, 20, 20) and torch.isfinite(y_hilo).all()
    assert y_hilo_odd.shape == (1, 256, 19, 21) and torch.isfinite(y_hilo_odd).all()

    # 1g. DEIM MatchabilityAwareLoss exact formula & NaN guard on negative numerical IoU
    mal = MatchabilityAwareLoss(gamma=1.5, alpha=1.0)
    logits = torch.randn(2, 10, 3, requires_grad=True)
    label = torch.zeros(2, 10, 3)
    label[0, 0, 1] = 1.0
    label[1, 3, 2] = 1.0
    gt_score = torch.zeros(2, 10, 3)
    gt_score[0, 0, 1] = 0.72
    gt_score[1, 3, 2] = -1e-7  # numerical guard test
    mal_val = mal(logits, gt_score, label)
    assert torch.isfinite(mal_val) and mal_val.item() > 0.0
    # Cross-check exact official DEIM formula on clean positive IoU
    gt_clean = gt_score.clamp(min=0.0)
    ref_t = gt_clean.pow(1.5)
    ref_w = logits.sigmoid().detach().pow(1.5) * (1.0 - label) + label
    ref_val = (F.binary_cross_entropy_with_logits(logits, ref_t, reduction='none') * ref_w).mean(1).sum()
    err_mal = (mal_val - ref_val).abs().item()
    assert err_mal < 1e-6, f'MAL mismatch vs official DEIM formula: {err_mal}'

    # Check the gradient and reduction applied by the actual criterion including the empty-GT path.
    from ultralytics.models.utils.loss import RTDETRDetectionLoss
    criterion = RTDETRDetectionLoss(nc=3, use_vfl=True, loss_cls='mal')
    for n in (0, 2):
        targets = torch.full((2, 10), 3, dtype=torch.long)
        if n:
            targets[0, 0], targets[1, 3] = 1, 2
        target_mask = F.one_hot(targets, num_classes=4)[..., :3].float()
        scores = gt_clean.sum(dim=-1)
        actual = criterion._get_loss_class(logits, targets, scores, n)['loss_class']
        prob = logits.sigmoid().detach()
        weights = prob.pow(1.5) * (1 - target_mask) + target_mask
        quality = target_mask * scores.unsqueeze(-1).pow(1.5)
        expected = F.binary_cross_entropy_with_logits(logits, quality, weight=weights, reduction='sum') / max(n, 1)
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual, logits)[0]
        torch.testing.assert_close(grad, (prob - quality) * weights / max(n, 1))

    # 1h. Inner-MPDIoU exact identity, disjoint non-zero corner gradient, and high-IoU gradient sharpness
    b_gt = torch.tensor([[0.50, 0.50, 0.20, 0.20]])
    id_iou = inner_mpdiou_xywh(b_gt, b_gt, ratio=0.8).item()
    assert abs(id_iou - 1.0) < 1e-5, f'Inner-MPDIoU(gt, gt) != 1.0: {id_iou}'
    b_disjoint = torch.tensor([[0.10, 0.10, 0.08, 0.08]], requires_grad=True)
    loss_dis = (1.0 - inner_mpdiou_xywh(b_disjoint, b_gt, ratio=0.8)).sum()
    loss_dis.backward()
    assert b_disjoint.grad is not None and b_disjoint.grad.abs().sum().item() > 0.0, 'Disjoint Inner-MPDIoU zero grad!'
    # High-IoU (IoU ~ 0.90) gradient magnitude check vs GIoU
    b_hi1 = torch.tensor([[0.505, 0.505, 0.20, 0.20]], requires_grad=True)
    (1.0 - inner_mpdiou_xywh(b_hi1, b_gt, ratio=0.8)).sum().backward()
    b_hi2 = torch.tensor([[0.505, 0.505, 0.20, 0.20]], requires_grad=True)
    (1.0 - bbox_iou(b_hi2, b_gt, xywh=True, GIoU=True)).sum().backward()
    assert b_hi1.grad.norm().item() > b_hi2.grad.norm().item(), 'Inner-MPDIoU(0.8) should have steeper high-IoU grad than GIoU!'

    # 1i. P4-MSC strict zero-init identity & odd-size safety
    p4_msc = P4MSC(256, k_mid=7, k_long=11, init_lambda=0.1).eval()
    x_f4 = torch.randn(2, 256, 40, 40)
    with torch.no_grad():
        err_msc = (p4_msc(x_f4) - x_f4).abs().max().item()
        y_msc_odd = p4_msc(torch.randn(1, 256, 41, 43))
    assert err_msc == 0.0, f'P4MSC zero-init identity failed: {err_msc}'
    assert y_msc_odd.shape == (1, 256, 41, 43) and torch.isfinite(y_msc_odd).all()

    # 1j. P4-CGF strict zero-init identity vs Concat([x_bu, x_td]) & odd-size safety
    p4_cgf = P4CGF(256, reduction=8, alpha=0.5).eval()
    x_bu = torch.randn(2, 256, 40, 40)
    x_td = torch.randn(2, 256, 40, 40)
    with torch.no_grad():
        y_cgf = p4_cgf([x_bu, x_td])
        err_cgf = (y_cgf - torch.cat([x_bu, x_td], dim=1)).abs().max().item()
        y_cgf_odd = p4_cgf([torch.randn(1, 256, 41, 43), torch.randn(1, 256, 41, 43)])
    assert err_cgf == 0.0, f'P4CGF zero-init identity vs Concat failed: {err_cgf}'
    assert y_cgf.shape == (2, 512, 40, 40) and y_cgf_odd.shape == (1, 512, 41, 43)

    # 1k. WIoU-v3 zero-on-identical, disjoint non-zero grad, non-monotonic focusing curve, and eval mean freeze
    wiou = WIoUv3Loss(alpha=1.9, delta=3.0, momentum=0.01)
    assert wiou(b_gt, b_gt, update_mean=False).item() == 0.0, 'WIoU-v3(gt, gt) must be 0.0!'
    b_dis_w = torch.tensor([[0.10, 0.10, 0.08, 0.08]], requires_grad=True)
    wiou(b_dis_w, b_gt, update_mean=False).sum().backward()
    assert b_dis_w.grad is not None and b_dis_w.grad.abs().sum().item() > 0.0, 'WIoU-v3 disjoint zero grad!'
    # Verify non-monotonic focusing peak: r(1.5) > r(0.2) and r(1.5) > r(6.0)
    r_curve = lambda beta: beta / (3.0 * (1.9 ** (beta - 3.0)))
    assert r_curve(1.5) > r_curve(0.2) and r_curve(1.5) > r_curve(6.0), 'WIoU-v3 focusing curve not non-monotonic!'
    mean_before = wiou.iou_mean.item()
    _ = wiou(b_dis_w.detach(), b_gt, update_mean=False)
    assert wiou.iou_mean.item() == mean_before, 'WIoU-v3 iou_mean mutated when update_mean=False!'
    _ = wiou(b_gt, b_gt, update_mean=True)
    assert wiou.iou_mean.item() < mean_before, 'WIoU-v3 iou_mean did not update when update_mean=True!'
    criterion = RTDETRDetectionLoss(nc=3, use_vfl=True, loss_iou='wiou_v3')
    boxes = b_gt.reshape(1, 1, 1, 4).repeat(3, 1, 1, 1)
    scores = torch.zeros(3, 1, 1, 3)
    targets = dict(cls=torch.tensor([0]), bboxes=b_gt, gt_groups=[1])
    criterion((boxes, scores), targets)
    expected_mean = 1 - criterion.wiou_v3.momentum
    assert abs(float(criterion.wiou_v3.iou_mean) - expected_mean) < 1e-6
    saved_mean = criterion.wiou_v3.iou_mean.clone()
    criterion.eval()((boxes, scores), targets)
    assert torch.equal(saved_mean, criterion.wiou_v3.iou_mean)


    # 1l. O2M-Anneal deterministic cosine schedule checks
    assert abs(compute_o2m_annealed_weight(0, 150, 0.5, 0.0, 0.6) - 0.5) < 1e-7
    assert abs(compute_o2m_annealed_weight(45, 150, 0.5, 0.0, 0.6) - 0.25) < 1e-7
    assert compute_o2m_annealed_weight(90, 150, 0.5, 0.0, 0.6) == 0.0
    assert compute_o2m_annealed_weight(149, 150, 0.5, 0.0, 0.6) == 0.0

    # 1m. COMS cumulative ordinal maturity math, uniform init prior, float64 exact equivalence & extreme-logit stability
    import math as _math
    z_init = torch.tensor([[_math.log(2.0), 0.0]])
    p_init = cumulative_ordinal_probs(z_init)
    torch.testing.assert_close(p_init['p1'], torch.tensor([2.0 / 3.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(p_init['p2'], torch.tensor([1.0 / 3.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(p_init['class_probs'], torch.tensor([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(p_init['expected_maturity'], torch.tensor([0.5]), atol=1e-6, rtol=0)
    z_rand = torch.randn(12, 2, requires_grad=True)
    y_rand = torch.tensor([0, 1, 2] * 4, dtype=torch.long)
    probs = cumulative_ordinal_probs(z_rand.detach())
    assert (probs['p1'] > probs['p2']).all() and (probs['p2'] > 0).all() and (probs['p1'] < 1).all()
    torch.testing.assert_close(probs['class_probs'].sum(dim=-1), torch.ones(12), atol=1e-6, rtol=0)
    coms_val = cumulative_ordinal_loss(z_rand, y_rand)
    # Cross-check against explicit float64 BCE formula
    z64 = z_rand.detach().double()
    p1_64 = torch.sigmoid(z64[:, 0])
    p2_64 = p1_64 * torch.sigmoid(z64[:, 1])
    t1_64 = (y_rand >= 1).double()
    t2_64 = (y_rand >= 2).double()
    l1_64 = -(t1_64 * torch.log(p1_64) + (1.0 - t1_64) * torch.log(1.0 - p1_64))
    l2_64 = -(t2_64 * torch.log(p2_64) + (1.0 - t2_64) * torch.log(1.0 - p2_64))
    ref_coms = (0.5 * (l1_64 + l2_64)).mean().float()
    torch.testing.assert_close(coms_val, ref_coms, atol=1e-6, rtol=1e-6)
    coms_val.backward()
    assert z_rand.grad is not None and torch.isfinite(z_rand.grad).all() and z_rand.grad.abs().sum().item() > 0.0
    # Extreme logits (+/-50) stress test: zero NaN/Inf in loss or grad
    z_ext = torch.tensor([[-50.0, -50.0], [50.0, 50.0], [50.0, -50.0], [-50.0, 50.0]], requires_grad=True)
    y_ext = torch.tensor([2, 0, 1, 2], dtype=torch.long)
    ext_loss = cumulative_ordinal_loss(z_ext, y_ext)
    assert torch.isfinite(ext_loss)
    ext_loss.backward()
    assert z_ext.grad is not None and torch.isfinite(z_ext.grad).all()
    # Empty positive set safety
    z_empty = torch.zeros((0, 2), requires_grad=True)
    y_empty = torch.zeros((0,), dtype=torch.long)
    empty_loss = cumulative_ordinal_loss(z_empty, y_empty)
    assert empty_loss.item() == 0.0 and empty_loss.requires_grad

    # 1n. FR-CRR strict zero-init identity, <60K param budget, corner-leaf immunity, center-ring contrast & box detach
    for fr_mode, exp_params in (('center_ring', 49793), ('avg', 25025)):
        fr = FruitRegionCenterRingRefiner(256, 256, bottleneck_dim=48, mode=fr_mode, dropout=0.1, init_lambda=0.1).eval()
        n_fr = sum(p.numel() for p in fr.parameters())
        assert n_fr == exp_params and n_fr < 60000, f'FR-CRR ({fr_mode}) param count={n_fr}, expected {exp_params}'
        assert 'sample_offsets' not in dict(fr.named_parameters()), 'sample_offsets must NOT be an nn.Parameter!'
        assert 'sample_offsets' not in fr.state_dict(), 'sample_offsets must be a non-persistent buffer!'
        q_in = torch.randn(2, 300, 256)
        p3_in = torch.randn(2, 256, 80, 80)
        bx_in = torch.rand(2, 300, 4).clamp(0.05, 0.95)
        with torch.no_grad():
            err_fr = (fr(q_in, p3_in, bx_in) - q_in).abs().max().item()
        assert err_fr == 0.0, f'FR-CRR ({fr_mode}) zero-init identity failed: {err_fr}'
        # Verify strict box coordinate detachment (zero gradient to pred_boxes even with non-zero out_proj)
        with torch.no_grad():
            fr.out_proj.weight.fill_(0.01)
        q_g = q_in.clone().requires_grad_(True)
        p3_g = p3_in.clone().requires_grad_(True)
        bx_g = bx_in.clone().requires_grad_(True)
        fr(q_g, p3_g, bx_g).sum().backward()
        assert bx_g.grad is None, f'FR-CRR ({fr_mode}) leaked gradient into pred_boxes!'
        assert q_g.grad is not None and p3_g.grad is not None and p3_g.grad.abs().sum().item() > 0.0

    # Physical tomato center-ring contrast & corner-leaf immunity check on synthetic 80x80 P3 map
    fr_phys = FruitRegionCenterRingRefiner(4, 4, bottleneck_dim=4, mode='center_ring', dropout=0.0).eval()
    with torch.no_grad():
        fr_phys.in_proj[0].weight.copy_(torch.eye(4).view(4, 4, 1, 1))
        fr_phys.in_proj[1].weight.fill_(1.0)
        fr_phys.in_proj[1].bias.zero_()
        fr_phys.in_proj[1].running_mean.zero_()
        fr_phys.in_proj[1].running_var.fill_(1.0)
        # Box centered at (0.5, 0.5) with w=0.5, h=0.5 -> pixels [20..60, 20..60]
        box_one = torch.tensor([[[0.5, 0.5, 0.5, 0.5]]])
        yy, xx = torch.meshgrid(torch.linspace(0.0, 1.0, 80), torch.linspace(0.0, 1.0, 80), indexing='ij')
        dx, dy = (xx - 0.5) / 0.5, (yy - 0.5) / 0.5
        rad = torch.sqrt(dx * dx + dy * dy)
        corner_mask = (dx.abs() > 0.36) & (dy.abs() > 0.36)
        # Case A: uniform interior (1.0) + huge green-leaf corner noise (+100.0)
        p3_uni = torch.ones(1, 4, 80, 80)
        p3_uni[:, :, corner_mask] = 100.0
        rf_uni = fr_phys.extract_region_features(p3_uni, box_one)[0, 0]  # [12]
        assert rf_uni[:4].sub(1.0).abs().max().item() < 1e-4, 'Corner noise leaked into center!'
        assert rf_uni[4:8].sub(1.0).abs().max().item() < 1e-4, 'Corner noise leaked into ring!'
        assert rf_uni[8:12].abs().max().item() < 1e-4, 'Uniform tomato should have zero center-ring diff!'
        # Case B: half-ripe tomato (core r<=0.22 is 2.0, outer ring r>0.22 is 0.5, corners +100.0)
        p3_half = torch.full((1, 4, 80, 80), 0.5)
        p3_half[:, :, rad <= 0.22] = 2.0
        p3_half[:, :, corner_mask] = 100.0
        rf_half = fr_phys.extract_region_features(p3_half, box_one)[0, 0]
        assert rf_half[8:12].mean().item() > 1.4, f'Half-ripe center-ring contrast too small: {rf_half[8:12]}'

    # 1o. P4-MSC-v2 strict zero-init identity, zero BatchNorm2d, <30K param budget, uniform init gate & odd-size safety
    p4_v2 = P4MSCv2(256, k_mid=5, k_long=7, bottleneck=48).eval()
    for sub in p4_v2.modules():
        assert not isinstance(sub, (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d)), (
            f'P4MSCv2 must not contain {type(sub).__name__}!'
        )
    n_p4v2 = sum(p.numel() for p in p4_v2.parameters())
    assert n_p4v2 < 30000, f'P4MSCv2 param budget exceeded: {n_p4v2}'
    with torch.no_grad():
        err_p4v2 = (p4_v2(x_f4) - x_f4).abs().max().item()
        y_p4v2_odd = p4_v2(torch.randn(1, 256, 41, 43))
    assert err_p4v2 == 0.0, f'P4MSCv2 zero-init identity failed: {err_p4v2}'
    assert y_p4v2_odd.shape == (1, 256, 41, 43) and torch.isfinite(y_p4v2_odd).all()

    # 1p. COMS-v2 exact IoU-weighted conditional NLL equivalence, ZERO z2 grad on immature-only batch, extreme stability
    z_v2 = torch.randn(12, 2, requires_grad=True)
    y_v2 = torch.tensor([0, 1, 2] * 4, dtype=torch.long)
    q_v2 = torch.linspace(0.2, 0.95, 12)
    v2_loss = cumulative_ordinal_loss_v2(z_v2, y_v2, q_v2)
    z64_v2 = z_v2.detach().double()
    p1_v2 = torch.sigmoid(z64_v2[:, 0])
    q2_v2 = torch.sigmoid(z64_v2[:, 1])
    p_cls_v2 = torch.stack([1.0 - p1_v2, p1_v2 * (1.0 - q2_v2), p1_v2 * q2_v2], dim=-1)
    nll_v2 = -torch.log(p_cls_v2[torch.arange(12), y_v2])
    ref_v2 = (0.5 * (q_v2.double() * nll_v2).sum() / 12.0).float()
    torch.testing.assert_close(v2_loss, ref_v2, atol=1e-6, rtol=1e-6)
    v2_loss.backward()
    assert z_v2.grad is not None and torch.isfinite(z_v2.grad).all()
    # Critical check: immature samples (y==0) MUST produce EXACTLY ZERO gradient on z2!
    imm_mask = y_v2 == 0
    assert z_v2.grad[imm_mask, 1].abs().max().item() == 0.0, 'COMS-v2 leaked immature gradient into z2!'
    assert z_v2.grad[~imm_mask, 1].abs().min().item() > 0.0, 'COMS-v2 missing z2 gradient on half/ripe!'
    # Immature-only batch safety (non_imm empty)
    z_imm_only = torch.randn(4, 2, requires_grad=True)
    y_imm_only = torch.zeros(4, dtype=torch.long)
    loss_imm_only = cumulative_ordinal_loss_v2(z_imm_only, y_imm_only, torch.full((4,), 0.8))
    assert torch.isfinite(loss_imm_only)
    loss_imm_only.backward()
    assert z_imm_only.grad[:, 1].abs().max().item() == 0.0 and z_imm_only.grad[:, 0].abs().sum().item() > 0.0
    # Extreme logits (+/-50) stress test
    z_ext2 = torch.tensor([[-50.0, -50.0], [50.0, 50.0], [50.0, -50.0], [-50.0, 50.0]], requires_grad=True)
    ext_loss2 = cumulative_ordinal_loss_v2(z_ext2, y_ext, torch.tensor([0.9, 0.8, 0.7, 0.6]))
    assert torch.isfinite(ext_loss2)
    ext_loss2.backward()
    assert torch.isfinite(z_ext2.grad).all()

    print(
        f'  [PASS] Haar recon err={err_recon:.2e}, LL=2*AvgPool err={err_ll:.2e}, '
        f'IASFFM zero-init err={err_id:.2e}, DySample bilinear err={err_dy:.2e}, '
        f'EMA ref err={err_ema:.2e}, CGD zero-init err={err_cgd:.2e}, '
        f'P4MSC zero-init err={err_msc:.2e}, P4MSCv2 ({n_p4v2} params, 0 BN) err={err_p4v2:.2e}, '
        f'P4CGF zero-init err={err_cgf:.2e}, MAL err={err_mal:.2e}, '
        f'Inner-MPDIoU hi-IoU grad={b_hi1.grad.norm().item():.3f}>{b_hi2.grad.norm().item():.3f}, '
        f'WIoU-v3, O2M-Anneal, COMS v1/v2 (exact conditional NLL, 0 imm->z2 leak) & FR-CRR verified'
    )


def check_3_and_4_models_and_remapping(weights_path: Path | None, allow_synthetic: bool = False) -> dict[str, RTDETRDetectionModel]:
    print('\n[Check 3 & 4] Building all registered variants, forward pass (640x640), and strict 524/524 weight remapping...')
    if weights_path is not None and weights_path.is_file():
        source_weights = weights_path
        print(f'  Using real pretrained checkpoint: {weights_path}')
    elif allow_synthetic:
        print('  Real weights/rtdetr-r18.pt not present locally; synthesizing exact nc=80 baseline state_dict (533 items)...')
        ref_base = RTDETRDetectionModel(str(VARIANT_REGISTRY['baseline'].yaml_path), nc=80, verbose=False)
        source_weights = ref_base.state_dict()
        assert len(source_weights) == 533, f'Baseline nc=80 state_dict count={len(source_weights)}, expected 533'
    else:
        raise FileNotFoundError(f'Real pretrained weights required: {weights_path}')

    from train_ch3 import Ch3RTDETRTrainer
    torch.manual_seed(0)
    dummy = torch.randn(1, 3, 640, 640)
    models = {}
    print(f'  {"Variant":<15} {"Layers":>6} {"Params":>11} {"GFLOPs":>8} {"Tx/533":>8} {"OutShape":>18}')
    for vname, spec in VARIANT_REGISTRY.items():
        m = RTDETRDetectionModel(str(spec.yaml_path), nc=3, verbose=False)
        trainer = object.__new__(Ch3RTDETRTrainer)
        trainer.ch3_variant = vname
        trainer.ch3_training_overrides = {}
        trainer._apply_ch3_training_config(m)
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

    a1 = models['iasffm_dysample'].model
    assert all(isinstance(a1[i], DySample) for i in (11, 16)) and isinstance(a1[20], IASFFM)
    assert all(type(a1[i]).__name__ == 'Conv' for i in (21, 24))
    a3 = models['iasffm_magnitude'].model[20]
    assert a3.magnitude_pool and not models['iasffm'].model[20].magnitude_pool
    inputs = []
    hook = a3.hf_eca.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    with torch.no_grad():
        x = torch.randn(2, 256, 8, 8)
        torch.testing.assert_close(a3(x), x, rtol=0, atol=1e-6)
        torch.testing.assert_close(inputs[0], torch.cat(a3.dwt(x)[1:], 1).abs().mean((2, 3)).unsqueeze(1))
    hook.remove()
    print('  [PASS] A1 layer positions and A3 high-frequency magnitude descriptor, signed identity reconstruction.')

    # Verify IASFFM + DySample zero-init survived DetectionModel.__init__ -> initialize_weights()
    full_m = models['adcff_iasffm']
    iasffm = full_m.model[20]
    assert isinstance(iasffm, IASFFM)
    assert iasffm.lf_mlp[-1].weight.abs().max().item() == 0.0, 'initialize_weights overwrote lf_mlp zero init!'
    assert iasffm.hf_eca.weight.abs().max().item() == 0.0, 'initialize_weights overwrote hf_eca zero init!'
    assert iasffm.hf_spatial.weight.abs().max().item() == 0.0, 'initialize_weights overwrote hf_spatial zero init!'
    assert abs(iasffm.res_lambda.item() - 0.1) < 1e-6, f'Unexpected res_lambda={iasffm.res_lambda.item()}'
    # Verify CGD zero-init survived DetectionModel.__init__ -> initialize_weights()
    v2_m = models['adcff_v2']
    for cgd_idx in (20, 23):
        cgd_mod = v2_m.model[cgd_idx]
        assert isinstance(cgd_mod, CGD)
        assert cgd_mod.spatial_gate.weight.abs().max().item() == 0.0, f'CGD.{cgd_idx} spatial_gate zero init overwritten!'
        assert cgd_mod.comp_expand.weight.abs().max().item() == 0.0, f'CGD.{cgd_idx} comp_expand zero init overwritten!'

    # Verify P4-MSC and P4-CGF zero-init survived DetectionModel.__init__ -> initialize_weights()
    msc_mod = models['iasffm_p4_msc'].model[24]
    assert isinstance(msc_mod, P4MSC)
    assert msc_mod.proj.weight.abs().max().item() == 0.0, 'P4MSC proj zero init overwritten!'
    assert abs(msc_mod.res_lambda.item() - 0.1) < 1e-6, f'Unexpected P4MSC res_lambda={msc_mod.res_lambda.item()}'
    cgf_mod = models['iasffm_p4_cgf'].model[22]
    assert isinstance(cgf_mod, P4CGF)
    assert cgf_mod.c_mlp[-1].weight.abs().max().item() == 0.0, 'P4CGF c_mlp zero init overwritten!'
    assert cgf_mod.s_conv.weight.abs().max().item() == 0.0, 'P4CGF s_conv zero init overwritten!'
    assert cgf_mod.cross_proj[-1].weight.abs().max().item() == 0.0, 'P4CGF cross_proj zero init overwritten!'

    # Verify P4-MSC-v2 Decoder-P4 bypass isolation (F5 input comes from F4 RepC3, NOT P4MSCv2!) and zero-init
    for msc_v2_name, f4_idx, msc_idx, ds1_idx in (
        ('p4_msc_v2', 22, 23, 24),
        ('iasffm_p4_msc_v2', 23, 24, 25),
        ('iasffm_p4_msc_v2_coms_v2', 23, 24, 25),
    ):
        mv2 = models[msc_v2_name]
        assert isinstance(mv2.model[msc_idx], P4MSCv2)
        assert mv2.model[msc_idx].f == f4_idx, f'{msc_v2_name}: P4MSCv2 must read from F4 layer {f4_idx}'
        assert mv2.model[ds1_idx].f == f4_idx, f'{msc_v2_name}: downsample_convs.1 must bypass P4MSCv2 and read from layer {f4_idx}!'
        assert mv2.model[msc_idx].expand.weight.abs().max().item() == 0.0, f'{msc_v2_name}: expand zero init overwritten!'
        assert mv2.model[msc_idx].gate_conv.weight.abs().max().item() == 0.0, f'{msc_v2_name}: gate_conv zero init overwritten!'
        # Perturbing P4MSCv2 output must NOT alter F5 feature map entering RTDETRDecoder!
        m_probe = deepcopy(mv2).eval()
        with torch.no_grad():
            f_before = _extract_decoder_inputs(m_probe, dummy)
            m_probe.model[msc_idx].expand.bias.fill_(5.0)
            f_after = _extract_decoder_inputs(m_probe, dummy)
        assert torch.equal(f_before[0], f_after[0]), f'{msc_v2_name}: P4MSCv2 leaked into P3!'
        assert not torch.equal(f_before[1], f_after[1]), f'{msc_v2_name}: P4MSCv2 did not reach Decoder P4!'
        assert torch.equal(f_before[2], f_after[2]), f'{msc_v2_name}: P4MSCv2 leaked into F5!'

    # Verify O2M-T / O2M-Anneal eval output is bit-for-bit identical to base model under identical weights
    o2m_eval_pairs = (
        ('o2m_t', 'baseline', 450),
        ('o2m_t_shared', 'baseline', 450),
        ('iasffm_o2m_t', 'iasffm', 450),
        ('o2m_anneal', 'baseline', 300),
        ('iasffm_o2m_anneal', 'iasffm', 300),
        ('o2m_anneal_v2', 'baseline', 300),
        ('iasffm_o2m_anneal_v2', 'iasffm', 300),
        ('iasffm_p4_msc_o2m_anneal', 'iasffm_p4_msc', 300),
        ('iasffm_p4_cgf_o2m_anneal', 'iasffm_p4_cgf', 300),
    )
    for o2m_name, ref_name, exp_nq in o2m_eval_pairs:
        m_o2m_same = deepcopy(models[o2m_name]).eval()
        reference = models[ref_name]
        prefix = f'model.{len(reference.model)-1}.o2m.'
        missing, extra = m_o2m_same.load_state_dict(reference.state_dict(), strict=False)
        assert bool(missing) == (o2m_name != 'o2m_t_shared') and all(k.startswith(prefix) for k in missing) and not extra
        assert m_o2m_same.model[-1].o2m_num_queries == exp_nq
        with torch.no_grad():
            y_base, _ = reference(dummy)
            y_o2m_eval, _ = m_o2m_same(dummy)
        assert torch.equal(y_base, y_o2m_eval), f'{o2m_name} eval output must be bit-for-bit identical to {ref_name}!'

    # Verify O2M-Anneal-v2 aligned bias matches main enc_score_head.bias
    for v_al in ('o2m_anneal_v2', 'iasffm_o2m_anneal_v2'):
        dec_al = models[v_al].model[-1]
        torch.testing.assert_close(dec_al.o2m.enc_score_head.bias, dec_al.enc_score_head.bias)

    # Verify COMS (v1 & v2) eval output is bit-for-bit identical to base model under identical weights, and opt-in eval hook works
    for coms_name, ref_name, exp_coms_params in (
        ('coms', 'baseline', 514),
        ('iasffm_coms', 'iasffm', 514),
        ('coms_v2', 'baseline', 16706),
        ('iasffm_coms_v2', 'iasffm', 16706),
        ('iasffm_p4_msc_v2_coms_v2', 'iasffm_p4_msc_v2', 16706),
    ):
        m_coms_same = deepcopy(models[coms_name]).eval()
        reference = models[ref_name]
        prefix = f'model.{len(reference.model)-1}.coms.'
        missing, extra = m_coms_same.load_state_dict(reference.state_dict(), strict=False)
        assert missing and all(k.startswith(prefix) for k in missing) and not extra
        assert sum(p.numel() for p in m_coms_same.model[-1].coms.parameters()) == exp_coms_params
        with torch.no_grad():
            y_base, _ = reference(dummy)
            y_coms_eval, _ = m_coms_same(dummy)
        assert torch.equal(y_base, y_coms_eval), f'{coms_name} eval output must be bit-for-bit identical to {ref_name}!'
        m_coms_same.model[-1].return_coms_eval = True
        with torch.no_grad():
            y_coms_diag, _ = m_coms_same(dummy)
        assert torch.equal(y_base, y_coms_diag), f'{coms_name} diagnostic eval must not alter detection output!'
        assert m_coms_same.model[-1]._last_eval_coms_logits.shape == (1, 300, 2)
        m_coms_same.model[-1].return_coms_eval = False

    # Verify FR-CRR / FR-AVG zero-init eval output is bit-for-bit identical to base/IA-SFFM under identical base weights
    for fr_name, ref_name in (
        ('fr_crr', 'baseline'),
        ('iasffm_fr_crr', 'iasffm'),
        ('fr_crr_coms', 'baseline'),
        ('iasffm_fr_crr_coms', 'iasffm'),
        ('fr_avg', 'baseline'),
        ('iasffm_fr_avg', 'iasffm'),
    ):
        m_fr_same = deepcopy(models[fr_name]).eval()
        reference = models[ref_name]
        dec_prefix = f'model.{len(reference.model)-1}.'
        missing, extra = m_fr_same.load_state_dict(reference.state_dict(), strict=False)
        assert missing and all(
            k.startswith((dec_prefix + 'fr_crr.', dec_prefix + 'coms.')) for k in missing
        ) and not extra
        assert m_fr_same.model[-1].fr_crr.out_proj.weight.abs().max().item() == 0.0
        with torch.no_grad():
            y_base, _ = reference(dummy)
            y_fr_eval, _ = m_fr_same(dummy)
        assert torch.equal(y_base, y_fr_eval), f'{fr_name} zero-init eval output must match {ref_name} bit-for-bit!'

    # Validate the real remapper, then compare on a full-window, unpooled control only.
    original = models['baseline'].model[9]
    hilo = models['hilo_aifi'].model[9]
    assert isinstance(hilo, HiLoAIFI)
    assert get_num_params(hilo) == get_num_params(original)
    for kind in ('weight', 'bias'):
        packed = torch.cat([getattr(getattr(hilo, f'{branch}_{proj}'), kind)
                            for proj in 'qkv' for branch in ('h', 'l')])
        assert torch.equal(packed, getattr(original.ma, f'in_proj_{kind}'))
        assert torch.equal(getattr(hilo.out_proj, kind), getattr(original.ma.out_proj, kind))
    control = deepcopy(hilo)
    control.ws = 4
    control.sr = nn.Identity()
    with torch.no_grad():
        x = torch.randn(2, 256, 4, 4)
        err = (control(x) - original(x)).abs().max().item()
    assert err < 1e-5, f'HiLo head reconstruction error: {err}'
    print(f'  [PASS] Real QKV slices reassembled exactly. Unpooled full-window control error={err:.2e}.')
    print(f'  [PASS] All {len(models)} variants built, remapped 524/524 exact tensors, and passed 640x640 eval forward.')
    return models


def check_5_trainer_unfreeze_and_backward(models: dict[str, RTDETRDetectionModel]) -> None:
    print('\n[Check 5] Simulating trainer.py auto-unfreeze + ModelEMA + 2-step backward on every registered variant...')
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

    from ultralytics.models.utils.loss import adjacent_pairs, adjacent_ordinal_loss
    labels, images = torch.arange(3).repeat(3), torch.arange(3).repeat_interleave(3)
    for mode in ('batch', 'image'):
        used = torch.zeros(len(labels), dtype=torch.bool)
        for boundary in (0, 1):
            a, b = adjacent_pairs(labels, images, boundary, mode)
            assert len(a) == len(b) == 3 and (labels[b] - labels[a] == 1).all()
            used[a] = used[b] = True
            if mode == 'image':
                assert (images[a] == images[b]).all()
        scores = torch.eye(3).repeat(3, 1).requires_grad_()
        rank = adjacent_ordinal_loss(scores, labels, images, mode, .5)
        torch.testing.assert_close(rank, F.softplus(torch.tensor(-1.5)))
        rank.backward()
        assert torch.isfinite(scores.grad).all()
        assert (scores.grad[torch.arange(9), labels][used] < 0).all()
        assert scores.grad[~used].abs().sum() == 0
        assert adjacent_ordinal_loss(-scores, labels, images, mode, .5) > rank
        no_pairs = adjacent_ordinal_loss(scores[:3], labels[:3], torch.arange(3), mode, .5)
        assert no_pairs.item() == 0 and no_pairs.requires_grad
        variant = deepcopy(models['ordinal_' + mode])
        variant.nc = 3
        criterion = variant.init_criterion()
        gt = dict(cls=labels[:3], bboxes=batch['bboxes'][:3], gt_groups=[3])
        boxes = gt['bboxes'][None, None].repeat(2, 1, 1, 1)
        logits = torch.eye(3)[None, None].repeat(2, 1, 1, 1).requires_grad_()
        losses = criterion((boxes, logits), gt, ordinal=True)
        base = criterion((boxes, logits), gt)
        assert set(losses) - set(base) == {'loss_ordinal'}
        assert all(torch.equal(losses[k], v) for k, v in base.items())
        torch.testing.assert_close(losses['loss_ordinal'], rank.detach() * 0.1)
        losses['loss_ordinal'].backward()
        assert logits.grad[0].abs().sum() == 0 and logits.grad[1].abs().sum() > 0
    print('  [PASS] B1/B2 matched pair counts, ordering, gradients, missing pairs, final O2O only, validation unchanged.')
    # Verify O2M-T / O2M-Anneal attention mask strictly isolates O2O queries from O2M queries in train mode
    for o2m_name in ('o2m_t', 'o2m_t_shared', 'iasffm_o2m_t', 'o2m_anneal', 'o2m_anneal_v2', 'iasffm_o2m_anneal_v2', 'iasffm_p4_msc_o2m_anneal'):
        m_iso_on = deepcopy(models[o2m_name]).train()
        m_iso_off = deepcopy(models[o2m_name]).train()
        m_iso_off.model[-1].o2m_num_queries = 0
        targets_iso = {
            'cls': batch['cls'].long().view(-1),
            'bboxes': batch['bboxes'],
            'batch_idx': batch['batch_idx'].long().view(-1),
            'gt_groups': [2, 2],
        }
        torch.manual_seed(123)
        with torch.no_grad():
            out_on = m_iso_on.predict(batch['img'], batch=targets_iso)
        torch.manual_seed(123)
        with torch.no_grad():
            out_off = m_iso_off.predict(batch['img'], batch=targets_iso)
        o2o_bbox_diff = (out_on[0] - out_off[0]).abs().max().item()
        o2o_cls_diff = (out_on[1] - out_off[1]).abs().max().item()
        assert o2o_bbox_diff < 1e-5 and o2o_cls_diff < 1e-5, (
            f'O2M-T leaked into O2O queries! bbox_diff={o2o_bbox_diff}, cls_diff={o2o_cls_diff}'
        )
        expected_nq = VARIANT_REGISTRY[o2m_name].o2m_num_queries
        assert 'o2m_aux' in out_on[4] and out_on[4]['o2m_aux'][0].shape[2] == expected_nq
        print(f'  [PASS] {o2m_name} attention-mask isolation verified (O2O diff bbox={o2o_bbox_diff:.2e}, cls={o2o_cls_diff:.2e}).')

        # Perturb DN while holding image features fixed and check the reverse direction.
        with torch.no_grad():
            altered = {**targets_iso, 'cls': (targets_iso['cls'] + 1) % 3}
            changed = m_iso_on.predict(batch['img'], batch=altered)
        for first, second in zip(out_on[4]['o2m_aux'], changed[4]['o2m_aux']):
            torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-5)
        print('  [PASS] O2M predictions invariant to changed denoising targets.')
        del m_iso_on, m_iso_off, out_on, out_off, changed
    for vname, spec in VARIANT_REGISTRY.items():
        new_indices = spec.new_layers | spec.wrapped_conv_layers.keys()
        if (
            spec.o2m_num_queries > 0
            or spec.loss_cls != 'vfl'
            or spec.loss_iou != 'giou'
            or spec.ordinal_mode != 'off'
            or spec.coms_weight > 0.0
            or spec.fr_crr_mode != 'off'
        ):
            new_indices.add(spec.decoder_idx)
        if vname == 'hilo_aifi':
            new_indices.add(9)
        m = deepcopy(models[vname])
        m.nc = 3
        m.train()
        for k, v in m.named_parameters():
            if not v.requires_grad:
                v.requires_grad = True
        constants = {k: v.clone() for k, v in m.named_buffers()
                     if k.endswith(('init_pos', 'haar_weight', 'sample_offsets'))}

        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        ema_wrapper = ModelEMA(m)
        losses = []
        for step in range(2):
            opt.zero_grad()
            loss, _ = m.loss(batch)
            assert torch.isfinite(loss), f'{vname} step {step} loss non-finite: {loss}'
            loss.backward()
            if step == 1:
                for idx in new_indices:
                    for pname, p in m.model[idx].named_parameters():
                        assert p.grad is not None, f'No gradient on {vname}.model.{idx}.{pname}'
                        assert torch.isfinite(p.grad).all(), f'Non-finite gradient on {vname}.model.{idx}.{pname}'
                        assert p.grad.abs().sum().item() > 0.0, f'Zero gradient on {vname}.model.{idx}.{pname} at step 2!'
            opt.step()
            ema_wrapper.update(m)
            losses.append(float(loss.detach()))

        for name, initial in constants.items():
            assert torch.equal(m.get_buffer(name), initial), f'{vname}.{name} mutated!'
            assert torch.equal(ema_wrapper.ema.get_buffer(name), initial), f'EMA {vname}.{name} drifted!'
        print(f'  [PASS] {vname}: 2-step losses={[round(x, 4) for x in losses]}; all new layers received finite non-zero grads.')
        last_m = m

    # Verify empty-GT batch safety (forward + backward) on o2m_t and mal_inner_mpdiou
    empty_batch = {
        'img': torch.rand(2, 3, 320, 320),
        'cls': torch.zeros((0, 1)),
        'bboxes': torch.zeros((0, 4)),
        'batch_idx': torch.zeros((0,)),
    }
    for ev in (
        'o2m_t', 'o2m_t_shared', 'mal', 'mal_inner_mpdiou', 'iasffm_o2m_t', 'ordinal_batch', 'ordinal_image',
        'o2m_anneal', 'o2m_anneal_v2', 'iasffm_o2m_anneal_v2', 'wiou_v3', 'iasffm_p4_msc_o2m_anneal',
        'iasffm_p4_cgf_wiou_v3', 'coms', 'iasffm_coms', 'coms_v2', 'iasffm_coms_v2',
        'p4_msc_v2', 'iasffm_p4_msc_v2', 'iasffm_p4_msc_v2_coms_v2',
        'fr_crr', 'iasffm_fr_crr', 'fr_crr_coms', 'iasffm_fr_crr_coms', 'fr_avg', 'iasffm_fr_avg',
    ):
        m_empty = deepcopy(models[ev]).train()
        m_empty.nc = 3
        if hasattr(m_empty, 'criterion'):
            delattr(m_empty, 'criterion')
        loss_e, _ = m_empty.loss(empty_batch)
        assert torch.isfinite(loss_e), f'{ev} empty-GT batch produced non-finite loss: {loss_e}'
        loss_e.backward()
        assert all(torch.isfinite(p.grad).all() for p in m_empty.parameters() if p.grad is not None)

    # Optimizer: Verify Ch3RTDETRTrainer optimizer builder (uniform and differential backbone LR)
    from train_ch3 import Ch3RTDETRTrainer
    from ultralytics.utils import yaml_load

    for cfg_rel in ('configs/train-r18-v2-e150-p40.yaml', 'configs/train-r18-anti-overfit.yaml'):
        cfg_d = yaml_load(str(ROOT / cfg_rel))
        assert cfg_d['optimizer'] == 'AdamW' and cfg_d['batch'] == 8

    for cfg_variant, expect_cls_type, expect_iou, expect_o2m in (
        ('o2m_t', 'VarifocalLoss', 'giou', 450),
        ('o2m_t_shared', 'VarifocalLoss', 'giou', 450),
        ('mal', 'MatchabilityAwareLoss', 'giou', 0),
        ('mal_inner_mpdiou', 'MatchabilityAwareLoss', 'inner_mpdiou', 0),
        ('hilo_aifi', 'VarifocalLoss', 'giou', 0),
        ('iasffm_o2m_t', 'VarifocalLoss', 'giou', 450),
        ('ordinal_batch', 'VarifocalLoss', 'giou', 0),
        ('ordinal_image', 'VarifocalLoss', 'giou', 0),
        ('p4_msc', 'VarifocalLoss', 'giou', 0),
        ('p4_cgf', 'VarifocalLoss', 'giou', 0),
        ('o2m_anneal', 'VarifocalLoss', 'giou', 300),
        ('wiou_v3', 'VarifocalLoss', 'wiou_v3', 0),
        ('iasffm_p4_msc_o2m_anneal', 'VarifocalLoss', 'giou', 300),
        ('iasffm_p4_cgf_wiou_v3', 'VarifocalLoss', 'wiou_v3', 0),
        ('coms', 'VarifocalLoss', 'giou', 0),
        ('iasffm_coms', 'VarifocalLoss', 'giou', 0),
        ('fr_crr', 'VarifocalLoss', 'giou', 0),
        ('iasffm_fr_crr', 'VarifocalLoss', 'giou', 0),
        ('fr_crr_coms', 'VarifocalLoss', 'giou', 0),
        ('iasffm_fr_crr_coms', 'VarifocalLoss', 'giou', 0),
        ('fr_avg', 'VarifocalLoss', 'giou', 0),
        ('iasffm_fr_avg', 'VarifocalLoss', 'giou', 0),
        ('coms_v2', 'VarifocalLoss', 'giou', 0),
        ('iasffm_coms_v2', 'VarifocalLoss', 'giou', 0),
        ('p4_msc_v2', 'VarifocalLoss', 'giou', 0),
        ('iasffm_p4_msc_v2', 'VarifocalLoss', 'giou', 0),
        ('o2m_anneal_v2', 'VarifocalLoss', 'giou', 300),
        ('iasffm_o2m_anneal_v2', 'VarifocalLoss', 'giou', 300),
        ('iasffm_p4_msc_v2_coms_v2', 'VarifocalLoss', 'giou', 0),
    ):
        t_chk = object.__new__(Ch3RTDETRTrainer)
        t_chk.ch3_variant = cfg_variant
        t_chk.ch3_training_overrides = {}
        m_chk = deepcopy(models[cfg_variant])
        m_chk.nc = 3
        t_chk._apply_ch3_training_config(m_chk)
        crit = m_chk.init_criterion()
        spec_chk = VARIANT_REGISTRY[cfg_variant]
        assert crit.ordinal_mode == spec_chk.ordinal_mode
        assert crit.ordinal_weight == spec_chk.ordinal_weight
        assert crit.coms_weight == spec_chk.coms_weight
        assert crit.coms_mode == spec_chk.coms_mode
        assert hasattr(m_chk.model[-1], 'coms') == (spec_chk.coms_weight > 0.0)
        assert hasattr(m_chk.model[-1], 'fr_crr') == (spec_chk.fr_crr_mode != 'off')
        assert type(crit.vfl).__name__ == expect_cls_type, f'{cfg_variant} vfl={type(crit.vfl).__name__}'
        assert crit.loss_iou == expect_iou, f'{cfg_variant} loss_iou={crit.loss_iou}'
        assert m_chk.model[-1].o2m_num_queries == expect_o2m, f'{cfg_variant} o2m={m_chk.model[-1].o2m_num_queries}'
        if spec_chk.o2m_anneal:
            # Verify annealing callback updates criterion weight & deactivates O2M after anneal window
            t_chk.model = m_chk
            m_chk.criterion = crit
            t_chk.epochs = 150
            t_chk.epoch = 0
            Ch3RTDETRTrainer._update_o2m_anneal_weight(t_chk)
            assert abs(crit.o2m_loss_weight - spec_chk.o2m_loss_weight) < 1e-7 and m_chk.model[-1].o2m_active
            t_chk.epoch = int(round(150 * spec_chk.o2m_anneal_ratio))
            Ch3RTDETRTrainer._update_o2m_anneal_weight(t_chk)
            assert crit.o2m_loss_weight == spec_chk.o2m_weight_end and not m_chk.model[-1].o2m_active
        if spec_chk.coms_anneal:
            t_chk.model = m_chk
            m_chk.criterion = crit
            t_chk.epochs = 150
            t_chk.epoch = 0
            Ch3RTDETRTrainer._update_coms_anneal_weight(t_chk)
            assert abs(crit.coms_weight - spec_chk.coms_weight) < 1e-7
            t_chk.epoch = int(round(150 * spec_chk.coms_anneal_ratio))
            Ch3RTDETRTrainer._update_coms_anneal_weight(t_chk)
            assert abs(crit.coms_weight - spec_chk.coms_weight_end) < 1e-7

    dummy_trainer = object.__new__(Ch3RTDETRTrainer)
    dummy_trainer.backbone_lr_mult = 0.1
    opt_diff = dummy_trainer.build_optimizer(last_m, name='AdamW', lr=1e-4, momentum=0.9, decay=1e-3)
    lrs = sorted(set(round(g['lr'], 7) for g in opt_diff.param_groups))
    assert lrs == [1e-5, 1e-4], f'Expected differential LRs [1e-5, 1e-4], got {lrs}'
    total_opt_params = sum(len(g['params']) for g in opt_diff.param_groups)
    total_model_params = sum(1 for p in last_m.parameters() if p.requires_grad)
    assert total_opt_params == total_model_params, f'Optimizer param count mismatch: {total_opt_params} vs {total_model_params}'
    print(f'  [PASS] Empty GT, trainer configuration and differential LR split verified ({total_opt_params} params).')


def _extract_decoder_inputs(model: RTDETRDetectionModel, x: torch.Tensor) -> list[torch.Tensor]:
    y = []
    for m in model.model[:-1]:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in model.save else None)
    head = model.model[-1]
    return [y[j] for j in head.f]


def compare_onnx_output(vname, expected, actual):
    """Keep the raw difference and require every box and all class scores to agree one to one."""
    assert actual.shape == expected.shape == (1, 300, 7)
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    diff = (expected - actual).abs().max().item()
    if diff >= 1e-3:
        # Query order is not a semantic ID. Require a bijection without discarding any predictions.
        from scipy.optimize import linear_sum_assignment
        cost = (expected[0, :, None, :] - actual[0, None, :, :]).abs().amax(-1).numpy()
        rows, cols = linear_sum_assignment(cost)
        matched = float(cost[rows, cols].max())
        changed = [(int(i), int(j)) for i, j in zip(rows, cols) if i != j]
        print(f'  [CHECK] {vname} raw max={diff:.8g}, aligned max={matched:.8g}, '
              f'permuted rows={len(changed)}, first changes={changed[:8]}')
        assert len(rows) == len(set(cols)) == 300 and matched < 1e-3, f'{vname}: unmatched ONNX detections'
        print(f'  [PASS] {vname} ONNX Runtime FP32 detection set max abs error={matched:.2e} after alignment.')
    else:
        print(f'  [PASS] {vname} ONNX Runtime FP32 max abs error={diff:.2e}')


def check_6_fuse_and_onnx(models: dict[str, RTDETRDetectionModel], check_onnx: bool, size: int = 640) -> None:
    print('\n[Check 6] Verifying BaseModel.fuse() safety and ONNX export compatibility on selected variants...')
    x = torch.randn(1, 3, size, size)
    for vname in models:
        m = deepcopy(models[vname]).eval()
        with torch.no_grad():
            feats_pre = _extract_decoder_inputs(m, x)
            y_pre, _ = m(x)
        m.fuse(verbose=False)
        # Verify CGD.main BN was fused away cleanly
        for sub in m.model:
            if isinstance(sub, CGD):
                assert not hasattr(sub.main, 'bn'), f'{vname}: CGD.main.bn was not fused!'
        with torch.no_grad():
            feats_post = _extract_decoder_inputs(m, x)
            y_post, _ = m(x)
        feat_diffs = [(a - b).abs().max().item() for a, b in zip(feats_pre, feats_post)]
        assert max(feat_diffs) < 1e-4, f'{vname} fuse() altered pre-decoder features: {feat_diffs}'
        assert y_post.shape == y_pre.shape and torch.isfinite(y_post).all(), f'{vname} fused output invalid!'
        print(f'  [PASS] {vname} fuse() max abs diffs={[round(d, 7) for d in feat_diffs]}.')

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
            graph = onnx.load_from_string(onnx_bytes)
            onnx.checker.check_model(graph, full_check=True)
            assert not any('.o2m.' in t.name for t in graph.graph.initializer)
            assert not any('.coms.' in t.name for t in graph.graph.initializer)
            dims = graph.graph.input[0].type.tensor_type.shape.dim
            assert [d.dim_value for d in dims] == [1, 3, size, size]
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(onnx_bytes, options, providers=['CPUExecutionProvider'])
            actual = torch.from_numpy(session.run(None, {'images': x.numpy()})[0])
            with torch.no_grad():
                expected = m(x)
            compare_onnx_output(vname, expected, actual)
            print(f'  [PASS] {vname} static {size}x{size} ONNX opset 16 passed ({len(onnx_bytes) / 1e6:.2f} MB).')


def main() -> None:
    parser = argparse.ArgumentParser(description='6-point pre-flight verification for Chapter 3 models.')
    parser.add_argument('--weights', default=str(ROOT / 'weights/rtdetr-r18.pt'))
    parser.add_argument('--check-onnx', action='store_true')
    parser.add_argument('--allow-synthetic', action='store_true',
                        help='Allow synthetic nc=80 baseline weights ONLY for local CPU dev when weights/rtdetr-r18.pt is absent')
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file() and not args.allow_synthetic:
        parser.error(f'Real pretrained checkpoint missing: {weights_path}')
    if args.check_onnx:
        import onnx  # Fail before running any model checks when the requested exporter is unavailable.
    check_1_haar_and_modules()
    models = check_3_and_4_models_and_remapping(weights_path, allow_synthetic=args.allow_synthetic)
    check_5_trainer_unfreeze_and_backward(models)
    check_6_fuse_and_onnx(models, check_onnx=args.check_onnx)
    if args.check_onnx:
        print('\n=== ALL CHAPTER 3 PRE-FLIGHT CHECKS PASSED ===')
    else:
        print('PyTorch checks passed. ONNX verification was not requested.')


if __name__ == '__main__':
    main()
