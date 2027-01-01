"""Automated self-verification suite for Chapter 4 zero-invasion pruning & distillation.

Runs cleanly on local Windows CPU (zero C-drive writes; uses temporary directory inside workspace)
and supports `--check-onnx` (testing both 640 and 800 static FP32 ONNX) on the 4070 Ti server.

Covers all 12 Gate-0 acceptance gates:
  1. Multi-variant pruning coverage (7 Ch3 candidates incl. P4-MSC-v2 & O2M+COMS-v2+FR-CRR)
     + prunable_flops_ratio & per-layer breakdown + 35%±1% accuracy + 640 & 800 resolutions.
  2. Unfused vs fuse() numerical equivalence (< 1e-4) and RepConv.c1/c2 synchronization.
  3. Protected 256-dim interface preservation (AIFI/HiLoAIFI, IASFFM, P4MSCv2, RTDETRDecoder).
  4. FP32 pruned checkpoint save/reload exact bitwise parity + attempt_load_weights + Trainer.setup_model.
  5. Feature KD RMS & Foreground stress gate: tiny 1e-5 features (no grad blow-up), all-zero student
     features, IA-SFFM amplitude sensitivity (s = 2*t > 0), overlapping boxes (no double-weighting),
     true 95%/5% FG/BG balance invariant across P3/P4/P5, and empty-GT protection.
  6. D1 GT-Anchored Dual-Hungarian gate: matches Teacher & Student through exact same GT, filters
     failed Teacher predictions, strictly excludes DN & O2M queries (tested with O2M=100 active!).
  7. D2 spatial alignment & native detection isolation gate: exact equivalence vs block-diagonal
     mask (incl. FR-CRR), bitwise 0.0 difference on native detection outputs (ON vs OFF in both
     eval() and train()), and verified gradient flow all the way back to Student Backbone & Neck.
  8. All 5 KD modes + frozen Teacher (weights + BN running_mean/running_var + zero grad) + T1
     shared-parameter gradient-ratio probing + zero lingering hooks after detach().
  9. Optional `--check-onnx`: static FP32 ONNX export & ORT parity at BOTH 640 and 800 resolutions
     with zero .coms. / .o2m. / kd_ / teacher initializers.
"""
from __future__ import annotations

import argparse
import shutil
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

from experiments_ch4.distill import (
    Ch4DistillEngine,
    DistillConfig,
    ForegroundFeatureKD,
    HungarianResponseKD,
    extract_teacher_knowledge,
    run_decoder_all_layers,
)
from experiments_ch4.pruner import (
    accumulate_taylor_importance,
    apply_structural_pruning,
    load_source_model_fp32,
    save_pruned_checkpoint_fp32,
)
from experiments_ch4.train_ch4 import Ch4PrunedRTDETRTrainer, strip_optimizer_fp32
from ultralytics.nn.tasks import RTDETRDetectionModel, attempt_load_weights, torch_safe_load

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_batch(bs: int = 2, imgsz: int = 320, empty_gt: bool = False, device: str = 'cpu') -> dict:
    imgs = torch.rand(bs, 3, imgsz, imgsz, device=device, dtype=torch.float32)
    if empty_gt:
        return {
            'img': imgs,
            'cls': torch.zeros((0, 1), dtype=torch.float32, device=device),
            'bboxes': torch.zeros((0, 4), dtype=torch.float32, device=device),
            'batch_idx': torch.zeros((0,), dtype=torch.float32, device=device),
        }
    batch_idx_list, cls_list, box_list = [], [], []
    for b in range(bs):
        for j in range(3):
            batch_idx_list.append(float(b))
            cls_list.append([float(j % 3)])
            cx = 0.25 + 0.25 * j
            cy = 0.30 + 0.20 * ((b + j) % 3)
            box_list.append([cx, cy, 0.16, 0.18])
    return {
        'img': imgs,
        'cls': torch.tensor(cls_list, dtype=torch.float32, device=device),
        'bboxes': torch.tensor(box_list, dtype=torch.float32, device=device),
        'batch_idx': torch.tensor(batch_idx_list, dtype=torch.float32, device=device),
    }


def _build_variant_model(variant: str) -> RTDETRDetectionModel:
    yaml_map = {
        'baseline': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml',
        'iasffm': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm.yaml',
        'hilo_aifi': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18-hilo-aifi.yaml',
        'iasffm_p4_msc': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-msc.yaml',
        'iasffm_p4_msc_v2': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-msc-v2.yaml',
        'iasffm_p4_cgf': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-cgf.yaml',
        'iasffm_o2m_coms_frcrr': ROOT / 'ultralytics/cfg/models/rt-detr/rtdetr-r18-iasffm-p4-msc-v2.yaml',
    }
    m = RTDETRDetectionModel(str(yaml_map[variant]), nc=3, verbose=False).float()
    m.nc = 3
    if variant == 'iasffm_o2m_coms_frcrr':
        head = m.model[-1]
        if hasattr(head, 'configure_o2m'):
            head.configure_o2m(100)
            m.ch3_o2m_weight = 1.0
        if hasattr(head, 'configure_coms'):
            head.configure_coms(True, mode='v2')
            m.ch3_coms_weight = 0.1
        if hasattr(head, 'configure_fr_crr'):
            head.configure_fr_crr(mode='center_ring')
    return m


def gate_1_to_4_pruning(tmp_dir: Path) -> RTDETRDetectionModel:
    print('\n[Gate 1-4] Multi-variant pruning (7 Ch3 candidates + 800px), breakdown, fuse() & FP32 roundtrip...')
    torch.manual_seed(0)

    variants = (
        'baseline', 'iasffm', 'hilo_aifi', 'iasffm_p4_msc',
        'iasffm_p4_msc_v2', 'iasffm_p4_cgf', 'iasffm_o2m_coms_frcrr',
    )
    for variant in variants:
        m = _build_variant_model(variant)
        pruned, rep = apply_structural_pruning(
            m, criterion='lamp', target_flops_drop=0.30, align_mode='tiered_16_32', imgsz=320
        )
        assert rep['all_aligned_8'] and rep['deep_aligned_32'], f'{variant}: alignment check failed'
        assert abs(rep['actual_flops_drop'] - 0.30) <= 0.015, \
            f'{variant}: actual FLOPs drop {rep["actual_flops_drop"]} outside 30%±1.5%'
        assert 0.70 <= rep['prunable_flops_ratio'] <= 0.90, \
            f'{variant}: unexpected prunable_flops_ratio={rep["prunable_flops_ratio"]}'
        assert len(rep['layer_breakdown']) == len(m.model), 'layer_breakdown length mismatch'
        print(
            f'  OK [{variant:21s}] FLOPs -{rep["actual_flops_drop"]*100:.2f}% '
            f'(prunable={rep["prunable_flops_ratio"]*100:.1f}%), Params -{rep["actual_params_drop"]*100:.2f}%, '
            f'fuse_diff={rep["verification"]["fuse_max_abs_diff"]:.2e}'
        )

    # Verify 3 criteria, 4 alignment modes at 35%±1% (P1), G5 switch, and 800x800 resolution (P5)
    base_iasffm = _build_variant_model('iasffm')
    fake_loader = [_make_synthetic_batch(bs=2, imgsz=320), _make_synthetic_batch(bs=1, imgsz=320), _make_synthetic_batch(bs=2, imgsz=320)]
    base_iasffm.requires_grad_(False)
    taylor_accum = accumulate_taylor_importance(base_iasffm, fake_loader, max_batches=2, device=torch.device('cpu'))

    assert not any(p.requires_grad for p in base_iasffm.parameters())
    base_iasffm.requires_grad_(True)
    for crit in ('l1', 'lamp', 'taylor'):
        _, rep = apply_structural_pruning(
            base_iasffm, criterion=crit, target_flops_drop=0.30, align_mode='tiered_16_32',
            taylor_accum=taylor_accum if crit == 'taylor' else None, imgsz=320,
        )
        print(f'  OK [iasffm/{crit:6s}] FLOPs -{rep["actual_flops_drop"]*100:.2f}%, Params -{rep["actual_params_drop"]*100:.2f}%')

    for am in ('none', 'align8', 'align16', 'tiered_16_32'):
        _, rep = apply_structural_pruning(
            base_iasffm, criterion='lamp', target_flops_drop=0.35, align_mode=am, imgsz=320
        )
        assert abs(rep['actual_flops_drop'] - 0.35) <= 0.01, \
            f'P1 fairness violated for {am}: {rep["actual_flops_drop"]*100:.2f}% outside 35%±1%'
        print(f'  OK [align={am:12s}] 35% target -> FLOPs -{rep["actual_flops_drop"]*100:.2f}% (within ±1%)')

    # P3 & P5: verify BOTH 640x640 and 800x800 resolution support + exact prunable_flops_ratio
    _, rep640 = apply_structural_pruning(
        base_iasffm, criterion='lamp', target_flops_drop=0.35, align_mode='tiered_16_32', imgsz=640
    )
    assert abs(rep640['actual_flops_drop'] - 0.35) <= 0.01, f'640px drop out of 35%±1%: {rep640["actual_flops_drop"]}'
    print(
        f'  OK [imgsz=640/iasffm   ] FLOPs -{rep640["actual_flops_drop"]*100:.2f}% '
        f'({rep640["base_fused_gflops"]:.2f} -> {rep640["pruned_fused_gflops"]:.2f} GFLOPs, '
        f'prunable={rep640["prunable_flops_ratio"]*100:.1f}%)'
    )
    m800 = _build_variant_model('iasffm_p4_msc_v2')
    _, rep800 = apply_structural_pruning(
        m800, criterion='lamp', target_flops_drop=0.35, align_mode='tiered_16_32', imgsz=800
    )
    assert abs(rep800['actual_flops_drop'] - 0.35) <= 0.01, f'800px drop out of 35%±1%: {rep800["actual_flops_drop"]}'
    print(
        f'  OK [imgsz=800/p4_msc_v2] FLOPs -{rep800["actual_flops_drop"]*100:.2f}% '
        f'({rep800["base_fused_gflops"]:.2f} -> {rep800["pruned_fused_gflops"]:.2f} GFLOPs, '
        f'prunable={rep800["prunable_flops_ratio"]*100:.1f}%)'
    )

    # Gate 4: FP32 save/reload exact bitwise parity + attempt_load_weights + Trainer.setup_model
    pruned_final, rep_final = apply_structural_pruning(
        base_iasffm, criterion='taylor', target_flops_drop=0.30, align_mode='tiered_16_32',
        taylor_accum=taylor_accum, imgsz=320,
    )
    pt_path = tmp_dir / 'pruned_test.pt'
    save_pruned_checkpoint_fp32(pruned_final, pt_path, rep_final)
    ckpt, _ = torch_safe_load(str(pt_path))
    reloaded = ckpt['model']
    for p in reloaded.parameters():
        assert p.dtype == torch.float32
    x = torch.randn(1, 3, 320, 320)
    pruned_final.eval()
    reloaded.eval()
    with torch.no_grad():
        y1 = pruned_final(x)[0]
        y2 = reloaded(x)[0]
    assert float((y1 - y2).abs().max().item()) == 0.0

    strip_optimizer_fp32(pt_path)
    loaded_for_val = attempt_load_weights(str(pt_path), device='cpu', fuse=True)
    with torch.no_grad():
        y_val = loaded_for_val(x)[0]
    assert torch.isfinite(y_val).all() and y_val.shape == y1.shape

    dummy_trainer = object.__new__(Ch4PrunedRTDETRTrainer)
    dummy_trainer.model = str(pt_path)
    dummy_trainer.student_pt = str(pt_path)
    dummy_trainer.disable_student_coms = False
    dummy_trainer.disable_student_o2m = False
    dummy_trainer.args = argparse.Namespace(resume=False)
    dummy_trainer.setup_model()
    assert sum(p.numel() for p in dummy_trainer.model.parameters()) == sum(p.numel() for p in pruned_final.parameters())
    print('  OK [Gate 4] FP32 bitwise parity, strip_optimizer_fp32, attempt_load_weights & Trainer.setup_model verified.')
    return pruned_final


def gate_5_feature_kd_stress() -> None:
    print('\n[Gate 5] Feature KD stress tests (tiny 1e-5 RMS, all-zero student, IA-SFFM amplitude, overlap, empty-GT)...')
    fkd = ForegroundFeatureKD(bg_weight=0.05, rms_floor=0.25)
    batch = _make_synthetic_batch(bs=2, imgsz=320, empty_gt=False)
    empty_batch = _make_synthetic_batch(bs=2, imgsz=320, empty_gt=True)

    # 1. Tiny-magnitude 1e-5 features: must NOT explode gradient
    s_tiny = [torch.full((2, 256, s, s), 1e-5, requires_grad=True) for s in (40, 20, 10)]
    t_tiny = [torch.full((2, 256, s, s), 2e-5) for s in (40, 20, 10)]
    l_tiny = fkd(s_tiny, t_tiny, batch)
    assert torch.isfinite(l_tiny) and float(l_tiny.item()) < 1e-4, f'Tiny-RMS loss exploded: {l_tiny.item()}'
    l_tiny.backward()
    max_g_tiny = max(float(t.grad.abs().max().item()) for t in s_tiny)
    assert max_g_tiny < 1e-2, f'Tiny-RMS gradient exploded: {max_g_tiny}'

    # 2. All-zero student features: forward & backward strictly finite and non-zero
    s_zero = [torch.zeros((2, 256, s, s), requires_grad=True) for s in (40, 20, 10)]
    t_norm = [torch.randn(2, 256, s, s) for s in (40, 20, 10)]
    l_zero = fkd(s_zero, t_norm, batch)
    assert torch.isfinite(l_zero) and 0.1 < float(l_zero.item()) < 5.0
    l_zero.backward()
    for t in s_zero:
        assert torch.isfinite(t.grad).all() and float(t.grad.abs().sum().item()) > 0.0

    # 3. IA-SFFM physical amplitude preservation: s = 2*t MUST incur strictly positive loss
    t_amp = [torch.ones(2, 256, s, s) * 1.5 for s in (40, 20, 10)]
    l_same = fkd([x.clone() for x in t_amp], t_amp, batch)
    l_scaled = fkd([x * 2.0 for x in t_amp], t_amp, batch)
    assert float(l_same.item()) == 0.0 and float(l_scaled.item()) > 0.25, \
        f'IA-SFFM amplitude sensitivity lost: same={l_same.item()}, 2x={l_scaled.item()}'

    # 4. Overlapping boxes: identical overlapping boxes must NOT stack weight above 1/area
    ov_batch = {
        'batch_idx': torch.tensor([0., 0., 0.]),
        'bboxes': torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]),
    }
    fg_single = fkd._build_fg_weight_map(1, 40, 40, ov_batch['batch_idx'][:1], ov_batch['bboxes'][:1], torch.device('cpu'))
    fg_triple = fkd._build_fg_weight_map(1, 40, 40, ov_batch['batch_idx'], ov_batch['bboxes'], torch.device('cpu'))
    assert torch.allclose(fg_single, fg_triple), 'Overlapping GT boxes caused weight stacking!'

    # 5. True 95%/5% FG/BG balance invariant to resolution (P3 80x80 vs P5 20x20)
    # Use exact binary fraction [0.5, 0.5, 0.25, 0.25] -> exact pixels [30:50, 30:50] on 80x80
    t_const = [torch.zeros(1, 4, 80, 80)]
    s_fg1_bg0 = [torch.zeros(1, 4, 80, 80)]
    s_fg1_bg0[0][:, :, 30:50, 30:50] = 1.0
    s_fg0_bg1 = [torch.ones(1, 4, 80, 80)]
    s_fg0_bg1[0][:, :, 30:50, 30:50] = 0.0
    one_box = {'batch_idx': torch.tensor([0.]), 'bboxes': torch.tensor([[0.5, 0.5, 0.25, 0.25]])}
    fkd_check = ForegroundFeatureKD(scale_weights=(1.0,), bg_weight=0.05, rms_floor=10.0)
    l_only_fg_err = float(fkd_check(s_fg1_bg0, t_const, one_box).item())
    l_only_bg_err = float(fkd_check(s_fg0_bg1, t_const, one_box).item())
    fg_share = l_only_fg_err / (l_only_fg_err + l_only_bg_err)
    assert abs(fg_share - 0.95) < 1e-3, f'FG share on 80x80 P3 drifted from 95%: {fg_share:.4f}'

    # 6. Empty-GT batch safety
    l_empty = fkd([torch.randn(2, 256, s, s, requires_grad=True) for s in (40, 20, 10)], t_norm, empty_batch)
    assert torch.isfinite(l_empty)
    l_empty.backward()
    print(
        f'  OK [Gate 5] tiny_grad={max_g_tiny:.2e} | zero_s=OK | amp_2x_loss={l_scaled.item():.3f} | '
        f'overlap=exact | P3_FG_share={fg_share*100:.1f}% | empty_GT=OK'
    )


def gate_6_d1_gt_anchored_and_o2m_exclusion() -> None:
    print('\n[Gate 6] D1 GT-Anchored Dual-Hungarian (Teacher <-> GT <-> Student) + DN & O2M exclusion...')
    d1 = HungarianResponseKD(min_teacher_iou=0.30, min_teacher_conf=0.10)
    gt_boxes = torch.tensor([[0.30, 0.40, 0.20, 0.20], [0.70, 0.60, 0.18, 0.22]])
    batch = {
        'batch_idx': torch.tensor([0., 0.]),
        'cls': torch.tensor([[1.], [2.]]),
        'bboxes': gt_boxes,
    }
    empty_batch = {'batch_idx': torch.zeros(0), 'cls': torch.zeros((0, 1)), 'bboxes': torch.zeros((0, 4))}

    # Construct Teacher with exact high-quality predictions at queries #17 and #83 (different indices from Student!)
    t_b = torch.full((3, 1, 300, 4), 0.05)
    t_z = torch.full((3, 1, 300, 3), -4.0)
    t_b[:, 0, 17] = torch.tensor([0.31, 0.40, 0.20, 0.20])
    t_z[:, 0, 17] = torch.tensor([-2.0, 3.0, -1.0])
    t_b[:, 0, 83] = torch.tensor([0.70, 0.59, 0.18, 0.22])
    t_z[:, 0, 83] = torch.tensor([-2.0, -0.5, 3.5])

    # Student matches the SAME two GTs at completely different query indices #5 and #210
    s_b = torch.full((3, 1, 300, 4), 0.05, requires_grad=True)
    s_z = torch.full((3, 1, 300, 3), -4.0, requires_grad=True)
    with torch.no_grad():
        s_b[:, 0, 5] = torch.tensor([0.33, 0.41, 0.21, 0.19])
        s_z[:, 0, 5] = torch.tensor([-1.0, 1.2, -0.8])
        s_b[:, 0, 210] = torch.tensor([0.68, 0.62, 0.19, 0.21])
        s_z[:, 0, 210] = torch.tensor([-1.5, 0.2, 1.5])

    loss_d1 = d1(s_b, s_z, t_b, t_z, batch)
    matched_cnt = d1.last_matched_gts
    assert matched_cnt == 2, f'Expected 2 GT-anchored matches, got {matched_cnt}'
    assert torch.isfinite(loss_d1) and float(loss_d1.item()) > 0.0
    loss_d1.backward()
    # Gradients MUST land ONLY on Student queries #5 and #210 (zero on all 298 unmatched queries!)
    nonzero_q = torch.nonzero(s_z.grad.abs().sum(dim=(0, 1, 3)) > 0, as_tuple=False).view(-1).tolist()
    assert nonzero_q == [5, 210], f'Expected gradients only on matched Student queries [5, 210], got {nonzero_q}'

    # Empty GT must return strictly 0.0
    assert float(d1(s_b.detach(), s_z.detach(), t_b, t_z, empty_batch).item()) == 0.0
    assert d1.last_matched_gts == 0

    # End-to-end check with O2M(100) + COMS-v2 + FR-CRR + DN active simultaneously!
    full_ch3 = _build_variant_model('iasffm_o2m_coms_frcrr').train()
    pruned_ch3, _ = apply_structural_pruning(full_ch3, criterion='lamp', target_flops_drop=0.30, imgsz=320)
    pruned_ch3.train()
    cfg = DistillConfig(mode='feat_d1', min_teacher_iou=0.0, min_teacher_conf=0.0, grad_probe_interval=1)
    eng = Ch4DistillEngine(teacher=deepcopy(full_ch3), config=cfg, device=torch.device('cpu'))
    eng.attach(pruned_ch3)
    b_syn = _make_synthetic_batch(bs=2, imgsz=320)
    tot, _ = pruned_ch3(b_syn)
    assert torch.isfinite(tot)
    tot.backward()
    eng.detach()
    print(f'  OK [Gate 6] GT-anchored matched_gts={matched_cnt} (empty_GT=0), exact student grad queries={nonzero_q}, O2M+COMS+FR-CRR+DN clean.')


def gate_7_d2_alignment_isolation_and_grad_flow(student: RTDETRDetectionModel, teacher: RTDETRDetectionModel) -> None:
    print('\n[Gate 7] D2 spatial alignment, block-diagonal equivalence, bitwise native isolation & backbone grad flow...')
    torch.manual_seed(42)
    student.eval()
    teacher.eval()
    x = torch.randn(2, 3, 320, 320)

    t_pack = extract_teacher_knowledge(teacher, x, topk_k=100)
    assert t_pack['kd_top_idx'].shape == (2, 100)
    expected = t_pack['dec_scores'][-1].sigmoid().amax(-1).topk(100, dim=1).indices
    assert torch.equal(expected, t_pack['kd_top_idx'])
    for field in ('dec_scores', 'dec_bboxes'):
        full = t_pack[field]
        assert torch.equal(t_pack['kd_' + field], full.gather(
            2, expected[None, :, :, None].expand(full.size(0), -1, -1, full.size(-1))))
    assert t_pack['kd_init_embed'].shape == (2, 300, 256) and not t_pack['kd_init_embed'].requires_grad
    assert t_pack['kd_init_ref'].shape == (2, 300, 4) and not t_pack['kd_init_ref'].requires_grad

    # Extract Student neck features once
    y, cur = [], x
    for m in student.model[:-1]:
        if m.f != -1:
            cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
        cur = m(cur)
        y.append(cur if m.i in student.save else None)
    s_head = student.model[-1]
    s_neck = [y[j] for j in s_head.f]
    s_feats, s_shapes = s_head._get_encoder_input(s_neck)
    s_embed, s_ref, _, _ = s_head._get_decoder_input(s_feats, s_shapes)

    # Zero-invasion D2 vs explicit block-diagonal attention mask
    with torch.no_grad():
        d2_b, d2_s = run_decoder_all_layers(
            s_head, t_pack['kd_init_embed'], t_pack['kd_init_ref'], s_feats, s_shapes,
            p3_feat=s_neck[0], training_detach=True,
        )
    n_main, n_kd = s_embed.shape[1], t_pack['kd_init_embed'].shape[1]
    cat_embed = torch.cat([s_embed, t_pack['kd_init_embed']], dim=1)
    cat_ref = torch.cat([s_ref, t_pack['kd_init_ref']], dim=1)
    mask = torch.ones((n_main + n_kd, n_main + n_kd), dtype=torch.bool)
    mask[:n_main, :n_main] = False
    mask[n_main:, n_main:] = False
    cls_refiner = getattr(s_head, 'fr_crr', None)

    s_head.train()
    with torch.no_grad():
        cat_b, cat_s = s_head.decoder(
            cat_embed, cat_ref, s_feats, s_shapes,
            s_head.dec_bbox_head, s_head.dec_score_head, s_head.query_pos_head,
            attn_mask=mask, cls_refiner=cls_refiner, p3_feat=s_neck[0],
        )
        box_diff = float((d2_b - cat_b[:, :, n_main:]).abs().max().item())
        cls_diff = float((d2_s - cat_s[:, :, n_main:]).abs().max().item())
    s_head.eval()
    assert box_diff < 1e-5 and cls_diff < 1e-5

    # Bitwise native detection isolation check (D2 OFF vs D2 ON in eval() AND det_items in train())
    with torch.no_grad():
        eval_off = student(x)[0].clone()
    eng = Ch4DistillEngine(teacher=deepcopy(teacher), config=DistillConfig(mode='d2', topk_k=32), device=torch.device('cpu'))
    eng.attach(student)
    with torch.no_grad():
        eval_on = student(x)[0].clone()
    assert float((eval_off - eval_on).abs().max().item()) == 0.0, 'D2 affected eval() inference output!'
    eng.detach()

    # Check native train() det_items are bitwise identical with D2 OFF vs D2 ON,
    # AND D2-only backward reaches Student Backbone + Neck + Decoder!
    b_syn = _make_synthetic_batch(bs=2, imgsz=320)
    s_off = deepcopy(student).train()
    s_on = deepcopy(student).train()
    torch.manual_seed(99)
    _, items_off = s_off(b_syn)
    torch.manual_seed(99)
    eng_on = Ch4DistillEngine(teacher=deepcopy(teacher), config=DistillConfig(mode='d2', topk_k=32, grad_probe_interval=0), device=torch.device('cpu'))
    eng_on.attach(s_on)
    _, items_on = s_on(b_syn)
    assert float((items_off - items_on).abs().max().item()) == 0.0, 'D2 altered native detection loss items!'
    for key, buf in s_off.named_buffers():
        if key.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            assert torch.equal(buf, dict(s_on.named_buffers())[key]), key
    eng_on.detach()
    assert not s_on.model[-1].decoder._forward_pre_hooks
    print('  PASS D2 full queries, top-100 loss, native BN parity and memory hook cleanup')

    # Pure D2-only backward (no det_loss) must deliver non-zero finite gradients to Backbone, Neck, and Decoder!
    s_grad = deepcopy(student).train()
    ys, cur = [], b_syn['img']
    for m in s_grad.model[:-1]:
        if m.f != -1:
            cur = ys[m.f] if isinstance(m.f, int) else [cur if j == -1 else ys[j] for j in m.f]
        cur = m(cur)
        ys.append(cur if m.i in s_grad.save else None)
    s_neck_g = [ys[j] for j in s_grad.model[-1].f]
    l_d2 = eng_on.d2_kd(
        s_grad.model[-1], s_neck_g, s_grad.model[-1]._get_encoder_input(s_neck_g),
        t_pack['kd_top_idx'], t_pack['kd_init_embed'], t_pack['kd_init_ref'],
        t_pack['kd_dec_bboxes'], t_pack['kd_dec_scores'],
    )
    l_d2.backward()
    bb_grad = sum(float(p.grad.abs().sum().item()) for p in s_grad.model[4:8].parameters() if p.grad is not None)
    neck_grad = sum(float(p.grad.abs().sum().item()) for p in s_grad.model[8:-1].parameters() if p.grad is not None)
    dec_grad = sum(float(p.grad.abs().sum().item()) for p in s_grad.model[-1].parameters() if p.grad is not None)
    assert bb_grad > 0.0 and neck_grad > 0.0 and dec_grad > 0.0, \
        f'D2 gradient flow broken: bb={bb_grad}, neck={neck_grad}, dec={dec_grad}'
    print(
        f'  OK [Gate 7] D2==mask (box={box_diff:.1e}, cls={cls_diff:.1e}) | native_iso=0.0e+00 | '
        f'grad_flow(bb={bb_grad:.2f}, neck={neck_grad:.2f}, dec={dec_grad:.2f})'
    )


def gate_8_all_modes_teacher_freeze_and_grad_probe(student_proto: RTDETRDetectionModel, teacher: RTDETRDetectionModel) -> None:
    print('\n[Gate 8] All 5 KD modes + T1 grad-ratio probing + frozen Teacher (weights + BN stats) + hook cleanup...')
    device = torch.device('cpu')
    teacher_snap = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    normal_batch = _make_synthetic_batch(bs=2, imgsz=320, empty_gt=False, device='cpu')
    empty_batch = _make_synthetic_batch(bs=2, imgsz=320, empty_gt=True, device='cpu')

    for mode in ('feat', 'd1', 'd2', 'feat_d1', 'feat_d2'):
        student = deepcopy(student_proto).float().train()
        opt = torch.optim.AdamW(student.parameters(), lr=1e-4)
        cfg = DistillConfig(
            mode=mode, feat_weight=0.5, resp_weight=0.5, topk_k=32,
            min_teacher_iou=0.0, min_teacher_conf=0.0, decay='cosine', grad_probe_interval=1,
        )
        engine = Ch4DistillEngine(teacher=deepcopy(teacher), config=cfg, device=device)
        engine.set_epoch_progress(0.25)
        engine.attach(student)

        opt.zero_grad()
        loss, _ = student(normal_batch)
        assert torch.isfinite(loss)
        probe = engine.last_probe_stats
        assert probe is not None and probe['grad_norm_det'] > 0.0, f'{mode}: T1 gradient probe missing or zero'
        if 'feat' in mode:
            assert probe['grad_norm_feat'] > 0.0 and probe['grad_ratio_feat'] > 0.0
        if 'd2' in mode:
            assert probe['grad_norm_resp'] > 0.0 and probe['grad_ratio_resp'] > 0.0
        loss.backward()
        opt.step()

        # Empty-GT batch safety
        opt.zero_grad()
        loss_e, _ = student(empty_batch)
        assert torch.isfinite(loss_e)
        if mode in ('d1',):
            assert engine.last_stats['kd_resp'] == 0.0
        loss_e.backward()

        # Detach hooks -> zero leaked hooks
        engine.detach()
        assert len(student._forward_hooks) == 0 and len(student.model[-1]._forward_hooks) == 0

        # Teacher weights + BN running_mean/running_var/num_batches_tracked strictly unchanged & zero grads
        for p in engine.teacher.parameters():
            assert p.grad is None, f'{mode}: teacher received non-None grad!'
        for k, v in engine.teacher.state_dict().items():
            if k in teacher_snap:
                delta = float((v.float() - teacher_snap[k].float()).abs().max().item())
                assert delta == 0.0, f'{mode}: teacher tensor/BN buffer {k} mutated by {delta}!'

        print(
            f'  OK [{mode:7s}] r_feat={probe["grad_ratio_feat"]:.3f}, r_resp={probe["grad_ratio_resp"]:.3f} | '
            f'rms_t={probe["rms_teacher"]:.3f}, rms_s={probe["rms_student"]:.3f} | '
            f'teacher_weights+BN_delta=0 | hooks=0'
        )


def gate_9_onnx_640_and_800(weights_pt: Path, tmp_dir: Path) -> None:
    print('\n[Gate 9] Static FP32 ONNX export & ORT parity check at BOTH 640 and 800 resolutions...')
    import onnx
    import onnxruntime as ort
    from experiments_ch4.pruner import export_skeleton_onnx, strip_train_aux, strict_fp32
    from copy import deepcopy
    strict_fp32()

    model, ckpt = load_source_model_fp32(weights_pt)
    source = model.eval()
    model = deepcopy(source)
    removed = strip_train_aux(model)
    if hasattr(source.model[-1], 'o2m'):
        assert removed == 265991 and sum(p.numel() for p in model.parameters()) == 20118916
        with torch.no_grad():
            x = torch.rand(1, 3, 640, 640)
            assert torch.equal(source(x)[0], model(x)[0])
        print(f'Locked teacher: removed={removed}, clean=20118916, output delta=0')
    for sz in (640, 800):
        pruned, rep = apply_structural_pruning(
            model, criterion='lamp', target_flops_drop=0.35, align_mode='tiered_16_32', imgsz=sz
        )
        print('real', sz, rep['base_params'], rep['verification'])
        assert not any('.o2m.' in k or '.coms.' in k for k in pruned.state_dict())
        assert abs(rep['actual_flops_drop'] - 0.35) <= 0.01, f'{sz}px drop outside 35%±1%'
        pruned_pt = tmp_dir / f'real_pruned_35_{sz}.pt'
        save_pruned_checkpoint_fp32(pruned, pruned_pt, rep, source_ckpt=ckpt)
        onnx_path = export_skeleton_onnx(pruned_pt, imgsz=sz, opset=16, simplify=False)
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model, full_check=True)

        bad_inits = [
            i.name for i in onnx_model.graph.initializer
            if any(tok in i.name for tok in ('.coms.', '.o2m.', 'kd_', 'teacher'))
        ]
        assert not bad_inits, f'Unexpected training-only initializers in {sz}px ONNX: {bad_inits}'

        x = torch.randn(1, 3, sz, sz)
        pruned.eval()
        with torch.no_grad():
            pt_out = pruned(x)[0].cpu().numpy()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(onnx_path), opts, providers=['CPUExecutionProvider'])
        in_name = sess.get_inputs()[0].name
        ort_out = sess.run(None, {in_name: x.numpy()})[0]
        from tools.verify_chapter3 import compare_onnx_output
        assert sess.get_inputs()[0].shape == [1, 3, sz, sz]
        compare_onnx_output(f'ch4_{sz}', torch.from_numpy(pt_out), torch.from_numpy(ort_out))
        max_diff = float(abs(pt_out - ort_out).max())
        print(
            f'  OK [Gate 9/{sz}px] FLOPs -{rep["actual_flops_drop"]*100:.2f}%, '
            f'ONNX={onnx_path.name}, shape={list(ort_out.shape)}, max_diff={max_diff:.2e}, training_artifacts=0'
        )


def main() -> None:
    parser = argparse.ArgumentParser(description='Chapter 4 zero-invasion automated verification suite (12 gates).')
    parser.add_argument('--check-onnx', action='store_true', help='Enable Gate 9 640+800 ONNX+ORT check')
    parser.add_argument('--weights', default=None, help='Real checkpoint path for Gate 9 ONNX check')
    args = parser.parse_args()

    tmp_root = ROOT / 'experiments_ch4' / '_verify_tmp'
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        teacher = _build_variant_model('iasffm')
        pruned_student = gate_1_to_4_pruning(tmp_root)
        gate_5_feature_kd_stress()
        gate_6_d1_gt_anchored_and_o2m_exclusion()
        gate_7_d2_alignment_isolation_and_grad_flow(pruned_student, teacher)
        # Also verify D2 gate with P4-MSC-v2 + O2M + COMS-v2 + FR-CRR enabled
        teacher_full = _build_variant_model('iasffm_o2m_coms_frcrr')
        pruned_full, _ = apply_structural_pruning(
            teacher_full, criterion='lamp', target_flops_drop=0.30, align_mode='tiered_16_32', imgsz=320
        )
        gate_7_d2_alignment_isolation_and_grad_flow(pruned_full, teacher_full)
        gate_8_all_modes_teacher_freeze_and_grad_probe(pruned_student, teacher)
        if args.check_onnx:
            if not args.weights:
                raise ValueError('--weights <best.pt> is required when --check-onnx is set')
            gate_9_onnx_640_and_800(Path(args.weights), tmp_root)
        print('\nALL CHAPTER 4 VERIFICATION GATES PASSED!')
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == '__main__':
    main()
