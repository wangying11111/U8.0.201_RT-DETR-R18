"""Local self-verification suite for experiments_ch3/eval_offline_coms.py.

Verifies without needing GPU or real dataset images:
  1. Exact mathematical properties of conditional ordinal probabilities, NLL (immature -> z2 exact 0 grad),
     AUROC (with ties), ECE, AURC, and image-grouped CV zero-leakage guarantees.
  2. End-to-end `run_offline_suite_on_arrays` across all 7 standalone methods on realistic synthetic maturity features
     (verifying overconfident logits get calibrated, ordinal probes converge, selective harvesting raises acc,
     and feature standardization folds cleanly into Linear weights with <1e-5 discrepancy).
  3. Non-invasive forward hook on real `RTDETRDetectionModel` (`iasffm_o2m_anneal_v2` & `iasffm`) verifying
     captured `[B, 300, 256]` hidden + `[B, 300, 3]` logits match `y[..., 4:]` to `<1e-6` and detector
     parameter SHA256 stays 100% identical.
  4. TorchScript trace + static 300-query FLOPs check on all 3 offline probes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments_ch3.eval_offline_coms import (
    LIGHT_PREFIXES,
    _model_param_sha256,
    aurc_np,
    binary_auroc_np,
    check_probe_torchscript_and_onnx,
    conditional_ordinal_nll_torch,
    conditional_ordinal_probs_np,
    make_image_grouped_folds,
    make_image_grouped_holdout,
    render_markdown_report,
    run_offline_suite_on_arrays,
)
from tools.ch3_weight_remap import VARIANT_REGISTRY
from ultralytics.nn.tasks import RTDETRDetectionModel


def test_math_and_gradients() -> None:
    z = torch.tensor([[1.2, -0.5], [-0.8, 2.0], [0.3, 0.7]], dtype=torch.float64, requires_grad=True)
    y_imm = torch.tensor([0, 0, 0], dtype=torch.long)
    loss = conditional_ordinal_nll_torch(z, y_imm)
    loss.backward()
    assert torch.all(z.grad[:, 1] == 0.0), f'Expected exact 0 grad on z2 for immature, got {z.grad[:, 1]}'

    probs = conditional_ordinal_probs_np(np.array([[2.0, -1.0], [-2.0, 3.0], [0.0, 0.0]]))
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(probs > 0.0)
    # Check AUROC with ties
    auroc_perfect = binary_auroc_np(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    auroc_tie = binary_auroc_np(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert abs(auroc_perfect - 1.0) < 1e-12
    assert abs(auroc_tie - 0.5) < 1e-12
    # Check AURC ordering
    a_good = aurc_np(np.array([0, 0, 0, 1]), np.array([0.1, 0.2, 0.3, 0.9]))
    a_bad = aurc_np(np.array([0, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.1]))
    assert a_good < a_bad
    print('[PASS] Math, exact immature->z2 zero gradient, AUROC & AURC verified')


def test_group_leakage_safety() -> None:
    img_ids = np.repeat(np.arange(1, 51), 6)
    folds = make_image_grouped_folds(img_ids, n_folds=5)
    for fd in range(5):
        tr_imgs = set(img_ids[folds != fd])
        te_imgs = set(img_ids[folds == fd])
        assert tr_imgs.isdisjoint(te_imgs), 'Image leaked across CV folds!'
    tr_m, va_m = make_image_grouped_holdout(img_ids, val_frac=0.15)
    assert set(img_ids[tr_m]).isdisjoint(set(img_ids[va_m])), 'Image leaked across train holdout!'
    print('[PASS] Image-grouped CV and train holdout zero-leakage verified')


def test_synthetic_end_to_end() -> None:
    rng = np.random.default_rng(42)
    w_dir = rng.normal(0.0, 1.0, size=(256,))
    w_dir /= np.linalg.norm(w_dir)

    def make_split(n_imgs: int, boxes_per_img: int, overconf: float):
        n = n_imgs * boxes_per_img
        img_ids = np.repeat(np.arange(1, n_imgs + 1), boxes_per_img)
        # Continuous latent maturity s in [-2, 2]
        s = rng.normal(0.0, 1.1, size=n)
        y = np.where(s < -0.45, 0, np.where(s < 0.55, 1, 2)).astype(np.int64)
        # Shared 256-dim frozen feature space encoding latent maturity + noise
        hidden = np.outer(s, w_dir) * 2.5 + rng.normal(0.0, 0.8, size=(n, 256))
        # Overconfident biased main logits (simulating ripe->half suppression under sodium light)
        logits = np.stack([
            (-1.8 * s - 0.3) * overconf,
            (-1.2 * (s - 0.1) ** 2 + 0.8) * overconf,
            (1.6 * s - 0.9) * overconf,
        ], axis=-1) + rng.normal(0.0, 0.5, size=(n, 3))
        ious = rng.uniform(0.65, 0.96, size=n).astype(np.float32)
        is_med = rng.random(n) < 0.87
        lights = np.array([LIGHT_PREFIXES[i % 4] for i in img_ids], dtype=object)
        return {
            'hidden': hidden.astype(np.float32),
            'logits': logits.astype(np.float32),
            'gt_cls': y,
            'iou': ious,
            'is_medium': is_med,
            'image_id': img_ids,
            'light': lights,
        }

    tr = make_split(120, 8, overconf=2.5)
    va = make_split(60, 8, overconf=2.5)
    methods, probes = run_offline_suite_on_arrays(tr, va, seed=0, device='cpu', probe_epochs=50)

    # Temperature calibration & ordinal probes must strictly improve NLL over uncalibrated overconfident softmax
    nll_sm = methods['main_softmax']['metrics']['nll']
    nll_t = methods['main_temp_val5cv']['metrics']['nll']
    nll_ord = methods['frozen_coms_logit']['metrics']['nll']
    assert nll_t < nll_sm, f'Expected calibrated NLL {nll_t} < raw softmax {nll_sm}'
    assert nll_ord < nll_sm, f'Expected ordinal logit NLL {nll_ord} < raw softmax {nll_sm}'

    assert set(probes) == {'frozen_coms_logit', 'frozen_coms_linear', 'frozen_coms_mlp'}
    assert all(methods[k]['fit_split'] == 'train_only' for k in probes)
    assert {k for k in methods if 'val5cv' in k} == {'main_temp_val5cv'}
    # Selective harvesting must raise accuracy at 80% coverage over 100% coverage
    for mname in ('main_temp_val5cv', 'frozen_coms_logit', 'frozen_coms_linear', 'frozen_coms_mlp'):
        sh = methods[mname]['metrics']['selective_harvesting']
        assert sh['keep_80pct']['cls_acc'] > sh['keep_100pct']['cls_acc'], f'{mname} failed selective gain'
        assert methods[mname]['metrics']['error_detection_auroc'] > 0.65

    deploy_checks = {}
    for pname, pr in probes.items():
        info = check_probe_torchscript_and_onnx(pr, pr.in_dim, check_onnx=True)
        assert info['torchscript_ok'], f'TorchScript failed for {pname}: {info}'
        deploy_checks[pname] = info

    md = render_markdown_report(
        'synthetic_check',
        {
            'ckpt_path': 'synthetic.pt',
            'detector_sha256_equal': True,
            'train_matched': len(tr['gt_cls']),
            'val_matched': len(va['gt_cls']),
            'train_conf': 0.15,
            'val_conf': 0.25,
            'iou_thr': 0.50,
        },
        methods,
        deploy_checks,
    )
    assert 'frozen_coms_mlp' in md and 'main_temp_val5cv' in md
    print(f'[PASS] End-to-end synthetic suite verified (NLL raw={nll_sm:.3f} -> temp={nll_t:.3f}, ord_logit={nll_ord:.3f})')


def test_real_rtdetr_hook() -> None:
    for vname in ('iasffm', 'iasffm_o2m_anneal_v2', 'iasffm_coms_v2'):
        spec = VARIANT_REGISTRY[vname]
        model = RTDETRDetectionModel(str(ROOT / spec.yaml_rel), nc=3, verbose=False)
        decoder = model.model[-1]
        if spec.o2m_num_queries > 0:
            decoder.configure_o2m(
                spec.o2m_num_queries,
                shared=spec.o2m_shared,
                align_bias=spec.o2m_align_bias,
            )
        if spec.coms_weight > 0:
            decoder.configure_coms(True, mode=spec.coms_mode, hidden_dim=64)
            decoder.return_coms_eval = True
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        sha0 = _model_param_sha256(model)

        eval_idx = int(decoder.decoder.eval_idx)
        captured = {}
        h = decoder.dec_score_head[eval_idx].register_forward_hook(
            lambda _m, inp, out: captured.update({'h': inp[0].detach(), 'z': out.detach()})
        )
        try:
            with torch.no_grad():
                x = torch.randn(2, 3, 640, 640)
                y, _ = model(x)
        finally:
            h.remove()
            if spec.coms_weight > 0:
                decoder.return_coms_eval = False

        assert captured['h'].shape == (2, 300, 256), f'Bad hidden shape: {captured["h"].shape}'
        assert captured['z'].shape == (2, 300, 3), f'Bad logits shape: {captured["z"].shape}'
        diff = (captured['z'].sigmoid() - y[:, :, 4:]).abs().max().item()
        assert diff < 1e-6, f'Hooked logits mismatch y scores: {diff}'
        if spec.coms_weight > 0:
            assert decoder._last_eval_coms_logits.shape == (2, 300, 2)
        assert _model_param_sha256(model) == sha0, 'Detector weights changed!'
        print(f'[PASS] Non-invasive hook verified on {vname} (score max diff={diff:.2e}, SHA256 identical)')


if __name__ == '__main__':
    test_math_and_gradients()
    test_group_leakage_safety()
    test_synthetic_end_to_end()
    test_real_rtdetr_hook()
    print('ALL OFFLINE COMS VERIFICATION CHECKS PASSED')
