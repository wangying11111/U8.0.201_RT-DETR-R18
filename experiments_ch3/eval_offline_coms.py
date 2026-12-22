"""Zero-training-conflict offline COMS calibration & selective-harvesting evaluation (Chapter 3.3).

Evaluates decoupled post-hoc maturity calibration and frozen-feature two-stage COMS probes on ANY
frozen Chapter 3 RT-DETR checkpoint (`R18`, `IA-SFFM`, `IA-SFFM + O2M-Anneal-v2`, or jointly trained
`COMS` checkpoints) WITHOUT modifying a single detector weight or touching `ultralytics/` core code.

Strict anti-leakage guarantees:
  1. The sealed `test` split is never read unless explicitly opted in via `--allow-test-unseal`
     (default strictly enforces `tomato_clean_v2` val: 385 images / 3,582 GT boxes).
  2. Frozen-feature COMS probes (`frozen_coms_linear`, `frozen_coms_mlp`, `frozen_coms_logit`) are
     fitted STRICTLY on matched positive boxes extracted from the `train` split (3,105 images) with
     an internal image-grouped approximately 85/15 split for early stopping — ZERO peeking at `val`.
  3. Post-hoc temperature scaling is evaluated BOTH strictly out-of-sample (fitted on `train`, tested
     on `val`) AND via deterministic 5-fold image-grouped cross-validation on `val` (no two boxes from
     the same image ever cross fold boundaries).
  4. Detector weights are SHA256-fingerprinted before and after to check detector state integrity.

Compared methods (all evaluated on identical greedy 1-to-1 matched positive fruits):
  - `main_raw`             : Uncalibrated normalized main-head sigmoids (0 params)
  - `main_softmax`         : Uncalibrated softmax over raw main-head logits (0 params)
  - `main_temp_train`      : Temperature-scaled main logits, T fitted strictly on `train` (1 param)
  - `main_temp_val5cv`     : Temperature-scaled main logits, T fitted via 5-fold image-grouped CV on `val` (1 param)
  - `frozen_coms_logit`    : 3->2 conditional ordinal logit calibrator fitted on `train` (8 params)
  - `frozen_coms_linear`   : Frozen 256->2 linear COMS probe fitted strictly on `train` features (514 params)
  - `frozen_coms_mlp`      : Frozen 256->64->2 MLP COMS probe fitted strictly on `train` features (16,706 params)
  - `joint_coms`           : (Auto-included only if checkpoint already carries a jointly trained `decoder.coms`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VAL_IMAGES_EXPECTED = 385
VAL_BOXES_EXPECTED = 3582
TRAIN_IMAGES_EXPECTED = 3105
CLASS_NAMES = ('immature', 'half', 'ripe')
MATURITY_VALUES = np.array([0.0, 0.5, 1.0], dtype=np.float64)
LIGHT_PREFIXES = ('自然光', '人工光', '微弱光', '钠黄光')


# ---------------------------------------------------------------------------
# Pure math & probability utilities
# ---------------------------------------------------------------------------

def _iou_xywh_matrix(gt_xywh: np.ndarray, pred_xywh: np.ndarray) -> np.ndarray:
    """Pairwise IoU between Gx4 and Px4 boxes in [x, y, w, h] pixel coordinates."""
    if gt_xywh.size == 0 or pred_xywh.size == 0:
        return np.zeros((len(gt_xywh), len(pred_xywh)), dtype=np.float64)
    gx1, gy1 = gt_xywh[:, 0:1], gt_xywh[:, 1:2]
    gx2, gy2 = gx1 + np.maximum(gt_xywh[:, 2:3], 0.0), gy1 + np.maximum(gt_xywh[:, 3:4], 0.0)
    px1, py1 = pred_xywh[None, :, 0], pred_xywh[None, :, 1]
    px2, py2 = px1 + np.maximum(pred_xywh[None, :, 2], 0.0), py1 + np.maximum(pred_xywh[None, :, 3], 0.0)
    iw = np.maximum(0.0, np.minimum(gx2, px2) - np.maximum(gx1, px1))
    ih = np.maximum(0.0, np.minimum(gy2, py2) - np.maximum(gy1, py1))
    inter = iw * ih
    ga = np.maximum(gt_xywh[:, 2:3], 0.0) * np.maximum(gt_xywh[:, 3:4], 0.0)
    pa = np.maximum(pred_xywh[None, :, 2], 0.0) * np.maximum(pred_xywh[None, :, 3], 0.0)
    return inter / np.maximum(ga + pa - inter, 1e-12)


def conditional_ordinal_probs_np(z: np.ndarray) -> np.ndarray:
    """Convert [N, 2] conditional logits (z1, z2) to strictly monotonic 3-class probs [N, 3].

    p1 = P(Y >= 1) = sigmoid(z1)
    p2 = P(Y >= 2) = p1 * sigmoid(z2)
    P(Y=0) = 1 - p1, P(Y=1) = p1 - p2, P(Y=2) = p2.
    """
    z = np.asarray(z, dtype=np.float64)
    z1 = np.clip(z[:, 0], -50.0, 50.0)
    z2 = np.clip(z[:, 1], -50.0, 50.0)
    p1 = 1.0 / (1.0 + np.exp(-z1))
    q2 = 1.0 / (1.0 + np.exp(-z2))
    p2 = p1 * q2
    probs = np.stack([1.0 - p1, p1 - p2, p2], axis=-1)
    probs = np.clip(probs, 1e-12, 1.0)
    return probs / probs.sum(axis=-1, keepdims=True)


def conditional_ordinal_nll_torch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact IoU-weighted Conditional Ordinal NLL (CORN-equivalent, Shi et al., PR 2023).

    Gate 1: y >= 1 vs y == 0 on all matched positives.
    Gate 2: y == 2 vs y == 1 strictly conditioned on y >= 1 (exact 0 gradient from immature).
    """
    z1 = logits[:, 0]
    z2 = logits[:, 1]
    t1 = (targets >= 1).to(dtype=logits.dtype)
    nll1 = F.binary_cross_entropy_with_logits(z1, t1, reduction='none')

    ge1 = (targets >= 1).to(dtype=logits.dtype)
    t2 = (targets >= 2).to(dtype=logits.dtype)
    nll2 = F.binary_cross_entropy_with_logits(z2, t2, reduction='none') * ge1

    loss_per = nll1 + nll2
    if sample_weights is not None:
        w = sample_weights.to(dtype=logits.dtype)
        return (loss_per * w).sum() / w.sum().clamp_min(1e-6)
    return loss_per.mean()


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    ex = np.exp(scaled)
    probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
    return np.clip(probs, 1e-12, 1.0)


def normalize_sigmoid_probs_np(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -50.0, 50.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    probs = sig / np.maximum(sig.sum(axis=-1, keepdims=True), 1e-12)
    return np.clip(probs, 1e-12, 1.0)


def predictive_entropy_np(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    return -(p * np.log(p)).sum(axis=-1)


def binary_auroc_np(y_true_bin: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact rank-based AUROC (handles ties via mid-ranks; zero scipy/sklearn dependency)."""
    y = np.asarray(y_true_bin, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[y == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def expected_calibration_error_np(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Standard 10-bin top-label Expected Calibration Error (Guo et al., ICML 2017)."""
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def aurc_np(errors_01: np.ndarray, uncertainty: np.ndarray) -> float:
    """Area Under Risk-Coverage Curve (Geifman & El-Yaniv, NeurIPS 2017). Lower is better."""
    err = np.asarray(errors_01, dtype=np.float64)
    unc = np.asarray(uncertainty, dtype=np.float64)
    n = len(err)
    if n == 0:
        return 0.0
    order = np.argsort(unc, kind='mergesort')
    cum_err = np.cumsum(err[order])
    risks = cum_err / np.arange(1, n + 1, dtype=np.float64)
    return float(risks.mean())


def make_image_grouped_folds(image_ids: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Deterministic image-grouped K-fold assignment (no image spans two folds)."""
    uniq = sorted(set(int(x) for x in image_ids))
    img_to_fold = {img_id: idx % n_folds for idx, img_id in enumerate(uniq)}
    return np.array([img_to_fold[int(x)] for x in image_ids], dtype=np.int64)


def make_image_grouped_holdout(image_ids: np.ndarray, val_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic image-grouped train/inner-val boolean masks inside `train` split."""
    uniq = sorted(set(int(x) for x in image_ids))
    stride = max(2, int(round(1.0 / max(val_frac, 1e-3))))
    val_imgs = {img_id for idx, img_id in enumerate(uniq) if idx % stride == 0}
    if not val_imgs and len(uniq) > 1:
        val_imgs = {uniq[-1]}
    val_mask = np.array([int(x) in val_imgs for x in image_ids], dtype=bool)
    train_mask = ~val_mask
    if not train_mask.any():
        train_mask = np.ones_like(val_mask, dtype=bool)
        val_mask = np.zeros_like(val_mask, dtype=bool)
    return train_mask, val_mask


# ---------------------------------------------------------------------------
# Offline calibrators & frozen-feature COMS probes
# ---------------------------------------------------------------------------

def fit_temperature_scalar(
    logits: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray | None = None,
    max_iter: int = 200,
) -> float:
    """Fit single positive temperature T minimizing 3-class NLL via L-BFGS."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.long)
    w = torch.tensor(weights, dtype=torch.float64) if weights is not None else None
    log_t = nn.Parameter(torch.zeros(1, dtype=torch.float64))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=max_iter, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        t = torch.exp(log_t.clamp(-3.0, 3.0))
        loss_per = F.cross_entropy(z / t, y, reduction='none')
        loss = (loss_per * w).sum() / w.sum().clamp_min(1e-6) if w is not None else loss_per.mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t.detach().clamp(-3.0, 3.0)).item())


class OfflineCOMSProbe(nn.Module):
    """Standalone lightweight conditional ordinal probe for frozen features or main logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(inplace=False),
                nn.Dropout(float(dropout)),
                nn.Linear(self.hidden_dim, 2),
            )
            nn.init.xavier_uniform_(self.net[0].weight)
            nn.init.constant_(self.net[0].bias, 0.0)
            nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
            with torch.no_grad():
                self.net[-1].bias[0] = math.log(2.0)
                self.net[-1].bias[1] = 0.0
        else:
            self.net = nn.Linear(self.in_dim, 2)
            nn.init.xavier_uniform_(self.net.weight)
            with torch.no_grad():
                self.net.bias[0] = math.log(2.0)
                self.net.bias[1] = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_offline_coms_probe(
    features: np.ndarray,
    targets: np.ndarray,
    image_ids: np.ndarray,
    ious: np.ndarray | None = None,
    hidden_dim: int = 0,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.1,
    seed: int = 0,
    device: str = 'cpu',
) -> tuple[OfflineCOMSProbe, dict[str, Any]]:
    """Train a frozen-feature offline COMS probe with strict image-grouped inner early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    tr_mask, va_mask = make_image_grouped_holdout(image_ids, val_frac=0.15)
    x_tr = torch.tensor(features[tr_mask], dtype=torch.float32)
    y_tr = torch.tensor(targets[tr_mask], dtype=torch.long)
    w_tr = torch.tensor(ious[tr_mask], dtype=torch.float32) if ious is not None else torch.ones_like(y_tr, dtype=torch.float32)

    has_inner_val = bool(va_mask.any())
    if has_inner_val:
        x_va = torch.tensor(features[va_mask], dtype=torch.float32, device=dev)
        y_va = torch.tensor(targets[va_mask], dtype=torch.long, device=dev)
        w_va = torch.tensor(ious[va_mask], dtype=torch.float32, device=dev) if ious is not None else torch.ones_like(y_va, dtype=torch.float32)

    # Standardize input features using probe-train statistics only (folded into first Linear after fitting)
    mean_tr = x_tr.mean(dim=0, keepdim=True)
    std_tr = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)

    x_tr_norm = (x_tr - mean_tr) / std_tr
    if has_inner_val:
        x_va_norm = (x_va - mean_tr.to(dev)) / std_tr.to(dev)

    if hidden_dim == 0:
        # Strictly convex IoU-weighted Conditional Ordinal NLL + L2: solve globally via L-BFGS
        # Select L2 regularization strictly on internal train holdout (zero val peeking).
        l2_grid = (1e-4, 1e-3, 1e-2, 5e-2, 2e-1)
        x_tr_d = x_tr_norm.to(dtype=torch.float64, device=dev)
        y_tr_d = y_tr.to(device=dev)
        w_tr_d = w_tr.to(dtype=torch.float64, device=dev)
        if has_inner_val:
            x_va_d = x_va_norm.to(dtype=torch.float64, device=dev)
            y_va_d = y_va.to(device=dev)
            w_va_d = w_va.to(dtype=torch.float64, device=dev)

        best_loss = float('inf')
        best_state = None
        best_l2 = l2_grid[0]
        for l2 in l2_grid:
            cand = OfflineCOMSProbe(in_dim=features.shape[1], hidden_dim=0, dropout=0.0).to(device=dev, dtype=torch.float64)
            opt = torch.optim.LBFGS(cand.parameters(), lr=0.5, max_iter=200, line_search_fn='strong_wolfe')

            def closure():
                opt.zero_grad()
                logits = cand(x_tr_d)
                loss = conditional_ordinal_nll_torch(logits, y_tr_d, w_tr_d)
                reg = 0.5 * l2 * (cand.net.weight ** 2).sum()
                total = loss + reg
                total.backward()
                return total

            opt.step(closure)
            cand.eval()
            with torch.no_grad():
                eval_loss = float(
                    conditional_ordinal_nll_torch(
                        cand(x_va_d if has_inner_val else x_tr_d),
                        y_va_d if has_inner_val else y_tr_d,
                        w_va_d if has_inner_val else w_tr_d,
                    ).item()
                )
            if eval_loss < best_loss:
                best_loss = eval_loss
                best_l2 = l2
                best_state = {k: v.detach().float().cpu().clone() for k, v in cand.state_dict().items()}

        model = OfflineCOMSProbe(in_dim=features.shape[1], hidden_dim=0, dropout=0.0)
        model.load_state_dict(best_state)
        model.eval()
        best_epoch = 1
        extra_meta = {'solver': 'lbfgs_convex', 'best_l2': float(best_l2)}
    else:
        model = OfflineCOMSProbe(in_dim=features.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(dev)
        eff_bs = min(batch_size, max(32, len(x_tr) // 8))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

        best_loss = float('inf')
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = 0
        patience = 25
        stale = 0
        n_tr = len(x_tr)
        gen = torch.Generator().manual_seed(seed)

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, generator=gen)
            tr_loss_sum = 0.0
            tr_count = 0
            for s in range(0, n_tr, eff_bs):
                idx = perm[s:s + eff_bs]
                xb = x_tr_norm[idx].to(dev)
                yb = y_tr[idx].to(dev)
                wb = w_tr[idx].to(dev)
                opt.zero_grad()
                logits = model(xb)
                loss = conditional_ordinal_nll_torch(logits, yb, wb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_loss_sum += float(loss.item()) * len(idx)
                tr_count += len(idx)
            sched.step()

            model.eval()
            with torch.no_grad():
                if has_inner_val:
                    val_loss = float(conditional_ordinal_nll_torch(model(x_va_norm), y_va, w_va).item())
                else:
                    val_loss = tr_loss_sum / max(tr_count, 1)

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        extra_meta = {'solver': 'adamw_cosine', 'weight_decay': float(weight_decay)}

    # Fold standardization into first Linear layer so deployment takes raw features directly (0 extra ops!)
    with torch.no_grad():
        first_linear = model.net[0] if isinstance(model.net, nn.Sequential) else model.net
        inv_std = (1.0 / std_tr.squeeze(0)).to(first_linear.weight)
        mu = mean_tr.squeeze(0).to(first_linear.weight)
        w_orig = first_linear.weight.data.clone()
        b_orig = first_linear.bias.data.clone()
        first_linear.weight.data = w_orig * inv_std.unsqueeze(0)
        first_linear.bias.data = b_orig - (w_orig * inv_std.unsqueeze(0)) @ mu

    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        'in_dim': int(features.shape[1]),
        'hidden_dim': int(hidden_dim),
        'params': int(n_params),
        'train_samples': int(tr_mask.sum()),
        'inner_val_samples': int(va_mask.sum()),
        'best_epoch': int(best_epoch),
        'best_inner_val_nll': float(best_loss),
        **extra_meta,
    }
    return model.cpu(), meta


@torch.no_grad()
def predict_probe_probs(model: OfflineCOMSProbe, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = torch.tensor(features, dtype=torch.float32)
    z = model(x).numpy()
    return conditional_ordinal_probs_np(z), z


# ---------------------------------------------------------------------------
# Comprehensive evaluation of a probability distribution on matched fruits
# ---------------------------------------------------------------------------

def evaluate_probability_method(
    probs: np.ndarray,
    gt_cls: np.ndarray,
    is_medium: np.ndarray,
    lights: np.ndarray,
    keep_fracs: tuple[float, ...] = (1.00, 0.95, 0.90, 0.85, 0.80, 0.75),
    use_main_cls_for_decision: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute maturity accuracy, calibration, ripe-pick safety, and selective harvesting curves."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    gt = np.asarray(gt_cls, dtype=np.int64)
    gt_m = MATURITY_VALUES[gt]
    pred_cls = probs.argmax(axis=-1) if use_main_cls_for_decision is None else np.asarray(use_main_cls_for_decision, dtype=np.int64)
    exp_m = probs @ MATURITY_VALUES
    ent = predictive_entropy_np(probs)
    n = len(gt)
    if n == 0:
        return {'matched': 0}

    correct = (pred_cls == gt)
    errors = (~correct).astype(np.int64)

    # Confusion matrix (3x3)
    cm = np.zeros((3, 3), dtype=np.int64)
    for g, p in zip(gt, pred_cls):
        cm[g, p] += 1

    # Macro F1 across 3 maturity classes
    f1s = []
    for c in range(3):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        f1s.append(float(2 * tp / max(2 * tp + fp + fn, 1)))

    # Calibration metrics
    nll = float(-np.log(probs[np.arange(n), gt]).mean())
    one_hot = np.eye(3, dtype=np.float64)[gt]
    brier = float(((probs - one_hot) ** 2).sum(axis=-1).mean())
    ece = expected_calibration_error_np(probs, gt, n_bins=10)

    # Ripe harvesting precision (1 - unripe pick error rate) & recall
    ripe_pred_mask = (pred_cls == 2)
    ripe_gt_mask = (gt == 2)
    ripe_tp = int((ripe_pred_mask & ripe_gt_mask).sum())
    ripe_prec = float(ripe_tp / ripe_pred_mask.sum()) if ripe_pred_mask.any() else None
    ripe_rec = float(ripe_tp / ripe_gt_mask.sum()) if ripe_gt_mask.any() else None

    # Entropy separation & threshold-free selective metrics
    h_corr = float(ent[correct].mean()) if correct.any() else None
    h_wrong = float(ent[~correct].mean()) if (~correct).any() else None
    h_ratio = float(h_wrong / max(h_corr, 1e-12)) if (h_corr is not None and h_wrong is not None) else None
    auroc_err = binary_auroc_np(errors, ent)
    aurc_val = aurc_np(errors, ent)

    # Risk-Coverage selective harvesting table
    ent_order = np.argsort(ent, kind='mergesort')
    selective = {}
    for frac in keep_fracs:
        k = max(1, int(round(n * frac)))
        sub = ent_order[:k]
        sub_gt = gt[sub]
        sub_pred = pred_cls[sub]
        sub_ripe_pred = (sub_pred == 2)
        sub_ripe_prec = float((sub_gt[sub_ripe_pred] == 2).mean()) if sub_ripe_pred.any() else None
        sub_ripe_kept = float(((sub_gt == 2) & (sub_pred == 2)).sum() / max(int(ripe_gt_mask.sum()), 1))
        half_ripe_err = int(((sub_gt == 1) & (sub_pred == 2)).sum() + ((sub_gt == 2) & (sub_pred == 1)).sum())
        selective[f'keep_{int(round(frac * 100))}pct'] = {
            'keep_frac': float(frac),
            'abstain_frac': float(round(1.0 - frac, 4)),
            'count': int(k),
            'entropy_thr': float(ent[sub[-1]]),
            'cls_acc': float((sub_pred == sub_gt).mean()),
            'continuous_mae': float(np.abs(exp_m[sub] - gt_m[sub]).mean()),
            'half_ripe_errors': half_ripe_err,
            'ripe_harvest_precision': sub_ripe_prec,
            'ripe_unripe_error_rate': (1.0 - sub_ripe_prec) if sub_ripe_prec is not None else None,
            'ripe_tp_retention': sub_ripe_kept,
        }

    # Per-lighting uncertainty & abstention profile at global 15% abstention threshold
    thr_85 = selective.get('keep_85pct', {}).get('entropy_thr', float(np.quantile(ent, 0.85)))
    by_light = {}
    for lk in LIGHT_PREFIXES:
        lmask = (lights == lk)
        if not lmask.any():
            continue
        kept_l = lmask & (ent <= thr_85)
        l_ripe_all = lmask & (pred_cls == 2)
        l_ripe_kept = kept_l & (pred_cls == 2)
        by_light[lk] = {
            'count': int(lmask.sum()),
            'mean_entropy': float(ent[lmask].mean()),
            'abstain_rate_at_global_15pct': float((ent[lmask] > thr_85).mean()),
            'acc_all': float((pred_cls[lmask] == gt[lmask]).mean()),
            'acc_kept': float((pred_cls[kept_l] == gt[kept_l]).mean()) if kept_l.any() else None,
            'ripe_prec_all': float((gt[l_ripe_all] == 2).mean()) if l_ripe_all.any() else None,
            'ripe_prec_kept': float((gt[l_ripe_kept] == 2).mean()) if l_ripe_kept.any() else None,
        }

    med = np.asarray(is_medium, dtype=bool)
    return {
        'matched': int(n),
        'cls_acc_all': float(correct.mean()),
        'cls_acc_med': float(correct[med].mean()) if med.any() else None,
        'macro_f1': float(np.mean(f1s)),
        'confusion_matrix': cm.tolist(),
        'adj_imm_half': int(cm[0, 1] + cm[1, 0]),
        'adj_half_ripe': int(cm[1, 2] + cm[2, 1]),
        'ripe_to_half': int(cm[2, 1]),
        'half_to_ripe': int(cm[1, 2]),
        'non_adj_errors': int(cm[0, 2] + cm[2, 0]),
        'continuous_mae_all': float(np.abs(exp_m - gt_m).mean()),
        'continuous_mae_med': float(np.abs(exp_m[med] - gt_m[med]).mean()) if med.any() else None,
        'nll': nll,
        'brier': brier,
        'ece_10bin': ece,
        'ripe_harvest_precision': ripe_prec,
        'ripe_unripe_error_rate': (1.0 - ripe_prec) if ripe_prec is not None else None,
        'ripe_harvest_recall': ripe_rec,
        'mean_entropy_correct': h_corr,
        'mean_entropy_wrong': h_wrong,
        'entropy_wrong_over_correct': h_ratio,
        'error_detection_auroc': auroc_err,
        'aurc': aurc_val,
        'selective_harvesting': selective,
        'by_light': by_light,
    }


def run_offline_suite_on_arrays(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    seed: int = 0,
    device: str = 'cpu',
    probe_epochs: int = 120,
    joint_coms_val_logits: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, OfflineCOMSProbe]]:
    """Run all Method 1 & Method 2 offline calibrators on pre-extracted frozen arrays."""
    tr_h = train_data['hidden']
    tr_z = train_data['logits']
    tr_y = train_data['gt_cls']
    tr_iou = train_data['iou']
    tr_img = train_data['image_id']

    va_h = val_data['hidden']
    va_z = val_data['logits']
    va_y = val_data['gt_cls']
    va_med = val_data['is_medium']
    va_img = val_data['image_id']
    va_light = val_data['light']
    va_main_cls = normalize_sigmoid_probs_np(va_z).argmax(axis=-1)

    methods: dict[str, Any] = {}
    probes: dict[str, OfflineCOMSProbe] = {}

    # 1a. Uncalibrated main-head normalized sigmoids (0 params)
    p_raw = normalize_sigmoid_probs_np(va_z)
    methods['main_raw'] = {
        'category': 'Method 1 (Post-hoc Main Head)',
        'params': 0,
        'fit_split': 'none',
        'metrics': evaluate_probability_method(p_raw, va_y, va_med, va_light),
    }

    # 1b. Uncalibrated main-head softmax over raw logits (0 params)
    p_sm = softmax_np(va_z, temperature=1.0)
    methods['main_softmax'] = {
        'category': 'Method 1 (Post-hoc Main Head)',
        'params': 0,
        'fit_split': 'none',
        'metrics': evaluate_probability_method(p_sm, va_y, va_med, va_light),
    }

    # 1c. Out-of-sample Temperature Scaling (T fitted strictly on train, 1 param)
    t_train = fit_temperature_scalar(tr_z, tr_y, weights=tr_iou)
    p_temp_tr = softmax_np(va_z, temperature=t_train)
    methods['main_temp_train'] = {
        'category': 'Method 1 (Post-hoc Main Head)',
        'params': 1,
        'fit_split': 'train_only',
        'temperature': t_train,
        'metrics': evaluate_probability_method(p_temp_tr, va_y, va_med, va_light),
    }

    # 1d. 5-fold Image-Grouped CV Temperature Scaling on val (1 param, zero same-image leakage)
    folds = make_image_grouped_folds(va_img, n_folds=5)
    p_temp_cv = np.zeros_like(p_sm)
    fold_temps = []
    for fd in range(5):
        te = (folds == fd)
        tr = ~te
        t_fd = fit_temperature_scalar(va_z[tr], va_y[tr])
        fold_temps.append(t_fd)
        p_temp_cv[te] = softmax_np(va_z[te], temperature=t_fd)
    methods['main_temp_val5cv'] = {
        'category': 'Method 1 (Post-hoc Main Head)',
        'params': 1,
        'fit_split': 'val_5fold_image_grouped_cv',
        'fold_temperatures': fold_temps,
        'temperature_mean': float(np.mean(fold_temps)),
        'metrics': evaluate_probability_method(p_temp_cv, va_y, va_med, va_light),
    }

    # 2a. Ultra-lightweight 3->2 Conditional Ordinal Logit Calibrator fitted on train (8 params)
    probe_logit, meta_logit = fit_offline_coms_probe(
        tr_z, tr_y, tr_img, ious=tr_iou, hidden_dim=0,
        epochs=probe_epochs, lr=5e-3, weight_decay=1e-3, seed=seed, device=device,
    )
    p_logit, _ = predict_probe_probs(probe_logit, va_z)
    probes['frozen_coms_logit'] = probe_logit
    methods['frozen_coms_logit'] = {
        'category': 'Method 2 (Frozen-Detector Offline COMS)',
        'params': meta_logit['params'],
        'fit_split': 'train_only',
        'probe_meta': meta_logit,
        'metrics': evaluate_probability_method(p_logit, va_y, va_med, va_light),
        'metrics_main_cls_with_probe_ent': evaluate_probability_method(
            p_logit, va_y, va_med, va_light, use_main_cls_for_decision=va_main_cls,
        ),
    }

    # 2c. Frozen 256->2 Linear COMS Probe fitted strictly on train features (514 params)
    probe_lin, meta_lin = fit_offline_coms_probe(
        tr_h, tr_y, tr_img, ious=tr_iou, hidden_dim=0,
        epochs=probe_epochs, lr=2e-3, weight_decay=2e-2, seed=seed, device=device,
    )
    p_lin, _ = predict_probe_probs(probe_lin, va_h)
    probes['frozen_coms_linear'] = probe_lin
    methods['frozen_coms_linear'] = {
        'category': 'Method 2 (Frozen-Detector Offline COMS)',
        'params': meta_lin['params'],
        'fit_split': 'train_only',
        'probe_meta': meta_lin,
        'metrics': evaluate_probability_method(p_lin, va_y, va_med, va_light),
        'metrics_main_cls_with_probe_ent': evaluate_probability_method(
            p_lin, va_y, va_med, va_light, use_main_cls_for_decision=va_main_cls,
        ),
    }

    # 2d. Frozen 256->64->2 MLP COMS Probe fitted strictly on train features (16,706 params)
    probe_mlp, meta_mlp = fit_offline_coms_probe(
        tr_h, tr_y, tr_img, ious=tr_iou, hidden_dim=64, dropout=0.15,
        epochs=probe_epochs, lr=1.5e-3, weight_decay=2e-2, seed=seed, device=device,
    )
    p_mlp, _ = predict_probe_probs(probe_mlp, va_h)
    probes['frozen_coms_mlp'] = probe_mlp
    methods['frozen_coms_mlp'] = {
        'category': 'Method 2 (Frozen-Detector Offline COMS)',
        'params': meta_mlp['params'],
        'fit_split': 'train_only',
        'probe_meta': meta_mlp,
        'metrics': evaluate_probability_method(p_mlp, va_y, va_med, va_light),
        'metrics_main_cls_with_probe_ent': evaluate_probability_method(
            p_mlp, va_y, va_med, va_light, use_main_cls_for_decision=va_main_cls,
        ),
    }

    # Optional: native jointly trained COMS head if present on checkpoint
    if joint_coms_val_logits is not None:
        p_joint = conditional_ordinal_probs_np(joint_coms_val_logits)
        methods['joint_coms_native'] = {
            'category': 'Baseline Reference (Jointly Trained COMS)',
            'params': int(joint_coms_val_logits.shape[-1]),
            'fit_split': 'joint_e2e_training',
            'metrics': evaluate_probability_method(p_joint, va_y, va_med, va_light),
        }

    return methods, probes


# ---------------------------------------------------------------------------
# Non-invasive frozen detector feature extraction (no ultralytics/ edits!)
# ---------------------------------------------------------------------------

def _model_param_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous().numpy()
        h.update(k.encode('utf-8'))
        h.update(t.tobytes())
    return h.hexdigest()


def _detect_light(filename: str) -> str:
    stem = Path(filename).stem
    for lk in LIGHT_PREFIXES:
        if stem.startswith(lk):
            return lk
    return '其他'


def _load_yolo_split_annotations(img_dir: Path) -> list[dict[str, Any]]:
    """Read YOLO-format label files for a split (`images/<split>` -> `labels/<split>`)."""
    import cv2

    lbl_dir = img_dir.parent.parent / 'labels' / img_dir.name
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f'Missing labels directory: {lbl_dir}')
    img_paths = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')
    )
    items = []
    for idx, img_path in enumerate(img_paths, 1):
        raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'Cannot read image: {img_path}')
        oh, ow = img.shape[:2]
        lbl_path = lbl_dir / f'{img_path.stem}.txt'
        gts = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding='utf-8').splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                x = (cx - bw * 0.5) * ow
                y = (cy - bh * 0.5) * oh
                w = bw * ow
                h = bh * oh
                gts.append({'category_id': cid, 'bbox': [x, y, w, h], 'area': w * h})
        items.append({
            'id': idx,
            'file_name': img_path.name,
            'path': img_path,
            'width': ow,
            'height': oh,
            'annotations': gts,
        })
    return items


def _load_coco_val_items(val_gt_path: Path, val_img_dir: Path) -> list[dict[str, Any]]:
    gt_raw = json.loads(val_gt_path.read_text(encoding='utf-8'))
    if len(gt_raw['images']) != VAL_IMAGES_EXPECTED or len(gt_raw['annotations']) != VAL_BOXES_EXPECTED:
        raise ValueError(
            f'Refusing non-val split in {val_gt_path}: images={len(gt_raw["images"])}, boxes={len(gt_raw["annotations"])}'
        )
    by_img = defaultdict(list)
    for ann in gt_raw['annotations']:
        by_img[ann['image_id']].append({
            'category_id': int(ann['category_id']),
            'bbox': [float(v) for v in ann['bbox']],
            'area': float(ann['area']),
        })
    items = []
    ids = {im['id'] for im in gt_raw['images']}
    if len(ids) != VAL_IMAGES_EXPECTED or not set(by_img) <= ids:
        raise ValueError('Duplicate image ID or unknown image')
    for ix, im in enumerate(gt_raw['images'], 1):
        filename = Path(im['file_name']).name
        items.append({
            'id': ix,
            'file_name': filename,
            'path': val_img_dir / filename,
            'width': int(im['width']),
            'height': int(im['height']),
            'annotations': by_img[im['id']],
        })
    return items


@torch.no_grad()
def extract_frozen_matched_features(
    model: nn.Module,
    items: list[dict[str, Any]],
    device: torch.device,
    imgsz: int = 640,
    batch_size: int = 8,
    conf_thr: float = 0.25,
    iou_thr: float = 0.50,
    max_det_per_img: int = 100,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Run frozen detector in eval mode, hook dec_score_head[eval_idx], collect matched positive features."""
    import cv2

    model.eval()
    decoder = model.model[-1]
    eval_idx = int(getattr(decoder.decoder, 'eval_idx', len(decoder.dec_score_head) - 1))
    target_head = decoder.dec_score_head[eval_idx]

    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, inputs, output):
        captured['hidden'] = inputs[0].detach()
        captured['logits'] = output.detach()

    handle = None
    has_joint_coms = hasattr(decoder, 'coms')
    if has_joint_coms:
        decoder.return_coms_eval = False

    h_list, z_list, y_list, iou_list, med_list, img_list, light_list = [], [], [], [], [], [], []
    joint_coms_list = []

    try:
        for start in range(0, len(items), batch_size):
            batch_items = items[start:start + batch_size]
            imgs = []
            for it in batch_items:
                raw_bytes = np.fromfile(str(it['path']), dtype=np.uint8)
                bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f'Missing image: {it["path"]}')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
                imgs.append(resized)
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous().to(device).float().div_(255.0)
            reference = None
            if conf_thr == 0.25:
                reference = model(x)[0].detach()
            handle = target_head.register_forward_hook(_hook)
            if has_joint_coms:
                decoder.return_coms_eval = True
            captured.clear()
            out = model(x)
            y_pred = out[0] if isinstance(out, (tuple, list)) else out
            handle.remove()
            handle = None
            if has_joint_coms:
                decoder.return_coms_eval = False
            if reference is not None and not torch.equal(reference, y_pred):
                raise RuntimeError('Hook changed raw detection output')
            if 'hidden' not in captured or 'logits' not in captured:
                raise RuntimeError('Forward hook on dec_score_head[eval_idx] was not triggered.')

            assert captured['hidden'].shape[1:] == (300, 256)
            assert torch.allclose(captured['logits'].sigmoid(), y_pred[..., 4:], atol=1e-6, rtol=0)
            boxes_norm = y_pred[:, :, :4].detach().cpu().numpy()  # [B, 300, 4] cxcywh norm
            hidden_b = captured['hidden'].cpu().numpy()           # [B, 300, 256]
            logits_b = captured['logits'].cpu().numpy()           # [B, 300, 3]
            joint_b = (
                decoder._last_eval_coms_logits.detach().cpu().numpy()
                if (has_joint_coms and getattr(decoder, '_last_eval_coms_logits', None) is not None)
                else None
            )

            for bi, it in enumerate(batch_items):
                gts = it['annotations']
                if not gts:
                    continue
                ow, oh = float(it['width']), float(it['height'])
                sc = 1.0 / (1.0 + np.exp(-np.clip(logits_b[bi], -50.0, 50.0)))
                max_conf = sc.max(axis=-1)
                keep = np.where(max_conf >= conf_thr)[0]
                if keep.size == 0:
                    continue
                order = keep[np.argsort(-max_conf[keep])][:max_det_per_img]

                bn = boxes_norm[bi, order]
                pred_xywh = np.stack([
                    (bn[:, 0] - bn[:, 2] * 0.5) * ow,
                    (bn[:, 1] - bn[:, 3] * 0.5) * oh,
                    bn[:, 2] * ow,
                    bn[:, 3] * oh,
                ], axis=-1)
                gt_xywh = np.array([g['bbox'] for g in gts], dtype=np.float64)
                iou_mat = _iou_xywh_matrix(gt_xywh, pred_xywh)

                avail = set(range(len(gts)))
                lk = _detect_light(it['file_name'])
                for pi, qi in enumerate(order):
                    if not avail:
                        break
                    avail_list = list(avail)
                    best_local = avail_list[int(np.argmax(iou_mat[avail_list, pi]))]
                    best_iou = float(iou_mat[best_local, pi])
                    if best_iou >= iou_thr:
                        avail.remove(best_local)
                        g = gts[best_local]
                        h_list.append(hidden_b[bi, qi])
                        z_list.append(logits_b[bi, qi])
                        y_list.append(int(g['category_id']))
                        iou_list.append(best_iou)
                        med_list.append(bool(32.0 ** 2 <= float(g['area']) < 96.0 ** 2))
                        img_list.append(int(it['id']))
                        light_list.append(lk)
                        if joint_b is not None:
                            joint_coms_list.append(joint_b[bi, qi])
    finally:
        if handle is not None:
            handle.remove()
        if has_joint_coms:
            decoder.return_coms_eval = False

    arrays = {
        'hidden': np.asarray(h_list, dtype=np.float32),
        'logits': np.asarray(z_list, dtype=np.float32),
        'gt_cls': np.asarray(y_list, dtype=np.int64),
        'iou': np.asarray(iou_list, dtype=np.float32),
        'is_medium': np.asarray(med_list, dtype=bool),
        'image_id': np.asarray(img_list, dtype=np.int64),
        'light': np.asarray(light_list, dtype=object),
    }
    joint_arr = np.asarray(joint_coms_list, dtype=np.float32) if joint_coms_list else None
    return arrays, joint_arr


def check_probe_torchscript_and_onnx(probe: OfflineCOMSProbe, sample_dim: int, check_onnx: bool = False) -> dict[str, Any]:
    """Verify deployment friendliness of standalone offline COMS head (300 queries static shape)."""
    probe.eval().cpu()
    x = torch.randn(1, 300, sample_dim, dtype=torch.float32)
    with torch.no_grad():
        ref = probe(x)
        traced = torch.jit.trace(probe, x)
        ts_out = traced(x)
        ts_err = float((ref - ts_out).abs().max().item())

    # Estimate MACs/FLOPs on 300 queries (Linear layers only)
    flops = 0
    for m in probe.modules():
        if isinstance(m, nn.Linear):
            flops += 2 * 300 * m.in_features * m.out_features

    info: dict[str, Any] = {
        'params': int(sum(p.numel() for p in probe.parameters())),
        'gflops_300q': float(flops / 1e9),
        'torchscript_max_err': ts_err,
        'torchscript_ok': ts_err < 1e-5,
    }
    if check_onnx:
        import io
        import onnx

        buf = io.BytesIO()
        torch.onnx.export(probe, x, buf, opset_version=16, input_names=['x'], output_names=['coms_logits'])
        onnx_model = onnx.load_from_string(buf.getvalue())
        onnx.checker.check_model(onnx_model, full_check=True)
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        session = ort.InferenceSession(buf.getvalue(), opt, providers=['CPUExecutionProvider'])
        actual = session.run(None, {'x': x.numpy()})[0]
        assert actual.shape == (1, 300, 2)
        np.testing.assert_allclose(actual, ref.numpy(), atol=1e-4, rtol=1e-4)
        info['ort_max_abs'] = float(np.max(np.abs(actual - ref.numpy())))
        ops = sorted({n.op_type for n in onnx_model.graph.node})
        info['onnx_opset16_ok'] = True
        info['onnx_ops'] = ops
    return info


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_markdown_report(
    ckpt_label: str,
    meta: dict[str, Any],
    methods: dict[str, Any],
    deploy_checks: dict[str, Any],
) -> str:
    def pct(v):
        return '—' if v is None else f'{v * 100:.2f}%'

    def flt(v, nd=4):
        return '—' if v is None else f'{v:.{nd}f}'

    lines = [
        f'# 第三章 3.3 离线 COMS 成熟度校准与选择性采摘决策验证（{ckpt_label}）',
        '',
        f"- 冻结检测器权重：`{meta['ckpt_path']}`",
        f"- 冻结完整性校验：评估前后检测器权重 SHA256 严格一致（`{meta['detector_sha256_equal']}`）",
        f"- 训练集匹配正样本数：`{meta['train_matched']}`（`conf >= {meta['train_conf']}`，用于离线拟合探针）",
        f"- 验证集匹配正样本数：`{meta['val_matched']}`（`conf >= {meta['val_conf']}`，`IoU >= {meta['iou_thr']}`，严格防泄露 `val` 集）",
        '',
        '## 1. 全方法总体准确率、校准质量与成熟果采摘安全对比',
        '',
        '| 方法 | 类别 | 参数 | 拟合来源 | 3类准确率 | 连续 MAE ↓ | NLL ↓ | Brier ↓ | ECE ↓ | half↔ripe ↓ | ripe 采摘纯度 ↑ | 错分 AUROC ↑ | AURC ↓ | 熵比(错/对) ↑ |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, entry in methods.items():
        m = entry['metrics']
        lines.append(
            f"| `{name}` | {entry['category']} | {entry['params']} | {entry['fit_split']} | "
            f"{pct(m['cls_acc_all'])} | {flt(m['continuous_mae_all'])} | {flt(m['nll'])} | {flt(m['brier'])} | "
            f"{flt(m['ece_10bin'])} | {m['adj_half_ripe']} | {pct(m['ripe_harvest_precision'])} | "
            f"{flt(m['error_detection_auroc'])} | {flt(m['aurc'])} | {flt(m['entropy_wrong_over_correct'], 2)} |"
        )

    lines += [
        '',
        '## 2. 选择性采摘风险–覆盖率曲线（按预测熵拒识高风险边界果）',
        '',
        '| 方法 | 100% 保留准确率 (ripe纯度) | 95% 保留 (拒识5%) | 90% 保留 (拒识10%) | 85% 保留 (拒识15%) | 80% 保留 (拒识20%) |',
        '|---|---|---|---|---|---|',
    ]
    for name, entry in methods.items():
        sh = entry['metrics']['selective_harvesting']
        cells = []
        for k in ('keep_100pct', 'keep_95pct', 'keep_90pct', 'keep_85pct', 'keep_80pct'):
            row = sh[k]
            cells.append(f"{pct(row['cls_acc'])} ({pct(row['ripe_harvest_precision'])})")
        lines.append(f"| `{name}` | " + ' | '.join(cells) + ' |')

    lines += [
        '',
        '## 3. 探针轻量化与部署兼容性核验（300 Queries 静态输入）',
        '',
        '| 离线探针 | 参数量 | 300 Queries GFLOPs | TorchScript 误差 | ONNX opset 16 |',
        '|---|---:|---:|---:|---|',
    ]
    for pname, info in deploy_checks.items():
        onnx_str = '未测' if 'onnx_opset16_ok' not in info else f"PASS ({', '.join(info['onnx_ops'])})"
        lines.append(
            f"| `{pname}` | {info['params']} | {info['gflops_300q']:.6f} | "
            f"{info['torchscript_max_err']:.2e} | {onnx_str} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description='Zero-training-conflict offline COMS calibration & selective harvesting eval.')
    parser.add_argument('--ckpt', required=True, help='Frozen RT-DETR best.pt checkpoint path')
    parser.add_argument('--data', required=True, help='Frozen tomato_clean_v2.yaml path')
    parser.add_argument('--val-gt', required=True, help='Frozen val_gt.json path (385 images / 3,582 boxes)')
    parser.add_argument('--label', default=None, help='Display label for report')
    parser.add_argument('--device', default='0', help='CUDA index or cpu')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--train-conf', type=float, default=0.15, help='Min conf for matching train positives to fit offline probes')
    parser.add_argument('--val-conf', type=float, default=0.25, help='Evaluation operating conf threshold on val')
    parser.add_argument('--iou-thr', type=float, default=0.50)
    parser.add_argument('--probe-epochs', type=int, default=120)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--check-onnx', action='store_true')
    parser.add_argument('--out-dir', required=True, help='Directory to save offline_coms.json, .md, and fitted probe weights')
    args = parser.parse_args()

    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils import yaml_load

    ckpt_path = Path(args.ckpt).resolve()
    data_yaml = Path(args.data).resolve()
    val_gt_path = Path(args.val_gt).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or ckpt_path.parent.name

    data_cfg = yaml_load(str(data_yaml))
    ds_root = Path(data_cfg.get('path', data_yaml.parent))
    train_img_dir = ds_root / data_cfg['train']
    val_img_dir = ds_root / data_cfg['val']
    if not train_img_dir.is_dir():
        train_img_dir = data_yaml.parent / data_cfg['train']
    if not val_img_dir.is_dir():
        val_img_dir = data_yaml.parent / data_cfg['val']

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if (train_img_dir.resolve() != (data_yaml.parent / 'images/train').resolve()
            or val_img_dir.resolve() != (data_yaml.parent / 'images/val').resolve()
            or digest(data_yaml.parent / 'manifest.csv') != '9a80c754648ab0a5b39dcf43c91907fbe28d3dc26d4989dd12a82575e24d3628'
            or digest(val_gt_path) != 'cce128858f5dd6036b12e23987cc13054f17e616e6572e5c158324d05d21f51d'):
        raise ValueError('Frozen input mismatch')
    import cv2
    cv2.setNumThreads(0)
    train_items = _load_yolo_split_annotations(train_img_dir)
    if len(train_items) != TRAIN_IMAGES_EXPECTED:
        raise ValueError(f'Expected {TRAIN_IMAGES_EXPECTED} train images in tomato_clean_v2, got {len(train_items)}')
    val_items = _load_coco_val_items(val_gt_path, val_img_dir)

    assert not {it['file_name'] for it in train_items} & {it['file_name'] for it in val_items}
    assert sum(len(it['annotations']) for it in train_items) == 28035
    assert len({it['file_name'] for it in val_items}) == VAL_IMAGES_EXPECTED
    ckpt_sha = digest(ckpt_path)
    dev = torch.device(f'cuda:{args.device}' if (args.device != 'cpu' and torch.cuda.is_available()) else 'cpu')
    model, _ = attempt_load_one_weight(str(ckpt_path), device=dev, fuse=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sha_before = _model_param_sha256(model)
    train_data, _ = extract_frozen_matched_features(
        model, train_items, dev, imgsz=args.imgsz, batch_size=args.batch_size,
        conf_thr=args.train_conf, iou_thr=args.iou_thr,
    )
    val_data, joint_coms_val = extract_frozen_matched_features(
        model, val_items, dev, imgsz=args.imgsz, batch_size=args.batch_size,
        conf_thr=args.val_conf, iou_thr=args.iou_thr,
    )
    sha_after = _model_param_sha256(model)
    if sha_before != sha_after:
        raise RuntimeError('Frozen detector weights mutated during offline COMS feature extraction!')

    methods, probes = run_offline_suite_on_arrays(
        train_data, val_data, seed=args.seed, device=str(dev),
        probe_epochs=args.probe_epochs, joint_coms_val_logits=joint_coms_val,
    )

    if hasattr(model.model[-1], 'coms'):
        assert len(joint_coms_val) == len(val_data['gt_cls'])
        methods['joint_coms_native']['params'] = sum(p.numel() for p in model.model[-1].coms.parameters())
    deploy_checks = {}
    for pname, probe in probes.items():
        torch.save({'state_dict': probe.state_dict(), 'in_dim': probe.in_dim, 'hidden_dim': probe.hidden_dim}, out_dir / f'{pname}.pt')
        deploy_checks[pname] = check_probe_torchscript_and_onnx(probe, probe.in_dim, check_onnx=args.check_onnx)

    sha_after = _model_param_sha256(model)
    assert sha_before == sha_after and digest(ckpt_path) == ckpt_sha
    meta = {
        'ckpt_sha256': ckpt_sha, 'state_before': sha_before, 'state_after': sha_after,
        'raw_equal_images': len(val_items) if args.val_conf == 0.25 else None,
        'label': label,
        'ckpt_path': str(ckpt_path),
        'detector_sha256': sha_before,
        'detector_sha256_equal': sha_before == sha_after,
        'train_images': len(train_items),
        'val_images': len(val_items),
        'train_matched': int(len(train_data['gt_cls'])),
        'val_matched': int(len(val_data['gt_cls'])),
        'train_conf': float(args.train_conf),
        'val_conf': float(args.val_conf),
        'iou_thr': float(args.iou_thr),
        'seed': int(args.seed),
    }

    payload = {'meta': meta, 'methods': methods, 'deploy_checks': deploy_checks}
    (out_dir / 'offline_coms.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    md = render_markdown_report(label, meta, methods, deploy_checks)
    (out_dir / 'offline_coms_report.md').write_text(md, encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
