"""Zero-invasion RT-DETR set-prediction collaborative knowledge distillation (Chapter 4).

Requires ZERO modifications to `ultralytics/nn/modules/head.py` or `transformer.py`.
Incorporates all Gate-0 peer-review upgrades:
  1. ForegroundFeatureKD (D1-feat):
       Decoupled foreground/background spatial distillation across the exact 256-dim multi-scale
       Neck outputs received by RTDETRDecoder (automatically capturing IA-SFFM on P3 and
       P4-MSC / P4-MSC-v2 bypass on P4 with zero extra 1x1 adapters):
         - Exact (1 - bg_weight) * L_fg + bg_weight * L_bg balance across P3/P4/P5 and 640/800
           (eliminates background-pixel swamping on high-resolution P3 while preventing double
           area weighting and overlap stacking via torch.maximum);
         - Shared-denominator symmetric level-wise RMS normalization with explicit lower floor
           `rms_floor` (default 0.25): preserves full IA-SFFM physical amplitude calibration
           (F_s == F_t required in both direction and magnitude) while preventing both scale-cheating
           and tiny-feature gradient amplification.
  2. HungarianResponseKD (Scheme D1 — GT-Anchored Dual-Hungarian):
       `Teacher O2O -> Hungarian -> real GT <- Hungarian <- Student O2O`:
         - Anchors Teacher and Student responses through the exact same ground-truth tomato;
         - Weights each matched GT by verified Teacher quality `IoU(t_box, gt_box) * p_t(gt_cls)`
           and filters failed Teacher predictions (`min_teacher_iou`, `min_teacher_conf`);
         - Strictly excludes DN and O2M auxiliary queries; returns 0.0 cleanly on empty-GT batches.
  3. QueryInjectionResponseKD (Scheme D2 — Spatial-Aligned Teacher-Query Injection):
       Feeds all Teacher queries (top-K scored after decoding) `(Query Content,
       Reference Boxes)` (both detached) into Student's DeformableTransformerDecoder operating on
       Student's gradient-carrying Encoder Memory `s_feats`:
         - Runs as an independent auxiliary forward pass (zero BatchNorm inside decoder -> mathematically
           identical to block-diagonal attention masking, ZERO interference with native detection);
         - Automatically invokes `head.fr_crr` on the final layer so FR-CRR refined logits are distilled;
         - Propagates gradients cleanly back through Student Decoder, Neck, and Backbone.
  4. Sampled Shared-Parameter Gradient-Ratio Probing (T1):
       Non-intrusive `torch.autograd.grad(..., retain_graph=True)` sampling on shared Neck output
       weights to log `grad_norm_det`, `grad_norm_feat`, `grad_norm_resp`, `grad_ratio_feat`,
       `grad_ratio_resp`, `rms_teacher`, and `rms_student`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.utils.ops import HungarianMatcher
from ultralytics.nn.modules.block import RepC3
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid
from ultralytics.utils.metrics import bbox_iou


def run_decoder_all_layers(
    head: RTDETRDecoder,
    embed: torch.Tensor,
    refer_bbox: torch.Tensor,
    feats: torch.Tensor,
    shapes: List[List[int]],
    p3_feat: Optional[torch.Tensor] = None,
    training_detach: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run all N decoder layers of RTDETRDecoder and return (dec_bboxes, dec_scores) at every layer.

    Works identically whether `head` is in eval() (Teacher) or train() (Student), and natively
    invokes `head.fr_crr(output, p3_feat, cur_bbox.detach())` on the final layer when present.
    Returns:
        dec_bboxes: [L, B, Q, 4] in normalized xywh [0, 1]
        dec_scores: [L, B, Q, nc] raw classification logits
    """
    decoder = head.decoder
    cls_refiner = getattr(head, 'fr_crr', None)
    output = embed
    dec_bboxes: List[torch.Tensor] = []
    dec_cls: List[torch.Tensor] = []
    last_refined_bbox: Optional[torch.Tensor] = None
    cur_ref = refer_bbox.sigmoid()
    last_idx = decoder.num_layers - 1

    for i, layer in enumerate(decoder.layers):
        output = layer(output, cur_ref, feats, shapes, None, None, head.query_pos_head(cur_ref))
        bbox = head.dec_bbox_head[i](output)
        refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(cur_ref))
        if i == 0 or not training_detach:
            cur_bbox = refined_bbox
        else:
            cur_bbox = torch.sigmoid(bbox + inverse_sigmoid(last_refined_bbox))
        dec_bboxes.append(cur_bbox)

        cls_in = output
        if cls_refiner is not None and p3_feat is not None and i == last_idx:
            # Auxiliary FR-CRR uses batch statistics but must not update them twice.
            tracked = [m for m in cls_refiner.modules()
                       if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training and m.track_running_stats]
            try:
                for m in tracked:
                    m.track_running_stats = False
                cls_in = cls_refiner(output, p3_feat, cur_bbox.detach())
            finally:
                for m in tracked:
                    m.track_running_stats = True
        dec_cls.append(head.dec_score_head[i](cls_in))

        last_refined_bbox = refined_bbox
        cur_ref = refined_bbox.detach() if training_detach else refined_bbox

    return torch.stack(dec_bboxes, dim=0), torch.stack(dec_cls, dim=0)


@torch.no_grad()
def extract_teacher_knowledge(
    teacher: nn.Module,
    imgs: torch.Tensor,
    topk_k: int = 100,
) -> dict:
    """Run frozen eval() teacher once (never invokes COMS / O2M / DN) to extract:
      - Exact multi-scale Neck inputs [P3, P4, P5] entering RTDETRDecoder;
      - All-layer O2O decoder predictions (dec_bboxes, dec_scores);
      - Spatially aligned full Teacher initial queries (Query Content + Reference Boxes)
        ranked by Teacher's final decoder confidence, along with their exact per-layer targets.
    """
    teacher.eval()
    y = []
    x = imgs
    for m in teacher.model[:-1]:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in teacher.save else None)

    head: RTDETRDecoder = teacher.model[-1]
    neck_feats = [y[j] for j in head.f]  # [P3, P4, P5], each (B, 256, H_l, W_l)
    feats, shapes = head._get_encoder_input(neck_feats)
    embed, refer_bbox, _, _ = head._get_decoder_input(feats, shapes)
    dec_bboxes, dec_scores = run_decoder_all_layers(
        head=head,
        embed=embed,
        refer_bbox=refer_bbox,
        feats=feats,
        shapes=shapes,
        p3_feat=neck_feats[0],
        training_detach=False,
    )

    # Select top-K_T queries by Teacher's final refined decoder confidence and gather
    # (embed, refer_bbox, dec_bboxes, dec_scores) using the EXACT same indices for 1:1 spatial alignment.
    bs, nq = int(embed.shape[0]), int(embed.shape[1])
    k = min(int(topk_k), nq)
    final_conf = torch.sigmoid(dec_scores[-1].float()).max(dim=-1).values  # (B, Q)
    top_idx = torch.topk(final_conf, k=k, dim=1, largest=True, sorted=True).indices  # (B, K)

    idx_dec_box = top_idx.unsqueeze(0).unsqueeze(-1).expand(dec_bboxes.shape[0], bs, k, 4)
    idx_dec_cls = top_idx.unsqueeze(0).unsqueeze(-1).expand(dec_scores.shape[0], bs, k, dec_scores.shape[-1])

    return {
        'neck_feats': [f.detach() for f in neck_feats],
        'dec_bboxes': dec_bboxes.detach(),                             # (L, B, Q, 4)
        'dec_scores': dec_scores.detach(),                             # (L, B, Q, nc)
        'kd_init_embed': embed.detach(),   # (B, Q, 256)
        'kd_init_ref': refer_bbox.detach(),  # (B, Q, 4) pre-sigmoid
        'kd_dec_bboxes': torch.gather(dec_bboxes, 2, idx_dec_box).detach(),
        'kd_dec_scores': torch.gather(dec_scores, 2, idx_dec_cls).detach(),
        'kd_top_idx': top_idx.detach(),
    }


def _soft_cls_bce_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """FP32 temperature-softened binary cross-entropy returning per-query loss [N]."""
    t = float(temperature)
    s_l = student_logits.float() / t
    t_p = torch.sigmoid(teacher_logits.float() / t)
    loss_per_cls = F.binary_cross_entropy_with_logits(s_l, t_p, reduction='none')
    return loss_per_cls.mean(dim=-1) * (t * t)


class ForegroundFeatureKD(nn.Module):
    """Decoupled foreground/background multi-scale feature distillation on shared 256-dim [P3, P4, P5].

    Key guarantees:
      - No area double-weighting & no overlap stacking: per-object spatial mass = 1/|Omega_i|
        aggregated across overlapping targets via torch.maximum, then normalized cleanly by
        sum(M_fg) so every distinct target receives balanced supervision.
      - True resolution-invariant FG/BG balance: `(1 - bg_weight) * L_fg + bg_weight * L_bg`
        keeps foreground at 95% and background at 5% across P3 (80x80/100x100), P4, and P5.
      - Shared-denominator symmetric RMS normalization with safe lower floor (`rms_floor=0.25`):
          denom = clamp(sqrt(0.5 * (E[F_t^2] + sg(E[F_s^2]))), min=rms_floor)
        Both F_s and F_t share the SAME scalar `denom`, so IA-SFFM physical amplitude calibration
        is 100% preserved (F_s = 2*F_t still incurs positive loss), while tiny/all-zero features
        never experience gradient blow-up.
    """

    def __init__(
        self,
        scale_weights: Sequence[float] = (1.5, 1.0, 0.5),
        bg_weight: float = 0.05,
        rms_floor: float = 0.25,
    ) -> None:
        super().__init__()
        self.scale_weights = tuple(float(w) for w in scale_weights)
        self.bg_weight = max(0.0, min(1.0, float(bg_weight)))
        self.rms_floor = max(1e-3, float(rms_floor))
        self.last_rms_teacher: float = 0.0
        self.last_rms_student: float = 0.0

    def _build_fg_weight_map(
        self,
        bs: int,
        h: int,
        w: int,
        batch_idx: torch.Tensor,
        bboxes: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Build area-normalized foreground-only weight map (B, 1, H, W); background pixels == 0."""
        fg_map = torch.zeros((bs, 1, h, w), dtype=torch.float32, device=device)
        if bboxes.numel() == 0:
            return fg_map

        b_idx = batch_idx.long().view(-1)
        boxes = bboxes.float().view(-1, 4)
        for bi, box in zip(b_idx.tolist(), boxes.tolist()):
            if bi < 0 or bi >= bs:
                continue
            cx, cy, bw, bh = box
            x1 = max(0, min(w - 1, int(math.floor((cx - 0.5 * bw) * w))))
            x2 = max(x1 + 1, min(w, int(math.ceil((cx + 0.5 * bw) * w))))
            y1 = max(0, min(h - 1, int(math.floor((cy - 0.5 * bh) * h))))
            y2 = max(y1 + 1, min(h, int(math.ceil((cy + 0.5 * bh) * h))))
            area = float(max((x2 - x1) * (y2 - y1), 1))
            val = 1.0 / area
            region = fg_map[bi, 0, y1:y2, x1:x2]
            fg_map[bi, 0, y1:y2, x1:x2] = torch.maximum(region, torch.full_like(region, val))
        return fg_map

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
        batch: dict,
    ) -> torch.Tensor:
        device = student_feats[0].device
        bs = int(student_feats[0].shape[0])
        batch_idx = batch.get('batch_idx', torch.zeros(0, device=device))
        bboxes = batch.get('bboxes', torch.zeros((0, 4), device=device))

        total = torch.zeros((), dtype=torch.float32, device=device)
        w_sum = 0.0
        rms_t_list: List[float] = []
        rms_s_list: List[float] = []

        for idx, (sf, tf) in enumerate(zip(student_feats, teacher_feats)):
            sw = self.scale_weights[idx] if idx < len(self.scale_weights) else 1.0
            if sw <= 0.0:
                continue
            s_f = sf.float()
            t_f = tf.float().detach()
            _, _, h, w = s_f.shape

            s_ms = s_f.detach().pow(2).mean()
            t_ms = t_f.pow(2).mean()
            rms_s_list.append(float(s_ms.sqrt().item()))
            rms_t_list.append(float(t_ms.sqrt().item()))

            # Shared scalar denominator with safe floor preserves IA-SFFM amplitude calibration
            # while guaranteeing bounded gradient amplification even for tiny/zero activations.
            denom_rms = (0.5 * (s_ms + t_ms)).sqrt().clamp(min=self.rms_floor)
            diff_sq = ((s_f - t_f) / denom_rms).pow(2).mean(dim=1, keepdim=True)  # (B, 1, H, W)

            fg_map = self._build_fg_weight_map(bs, h, w, batch_idx, bboxes, device)
            fg_sum = fg_map.sum()
            bg_mask = (fg_map == 0).float()
            bg_sum = bg_mask.sum()

            has_fg = float(fg_sum.item()) > 0.0
            has_bg = float(bg_sum.item()) > 0.0
            if has_fg and has_bg:
                l_fg = (diff_sq * fg_map).sum() / fg_sum.clamp(min=1e-6)
                l_bg = (diff_sq * bg_mask).sum() / bg_sum.clamp(min=1e-6)
                level_loss = (1.0 - self.bg_weight) * l_fg + self.bg_weight * l_bg
            elif has_fg:
                level_loss = (diff_sq * fg_map).sum() / fg_sum.clamp(min=1e-6)
            else:
                # Empty-GT batch: gentle bg_weight background regularization (zero div-by-zero)
                level_loss = self.bg_weight * diff_sq.mean()

            total = total + sw * level_loss
            w_sum += sw

        self.last_rms_teacher = sum(rms_t_list) / max(len(rms_t_list), 1)
        self.last_rms_student = sum(rms_s_list) / max(len(rms_s_list), 1)
        return total / max(w_sum, 1e-6)


class HungarianResponseKD(nn.Module):
    """Scheme D1: GT-Anchored Dual-Hungarian multi-layer response distillation.

    Matches BOTH Teacher O2O predictions and each Student decoder layer's O2O predictions to
    the EXACT SAME real ground-truth targets:
        Teacher O2O --Hungarian--> real GT <--Hungarian-- Student O2O (layer l)
    Only GTs where Teacher demonstrates verified prediction quality (`iou >= min_teacher_iou`
    and `p_true_cls >= min_teacher_conf`) supervise the Student, weighted by `iou * p_true_cls`.
    Strictly excludes DN and O2M auxiliary queries; returns 0.0 on empty-GT batches.
    """

    def __init__(
        self,
        layer_weights: Sequence[float] = (0.25, 0.5, 1.0),
        min_teacher_iou: float = 0.30,
        min_teacher_conf: float = 0.10,
        temperature: float = 2.0,
        cls_gain: float = 1.0,
        l1_gain: float = 5.0,
        giou_gain: float = 2.0,
    ) -> None:
        super().__init__()
        self.layer_weights = tuple(float(w) for w in layer_weights)
        self.min_teacher_iou = float(min_teacher_iou)
        self.min_teacher_conf = float(min_teacher_conf)
        self.temperature = float(temperature)
        self.cls_gain = float(cls_gain)
        self.l1_gain = float(l1_gain)
        self.giou_gain = float(giou_gain)
        self.matcher = HungarianMatcher(cost_gain={'class': 2, 'bbox': 5, 'giou': 2})
        self.last_matched_gts: int = 0

    def forward(
        self,
        s_dec_bboxes: torch.Tensor,  # (L, B, Q, 4) — strictly O2O (DN & O2M excluded)
        s_dec_scores: torch.Tensor,  # (L, B, Q, nc)
        t_dec_bboxes: torch.Tensor,  # (L, B, Q, 4)
        t_dec_scores: torch.Tensor,  # (L, B, Q, nc)
        batch: dict,
    ) -> torch.Tensor:
        device = s_dec_bboxes.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        num_layers, bs = int(s_dec_bboxes.shape[0]), int(s_dec_bboxes.shape[1])

        raw_boxes = batch.get('bboxes', torch.zeros((0, 4), device=device))
        raw_cls = batch.get('cls', torch.zeros((0, 1), device=device))
        raw_bidx = batch.get('batch_idx', torch.zeros((0,), device=device))
        if raw_boxes.numel() == 0:
            self.last_matched_gts = 0
            return zero

        # Reorder GT by image index [0 .. bs-1] so gt_groups aligns strictly with HungarianMatcher
        bidx_l = raw_bidx.to(device=device, dtype=torch.long).view(-1)
        boxes_f = raw_boxes.to(device=device, dtype=torch.float32).view(-1, 4)
        cls_l = raw_cls.to(device=device, dtype=torch.long).view(-1)

        gt_box_chunks, gt_cls_chunks, gt_groups = [], [], []
        for b in range(bs):
            sel = (bidx_l == b)
            cnt = int(sel.sum().item())
            gt_groups.append(cnt)
            if cnt > 0:
                gt_box_chunks.append(boxes_f[sel])
                gt_cls_chunks.append(cls_l[sel])

        total_gt = sum(gt_groups)
        if total_gt == 0:
            self.last_matched_gts = 0
            return zero

        gt_boxes = torch.cat(gt_box_chunks, dim=0)  # (G, 4)
        gt_cls = torch.cat(gt_cls_chunks, dim=0)    # (G,)

        # Step 1: Match Teacher final-layer O2O predictions to real GT
        # Note: Ultralytics HungarianMatcher already returns GLOBAL GT indices in dst_g!
        t_last_b = t_dec_bboxes[-1].float().detach().contiguous()
        t_last_z = t_dec_scores[-1].float().detach().contiguous()
        with torch.no_grad():
            t_indices = self.matcher(t_last_b, t_last_z, gt_boxes, gt_cls, gt_groups)

        # Map every global GT index [0..G-1] to its unique Teacher query (box, logit, quality weight)
        nc = int(t_last_z.shape[-1])
        t_for_gt_box = torch.zeros((total_gt, 4), dtype=torch.float32, device=device)
        t_for_gt_logit = torch.zeros((total_gt, nc), dtype=torch.float32, device=device)
        t_for_gt_weight = torch.zeros((total_gt,), dtype=torch.float32, device=device)
        t_for_gt_valid = torch.zeros((total_gt,), dtype=torch.bool, device=device)

        for b, (src_q, dst_g) in enumerate(t_indices):
            if src_q.numel() == 0:
                continue
            g_global = dst_g.to(device=device, dtype=torch.long)
            q_idx = src_q.to(device=device, dtype=torch.long)
            tb = t_last_b[b, q_idx]
            tz = t_last_z[b, q_idx]
            gb = gt_boxes[g_global]
            gc = gt_cls[g_global].clamp(0, nc - 1)

            iou = bbox_iou(tb, gb, xywh=True).squeeze(-1).clamp(min=0.0, max=1.0)
            p_true = torch.sigmoid(tz).gather(1, gc.unsqueeze(1)).squeeze(1)
            valid = (iou >= self.min_teacher_iou) & (p_true >= self.min_teacher_conf)

            t_for_gt_box[g_global] = tb
            t_for_gt_logit[g_global] = tz
            t_for_gt_weight[g_global] = (iou * p_true) * valid.float()
            t_for_gt_valid[g_global] = valid

        valid_gt_count = int(t_for_gt_valid.sum().item())
        self.last_matched_gts = valid_gt_count
        if valid_gt_count == 0:
            return zero

        # Step 2: Match each Student decoder layer's O2O predictions to the EXACT SAME real GT
        total = zero
        w_sum = 0.0
        for l in range(num_layers):
            lw = self.layer_weights[l] if l < len(self.layer_weights) else 1.0
            if lw <= 0.0:
                continue
            sb = s_dec_bboxes[l].float().contiguous()
            sz = s_dec_scores[l].float().contiguous()
            s_indices = self.matcher(sb, sz, gt_boxes, gt_cls, gt_groups)

            s_b_list, s_q_list, g_list = [], [], []
            for b, (src_q, dst_g) in enumerate(s_indices):
                if src_q.numel() == 0:
                    continue
                g_global = dst_g.to(device=device, dtype=torch.long)
                keep = t_for_gt_valid[g_global]
                if not keep.any():
                    continue
                q_idx = src_q.to(device=device, dtype=torch.long)[keep]
                g_keep = g_global[keep]
                s_b_list.append(torch.full_like(q_idx, b))
                s_q_list.append(q_idx)
                g_list.append(g_keep)

            if not g_list:
                continue

            b_cat = torch.cat(s_b_list, dim=0)
            q_cat = torch.cat(s_q_list, dim=0)
            g_cat = torch.cat(g_list, dim=0)

            m_sb = sb[b_cat, q_cat]
            m_sz = sz[b_cat, q_cat]
            m_tb = t_for_gt_box[g_cat]
            m_tz = t_for_gt_logit[g_cat]
            m_w = t_for_gt_weight[g_cat]

            l_cls = _soft_cls_bce_loss(m_sz, m_tz, temperature=self.temperature)
            l_l1 = (m_sb - m_tb).abs().sum(dim=-1)
            l_giou = 1.0 - bbox_iou(m_sb, m_tb, xywh=True, GIoU=True).squeeze(-1)

            layer_loss = ((self.cls_gain * l_cls + self.l1_gain * l_l1 + self.giou_gain * l_giou) * m_w).sum() / m_w.sum().clamp(min=1e-6)
            total = total + lw * layer_loss
            w_sum += lw

        return total / max(w_sum, 1e-6) if w_sum > 0.0 else zero


class QueryInjectionResponseKD(nn.Module):
    """Scheme D2: Spatially aligned, zero-invasion Teacher-Query Injection response KD.

    Inputs into Student's DeformableTransformerDecoder:
      - Query Content:   Teacher full `embed` (detached)
      - Reference Boxes: Teacher full `refer_bbox` (detached)
      - Encoder Memory:  Student `s_feats` from Student Backbone+Neck (retains gradients!)
    Runs as an independent auxiliary decoder pass -> mathematically identical to block-diagonal
    self-attention masking, physically isolated from Student's native detection queries.
    """

    def __init__(
        self,
        layer_weights: Sequence[float] = (0.25, 0.5, 1.0),
        temperature: float = 2.0,
        cls_gain: float = 1.0,
        l1_gain: float = 5.0,
        giou_gain: float = 2.0,
        conf_power: float = 1.0,
    ) -> None:
        super().__init__()
        self.layer_weights = tuple(float(w) for w in layer_weights)
        self.temperature = float(temperature)
        self.cls_gain = float(cls_gain)
        self.l1_gain = float(l1_gain)
        self.giou_gain = float(giou_gain)
        self.conf_power = float(conf_power)

    def forward(
        self,
        student_head: RTDETRDecoder,
        s_neck_feats: Sequence[torch.Tensor],
        memory: tuple,
        top_idx: torch.Tensor,
        t_init_embed: torch.Tensor,   # (B, Q, 256) detached
        t_init_ref: torch.Tensor,     # (B, Q, 4) pre-sigmoid detached
        t_dec_bboxes: torch.Tensor,   # (L, B, K, 4)
        t_dec_scores: torch.Tensor,   # (L, B, K, nc)
    ) -> torch.Tensor:
        device = s_neck_feats[0].device
        s_feats, s_shapes = memory
        assert t_init_embed.shape[1] == t_init_ref.shape[1] == student_head.num_queries
        s_kd_bboxes, s_kd_scores = run_decoder_all_layers(
            head=student_head,
            embed=t_init_embed.detach().to(device=device, dtype=s_feats.dtype),
            refer_bbox=t_init_ref.detach().to(device=device, dtype=s_feats.dtype),
            feats=s_feats,
            shapes=s_shapes,
            p3_feat=s_neck_feats[0],
            training_detach=True,
        )

        # Preserve full self-attention context. Only the loss sees the selected rows.
        def selected(x):
            return x.gather(2, top_idx[None, :, :, None].expand(x.size(0), -1, -1, x.size(-1)))
        s_kd_bboxes, s_kd_scores = selected(s_kd_bboxes), selected(s_kd_scores)
        num_layers = int(s_kd_bboxes.shape[0])
        total = torch.zeros((), dtype=torch.float32, device=device)
        w_sum = 0.0

        for l in range(num_layers):
            lw = self.layer_weights[l] if l < len(self.layer_weights) else 1.0
            if lw <= 0.0:
                continue
            sb = s_kd_bboxes[l].float().reshape(-1, 4)
            sz = s_kd_scores[l].float().reshape(-1, s_kd_scores.shape[-1])
            tb = t_dec_bboxes[l].float().detach().reshape(-1, 4)
            tz = t_dec_scores[l].float().detach().reshape(-1, t_dec_scores.shape[-1])

            t_conf = torch.sigmoid(tz).max(dim=-1).values
            weights = t_conf.pow(self.conf_power)
            w_norm = weights.sum().clamp(min=1e-6)

            l_cls = _soft_cls_bce_loss(sz, tz, temperature=self.temperature)
            l_l1 = (sb - tb).abs().sum(dim=-1)
            l_giou = 1.0 - bbox_iou(sb, tb, xywh=True, GIoU=True).squeeze(-1)

            layer_loss = ((self.cls_gain * l_cls + self.l1_gain * l_l1 + self.giou_gain * l_giou) * weights).sum() / w_norm
            total = total + lw * layer_loss
            w_sum += lw

        return total / max(w_sum, 1e-6)


def select_shared_probe_params(student_model: nn.Module) -> List[nn.Parameter]:
    """Select shared Student Neck output parameters receiving gradients from det_loss, kd_feat, and kd_resp."""
    params: List[nn.Parameter] = []
    for m in student_model.model[:-1]:
        if isinstance(m, RepC3) and isinstance(m.cv3, Conv) and m.cv3.conv.weight.requires_grad:
            params.append(m.cv3.conv.weight)
    if not params:
        for p in student_model.model[:-1].parameters():
            if p.requires_grad:
                params.append(p)
                if len(params) >= 4:
                    break
    return params


def _grad_l2_norm(loss_tensor: torch.Tensor, params: Sequence[nn.Parameter]) -> float:
    """Compute L2 norm of d(loss_tensor)/d(params) without modifying .grad or freeing the graph."""
    if not params or not loss_tensor.requires_grad:
        return 0.0
    grads = torch.autograd.grad(
        loss_tensor, params, retain_graph=True, allow_unused=True, create_graph=False
    )
    sq_sum = 0.0
    for g in grads:
        if g is not None:
            if not torch.isfinite(g).all():
                raise FloatingPointError('Non-finite KD probe gradient')
            sq_sum += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


@dataclass
class DistillConfig:
    mode: str = 'none'  # 'none' | 'feat' | 'd1' | 'd2' | 'feat_d1' | 'feat_d2'
    feat_weight: float = 0.5
    resp_weight: float = 0.5
    topk_k: int = 100
    min_teacher_iou: float = 0.30
    min_teacher_conf: float = 0.10
    temperature: float = 2.0
    bg_weight: float = 0.05
    rms_floor: float = 0.25
    decay: str = 'none'  # 'none' | 'cosine' | 'linear'
    grad_probe_interval: int = 50


class Ch4DistillEngine:
    """Lifecycle-managed distillation controller owned by Trainer (NEVER attached to student nn.Module)."""

    VALID_MODES = ('none', 'feat', 'd1', 'd2', 'feat_d1', 'feat_d2')

    def __init__(self, teacher: nn.Module, config: DistillConfig, device: torch.device) -> None:
        if config.mode not in self.VALID_MODES:
            raise ValueError(f'Unsupported distill mode: {config.mode}')
        self.config = config
        self.device = device
        self.teacher = teacher.to(device).float().eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.feat_kd = ForegroundFeatureKD(
            bg_weight=config.bg_weight,
            rms_floor=config.rms_floor,
        ).to(device)
        self.d1_kd = HungarianResponseKD(
            min_teacher_iou=config.min_teacher_iou,
            min_teacher_conf=config.min_teacher_conf,
            temperature=config.temperature,
        ).to(device)
        self.d2_kd = QueryInjectionResponseKD(temperature=config.temperature).to(device)

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._student_cache: Dict[str, object] = {}
        self._probe_params: List[nn.Parameter] = []
        self._epoch_progress: float = 0.0
        self._step_count: int = 0
        self.last_stats: Dict[str, float] = {}
        self.last_probe_stats: Optional[Dict[str, float]] = None

    def set_epoch_progress(self, progress: float) -> None:
        """Set training progress in [0.0, 1.0] for optional KD weight decay."""
        self._epoch_progress = max(0.0, min(1.0, float(progress)))

    def _decay_scale(self) -> float:
        if self.config.decay == 'none':
            return 1.0
        if self.config.decay == 'linear':
            return max(0.0, 1.0 - self._epoch_progress)
        if self.config.decay == 'cosine':
            return 0.5 * (1.0 + math.cos(math.pi * self._epoch_progress))
        raise ValueError(f'Unsupported kd_decay: {self.config.decay}')

    def compute(
        self,
        student_model: nn.Module,
        s_neck_feats: Sequence[torch.Tensor],
        s_head_out: tuple,
        batch: dict,
        det_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total distillation loss and optional sampled shared-parameter gradient ratios."""
        imgs = batch['img']
        device = imgs.device
        zero = torch.zeros((), dtype=torch.float32, device=device)

        if self.config.mode == 'none':
            self.last_stats = {
                'det_loss': float(det_loss.detach().item()) if det_loss is not None else 0.0,
                'kd_feat': 0.0, 'kd_resp': 0.0,
                'weighted_kd_feat': 0.0, 'weighted_kd_resp': 0.0,
                'kd_total': 0.0, 'kd_scale': 1.0,
                'rms_teacher': 0.0, 'rms_student': 0.0,
            }
            self.last_probe_stats = None
            return zero, self.last_stats

        t_pack = extract_teacher_knowledge(self.teacher, imgs, topk_k=self.config.topk_k)
        scale = self._decay_scale()

        loss_feat = zero
        loss_resp = zero

        if self.config.mode in ('feat', 'feat_d1', 'feat_d2') and self.config.feat_weight > 0.0:
            loss_feat = self.feat_kd(s_neck_feats, t_pack['neck_feats'], batch)
        else:
            # Still compute RMS telemetry for monitoring even in response-only modes
            self.feat_kd.last_rms_teacher = sum(
                float(tf.float().pow(2).mean().sqrt().item()) for tf in t_pack['neck_feats']
            ) / max(len(t_pack['neck_feats']), 1)
            self.feat_kd.last_rms_student = sum(
                float(sf.detach().float().pow(2).mean().sqrt().item()) for sf in s_neck_feats
            ) / max(len(s_neck_feats), 1)

        student_head: RTDETRDecoder = student_model.model[-1]
        if self.config.mode in ('d1', 'feat_d1') and self.config.resp_weight > 0.0:
            # Note: head.forward() already separated O2M into dn_meta['o2m_aux'];
            # split off DN here so strictly O2O queries remain.
            dec_bboxes, dec_scores, _, _, dn_meta = s_head_out
            if isinstance(dn_meta, dict) and 'dn_num_split' in dn_meta:
                _, dec_bboxes = torch.split(dec_bboxes, dn_meta['dn_num_split'], dim=2)
                _, dec_scores = torch.split(dec_scores, dn_meta['dn_num_split'], dim=2)
            assert int(dec_bboxes.shape[2]) == int(student_head.num_queries), \
                f'D1 expected {student_head.num_queries} O2O queries after stripping DN/O2M, got {dec_bboxes.shape[2]}'
            loss_resp = self.d1_kd(
                dec_bboxes.contiguous(), dec_scores.contiguous(),
                t_pack['dec_bboxes'].contiguous(), t_pack['dec_scores'].contiguous(),
                batch=batch,
            )
        elif self.config.mode in ('d2', 'feat_d2') and self.config.resp_weight > 0.0:
            loss_resp = self.d2_kd(
                student_head=student_head,
                s_neck_feats=s_neck_feats,
                memory=self._student_cache.pop('memory'),
                top_idx=t_pack['kd_top_idx'],
                t_init_embed=t_pack['kd_init_embed'],
                t_init_ref=t_pack['kd_init_ref'],
                t_dec_bboxes=t_pack['kd_dec_bboxes'],
                t_dec_scores=t_pack['kd_dec_scores'],
            )

        w_feat = scale * self.config.feat_weight * loss_feat
        w_resp = scale * self.config.resp_weight * loss_resp
        total_kd = w_feat + w_resp
        if not torch.isfinite(total_kd):
            raise FloatingPointError('Non-finite KD loss')

        self._step_count += 1
        stats = {
            'iteration': float(self._step_count),
            'det_loss': float(det_loss.detach().item()) if det_loss is not None else 0.0,
            'kd_feat': float(loss_feat.detach().item()),
            'kd_resp': float(loss_resp.detach().item()),
            'weighted_kd_feat': float(w_feat.detach().item()),
            'weighted_kd_resp': float(w_resp.detach().item()),
            'kd_total': float(total_kd.detach().item()),
            'kd_scale': float(scale),
            'rms_teacher': float(self.feat_kd.last_rms_teacher),
            'rms_student': float(self.feat_kd.last_rms_student),
        }

        # Sampled shared-parameter gradient-ratio probe (T1): measures actual gradient dominance
        probe_int = int(self.config.grad_probe_interval)
        self.last_probe_stats = None
        if (
            probe_int > 0
            and (self._step_count == 1 or self._step_count % probe_int == 0)
            and det_loss is not None
            and torch.is_grad_enabled()
        ):
            if not self._probe_params:
                self._probe_params = select_shared_probe_params(student_model)
            g_det = _grad_l2_norm(det_loss, self._probe_params)
            g_feat = _grad_l2_norm(w_feat, self._probe_params)
            g_resp = _grad_l2_norm(w_resp, self._probe_params)
            eps = 1e-8
            probe = dict(stats)
            probe.update({
                'grad_norm_det': g_det,
                'grad_norm_feat': g_feat,
                'grad_norm_resp': g_resp,
                'grad_ratio_feat': g_feat / (g_det + eps),
                'grad_ratio_resp': g_resp / (g_det + eps),
            })
            self.last_probe_stats = probe
            stats.update({
                'grad_norm_det': g_det,
                'grad_norm_feat': g_feat,
                'grad_norm_resp': g_resp,
                'grad_ratio_feat': probe['grad_ratio_feat'],
                'grad_ratio_resp': probe['grad_ratio_resp'],
            })

        self.last_stats = stats
        return total_kd, stats

    def attach(self, student_model: nn.Module) -> None:
        """Install temporary training-epoch hooks (must be paired with detach() before EMA/val/save)."""
        self.detach()
        if self.config.mode == 'none':
            return

        head = student_model.model[-1]
        self._probe_params = select_shared_probe_params(student_model)

        if self.config.mode in ('d2', 'feat_d2') and self.config.resp_weight > 0:
            def cache_memory(_decoder, args):
                if student_model.training:
                    # Native decoder positional args are embed, reference, memory, shapes.
                    self._student_cache['memory'] = (args[2], args[3])
            self._handles.append(head.decoder.register_forward_pre_hook(cache_memory))

        def _head_hook(_mod, inputs, output):
            if student_model.training and inputs and isinstance(inputs[0], (list, tuple)):
                self._student_cache['neck_feats'] = inputs[0]
                self._student_cache['head_out'] = output

        def _model_hook(_mod, inputs, output):
            if not student_model.training or not inputs or not isinstance(inputs[0], dict):
                return output
            batch = inputs[0]
            neck_feats = self._student_cache.pop('neck_feats', None)
            head_out = self._student_cache.pop('head_out', None)
            if neck_feats is None or head_out is None:
                return output
            det_loss, det_items = output
            kd_loss, _ = self.compute(student_model, neck_feats, head_out, batch, det_loss=det_loss)
            return det_loss + kd_loss, det_items

        self._handles.append(head.register_forward_hook(_head_hook))
        self._handles.append(student_model.register_forward_hook(_model_hook))

    def detach(self) -> None:
        """Remove all temporary hooks and clear cached tensors."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._student_cache.clear()
