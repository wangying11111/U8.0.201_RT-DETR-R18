# Ultralytics YOLO 🚀, AGPL-3.0 license

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.loss import FocalLoss, VarifocalLoss
from ultralytics.utils.metrics import bbox_iou

from .ops import HungarianMatcher


def adjacent_pairs(labels, images, boundary, mode):
    """Return matched GT indices. Both controls budget the same number of pairs per boundary."""
    low = torch.where(labels == boundary)[0]
    high = torch.where(labels == boundary + 1)[0]
    a, b = low.repeat_interleave(high.numel()), high.repeat(low.numel())
    same = torch.where(images[a] == images[b])[0]
    n = same.numel()
    if mode == 'image' or not n:
        take = same
    elif mode == 'batch':
        # Independent deterministic sampling without replacement. Do not alter the trainer RNG.
        generator = torch.Generator().manual_seed(1000003 * a.numel() + 101 * n + boundary)
        take = torch.randperm(a.numel(), generator=generator, device='cpu')[:n].to(labels.device)
    else:
        raise ValueError(mode)
    return a[take], b[take]


def adjacent_ordinal_loss(logits, labels, images, mode, margin):
    """Rank adjacent maturity classes on final O2O positives only, equally weighting available boundaries."""
    labels, images = labels.flatten().to(logits.device), images.flatten().to(logits.device)
    terms = []
    for boundary in (0, 1):
        low, high = adjacent_pairs(labels, images, boundary, mode)
        if low.numel():
            score = logits[:, boundary + 1] - logits[:, boundary]
            terms.append(F.softplus(margin + score[low] - score[high]).mean())
    return torch.stack(terms).mean() if terms else logits.sum() * 0.0


def cumulative_ordinal_probs(coms_logits: torch.Tensor) -> dict:
    """Convert raw COMS logits [..., 2] into strictly monotonic cumulative & 3-class maturity probabilities.

    Parameterization:
      p1 = P(Y >= 1) = sigmoid(z1)
      p2 = P(Y >= 2) = p1 * sigmoid(z2)   (strictly enforces 0 < p2 < p1 < 1)
      P(immature) = 1 - p1,  P(half) = p1 - p2,  P(ripe) = p2
      Expected visual maturity m_hat in [0, 1] = 0*P0 + 0.5*P1 + 1.0*P2 = 0.5 * (p1 + p2)
    """
    z = coms_logits.float()
    z1, z2 = z[..., 0], z[..., 1]
    p1 = torch.sigmoid(z1)
    p2 = p1 * torch.sigmoid(z2)
    p_imm = (1.0 - p1).clamp_min(1e-7)
    p_half = (p1 - p2).clamp_min(1e-7)
    p_ripe = p2.clamp_min(1e-7)
    class_probs = torch.stack([p_imm, p_half, p_ripe], dim=-1)
    class_probs = class_probs / class_probs.sum(dim=-1, keepdim=True)
    expected_maturity = 0.5 * (p1 + p2)
    entropy = -(class_probs * class_probs.clamp_min(1e-7).log()).sum(dim=-1)
    return {
        "p1": p1,
        "p2": p2,
        "class_probs": class_probs,
        "expected_maturity": expected_maturity,
        "entropy": entropy,
    }


def cumulative_ordinal_loss(coms_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Numerically exact log-space BCE for monotonic cumulative maturity supervision on matched positives.

    Ordered labels: 0=immature (t1=0, t2=0), 1=half (t1=1, t2=0), 2=ripe (t1=1, t2=1).
    With p1 = sigmoid(z1) and p2 = sigmoid(z1) * sigmoid(z2):
      L1 = BCE_with_logits(z1, t1)
      L2(t2=1) = -log(p2) = softplus(-z1) + softplus(-z2)
      L2(t2=0) = -log(1 - p2) = softplus(-z1) + softplus(-z2) - logsumexp([-z1, -z2, -z1 - z2])
    Computed in FP32 outside AMP autocast to eliminate log(0) underflow at any logit scale.
    """
    if coms_logits.numel() == 0 or labels.numel() == 0:
        return coms_logits.sum() * 0.0
    with torch.cuda.amp.autocast(enabled=False):
        z = coms_logits.float()
        z1, z2 = z[:, 0], z[:, 1]
        y = labels.flatten().to(device=z.device, dtype=torch.long)
        t1 = (y >= 1).float()
        loss_1 = F.binary_cross_entropy_with_logits(z1, t1, reduction="none")
        a, b = -z1, -z2
        neg_log_p2 = F.softplus(a) + F.softplus(b)
        lse_denom = torch.logsumexp(torch.stack([a, b, a + b], dim=-1), dim=-1)
        neg_log_1_minus_p2 = (neg_log_p2 - lse_denom).clamp_min(0.0)
        loss_2 = torch.where(y >= 2, neg_log_p2, neg_log_1_minus_p2)
        return 0.5 * (loss_1 + loss_2).mean()


def cumulative_ordinal_loss_v2(
    coms_logits: torch.Tensor,
    labels: torch.Tensor,
    gt_scores: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """IoU-aligned exact conditional hierarchical NLL for monotonic ordinal maturity (COMS-v2).

    Fixes both mathematical conflicts observed in COMS v1 when paired with IA-SFFM:
      1. Exact stick-breaking conditional factorization of P(Y=0)=1-p1, P(Y=1)=p1(1-q2), P(Y=2)=p1*q2
         with p1=sigmoid(z1), q2=sigmoid(z2):
           - Gate 1 (z1): BCE(z1, I[y >= 1]) over all matched positives (immature vs {half, ripe}, ~1:1)
           - Gate 2 (z2): BCE(z2, I[y == 2]) strictly conditioned on y >= 1 (half vs ripe, ~1.45:1)
         Completely eliminates v1's 1:3.72 immature->z2 negative imbalance & cross-gradient leak into z1
         that suppressed ripe AP, while remaining a strictly proper scoring rule for calibrated probs/entropy.
      2. IoU quality alignment: multiplies each sample's exact NLL by detached gt_score (IoU), matching
         VarifocalLoss's positive-sample quality weighting so low-IoU boxes never fight VFL.
    """
    if coms_logits.numel() == 0 or labels.numel() == 0:
        return coms_logits.sum() * 0.0
    with torch.cuda.amp.autocast(enabled=False):
        z = coms_logits.float()
        z1, z2 = z[:, 0], z[:, 1]
        y = labels.flatten().to(device=z.device, dtype=torch.long)
        n = max(int(y.numel()), 1)
        if gt_scores is None:
            q_w = torch.ones_like(z1)
        else:
            q_w = gt_scores.detach().float().flatten().to(device=z.device).clamp(min=0.0, max=1.0)

        t1 = (y >= 1).float()
        loss_1 = (q_w * F.binary_cross_entropy_with_logits(z1, t1, reduction="none")).sum() / n

        non_imm = y >= 1
        if non_imm.any():
            t2 = (y[non_imm] >= 2).float()
            bce_2 = F.binary_cross_entropy_with_logits(z2[non_imm], t2, reduction="none")
            loss_2 = (q_w[non_imm] * bce_2).sum() / n
        else:
            loss_2 = z2.sum() * 0.0
        return 0.5 * (loss_1 + loss_2)


class MatchabilityAwareLoss(nn.Module):
    """DEIM Matchability-Aware Loss (Huang et al., CVPR 2025, Intellindust-AI-Lab/DEIM).

    Replaces VarifocalLoss: target = clamp(iou, 0, 1)^gamma * one_hot,
    positive weight = 1.0, with a quality-dependent soft target,
    negative weight = alpha * pred_prob^gamma.
    """

    def __init__(self, gamma: float = 1.5, alpha: float = 1.0):
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, pred_score: torch.Tensor, gt_score: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        pred_prob = pred_score.sigmoid().detach()
        target_score = gt_score.detach().clamp(min=0.0, max=1.0).pow(self.gamma)
        weight = self.alpha * pred_prob.pow(self.gamma) * (1.0 - label) + label
        with torch.cuda.amp.autocast(enabled=False):
            loss = (
                F.binary_cross_entropy_with_logits(pred_score.float(), target_score.float(), reduction="none")
                * weight.float()
            ).mean(1).sum()
        return loss


def inner_mpdiou_xywh(
    pred_bboxes: torch.Tensor, gt_bboxes: torch.Tensor, ratio: float = 0.8, eps: float = 1e-7
) -> torch.Tensor:
    """Inner-MPDIoU for normalized [0, 1] xywh bounding boxes (W=1, H=1 -> W^2+H^2=2).

    Combines Inner-IoU (auxiliary scaled boxes with ratio < 1 for sharper high-IoU gradients)
    with MPDIoU top-left & bottom-right corner distance penalty (non-vanishing even when disjoint).
    """
    x1, y1, w1, h1 = pred_bboxes.chunk(4, -1)
    x2, y2, w2, h2 = gt_bboxes.chunk(4, -1)

    b1_x1, b1_x2 = x1 - w1 * 0.5, x1 + w1 * 0.5
    b1_y1, b1_y2 = y1 - h1 * 0.5, y1 + h1 * 0.5
    b2_x1, b2_x2 = x2 - w2 * 0.5, x2 + w2 * 0.5
    b2_y1, b2_y2 = y2 - h2 * 0.5, y2 + h2 * 0.5

    rw1, rh1 = w1 * (0.5 * ratio), h1 * (0.5 * ratio)
    rw2, rh2 = w2 * (0.5 * ratio), h2 * (0.5 * ratio)
    ib1_x1, ib1_x2 = x1 - rw1, x1 + rw1
    ib1_y1, ib1_y2 = y1 - rh1, y1 + rh1
    ib2_x1, ib2_x2 = x2 - rw2, x2 + rw2
    ib2_y1, ib2_y2 = y2 - rh2, y2 + rh2

    inter = (ib1_x2.minimum(ib2_x2) - ib1_x1.maximum(ib2_x1)).clamp(min=0.0) * (
        ib1_y2.minimum(ib2_y2) - ib1_y1.maximum(ib2_y1)
    ).clamp(min=0.0)
    # Avoid adding a constant area to tiny boxes, which penalizes even identical boxes.
    union = (w1 * h1 + w2 * h2) * (ratio * ratio) - inter
    iou_inner = (inter / union.clamp_min(eps)).clamp(max=1.0)

    d1_sq = (b1_x1 - b2_x1).pow(2) + (b1_y1 - b2_y1).pow(2)
    d2_sq = (b1_x2 - b2_x2).pow(2) + (b1_y2 - b2_y2).pow(2)
    return iou_inner - (d1_sq + d2_sq) * 0.5


def compute_o2m_annealed_weight(
    epoch: int,
    total_epochs: int,
    w_start: float,
    w_end: float = 0.0,
    anneal_ratio: float = 0.6,
) -> float:
    """Cosine-anneal O2M auxiliary loss weight from w_start -> w_end over the first anneal_ratio of epochs.

    Deterministic from (epoch, total_epochs), so interrupted runs resume with the exact same schedule.
    """
    if total_epochs <= 0 or anneal_ratio <= 0.0:
        return float(w_end)
    anneal_epochs = max(1, int(round(total_epochs * float(anneal_ratio))))
    if epoch >= anneal_epochs:
        return float(w_end)
    progress = max(0.0, float(epoch)) / float(anneal_epochs)
    return float(w_end + 0.5 * (w_start - w_end) * (1.0 + math.cos(math.pi * progress)))


class WIoUv3Loss(nn.Module):
    """Wise-IoU v3 dynamic non-monotonic focusing bbox regression loss (Tong et al., 2023).

    For normalized [0, 1] xywh boxes:
      - L_IoU = 1 - IoU
      - R_WIoU = exp(((x1-x2)^2 + (y1-y2)^2) / (W_g*^2 + H_g*^2 + eps))  (W_g, H_g detached)
      - beta = L_IoU* / (iou_mean + eps),  r = beta / (delta * alpha^(beta - delta))
      - L_WIoUv3 = r * R_WIoU * L_IoU

    Suppresses harmful gradients from occluded/ambiguous outlier boxes (large beta) and easy boxes
    (small beta), focusing regression updates on ordinary medium-quality anchors (87.1% medium targets).
    """

    def __init__(self, alpha: float = 1.9, delta: float = 3.0, momentum: float = 0.01, eps: float = 1e-7):
        super().__init__()
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.register_buffer("iou_mean", torch.tensor(1.0, dtype=torch.float32), persistent=False)

    def forward(self, pred_bboxes: torch.Tensor, gt_bboxes: torch.Tensor, update_mean: bool = True) -> torch.Tensor:
        x1, y1, w1, h1 = pred_bboxes.chunk(4, -1)
        x2, y2, w2, h2 = gt_bboxes.chunk(4, -1)

        b1_x1, b1_x2 = x1 - w1 * 0.5, x1 + w1 * 0.5
        b1_y1, b1_y2 = y1 - h1 * 0.5, y1 + h1 * 0.5
        b2_x1, b2_x2 = x2 - w2 * 0.5, x2 + w2 * 0.5
        b2_y1, b2_y2 = y2 - h2 * 0.5, y2 + h2 * 0.5

        inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(min=0.0) * (
            b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
        ).clamp(min=0.0)
        union = (w1 * h1 + w2 * h2 - inter).clamp_min(self.eps)
        iou = (inter / union).clamp(min=0.0, max=1.0)
        iou_loss = 1.0 - iou

        # Detached minimum enclosing box dimensions prevent expanding W_g/H_g to cheat the distance penalty
        cw = (b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)).detach()
        ch = (b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)).detach()
        dist_sq = (x1 - x2).pow(2) + (y1 - y2).pow(2)
        c_diag_sq = (cw.pow(2) + ch.pow(2)).clamp_min(self.eps)
        r_wiou = torch.exp((dist_sq / c_diag_sq).clamp(max=4.0))

        # Dynamic non-monotonic focusing coefficient r(beta)
        mean_val = self.iou_mean.to(device=iou_loss.device, dtype=iou_loss.dtype).clamp_min(1e-4)
        beta = (iou_loss.detach() / mean_val).clamp(min=0.0, max=20.0)
        r_focus = beta / (self.delta * torch.pow(self.alpha, beta - self.delta))

        if update_mean and iou_loss.numel() > 0:
            batch_mean = iou_loss.detach().mean().to(device=self.iou_mean.device, dtype=self.iou_mean.dtype)
            self.iou_mean.mul_(1.0 - self.momentum).add_(batch_mean * self.momentum)

        return r_focus * r_wiou * iou_loss


def scale_aware_indices(boxes, capacity):
    """Normalized post-augmentation xywh, projected to the fixed 1280x720 source canvas."""
    n = len(boxes)
    if n > capacity:
        raise ValueError('More original ground truths than O2M queries')
    area = boxes[:, 2].float() * boxes[:, 3].float()
    extra = torch.where(area >= 1024.0 / (1280 * 720))[0][:capacity - n]
    return torch.cat((torch.arange(n, device=boxes.device), extra))


class DETRLoss(nn.Module):
    """
    DETR (DEtection TRansformer) Loss class. This class calculates and returns the different loss components for the
    DETR object detection model. It computes classification loss, bounding box loss, GIoU loss, and optionally auxiliary
    losses.

    Attributes:
        nc (int): The number of classes.
        loss_gain (dict): Coefficients for different loss components.
        aux_loss (bool): Whether to compute auxiliary losses.
        use_fl (bool): Use FocalLoss or not.
        use_vfl (bool): Use VarifocalLoss or not.
        use_uni_match (bool): Whether to use a fixed layer to assign labels for the auxiliary branch.
        uni_match_ind (int): The fixed indices of a layer to use if `use_uni_match` is True.
        matcher (HungarianMatcher): Object to compute matching cost and indices.
        fl (FocalLoss or None): Focal Loss object if `use_fl` is True, otherwise None.
        vfl (VarifocalLoss or None): Varifocal Loss object if `use_vfl` is True, otherwise None.
        device (torch.device): Device on which tensors are stored.
    """

    def __init__(
        self,
        nc=80,
        loss_gain=None,
        aux_loss=True,
        use_fl=True,
        use_vfl=False,
        use_uni_match=False,
        uni_match_ind=0,
        loss_cls="vfl",
        loss_iou="giou",
        inner_ratio=0.8,
        o2m_k=4,
        o2m_loss_weight=1.0,
        ordinal_mode='off',
        ordinal_weight=0.0,
        ordinal_margin=0.5,
        coms_weight=0.0,
        coms_mode='v1',
        o2m_scale_aware=False,
    ):
        """
        DETR loss function.

        Args:
            nc (int): The number of classes.
            loss_gain (dict): The coefficient of loss.
            aux_loss (bool): If 'aux_loss = True', loss at each decoder layer are to be used.
            use_vfl (bool): Use VarifocalLoss or not.
            use_uni_match (bool): Whether to use a fixed layer to assign labels for auxiliary branch.
            uni_match_ind (int): The fixed indices of a layer.
            loss_cls (str): Classification loss type ('vfl' or 'mal').
            loss_iou (str): Box IoU regression loss type ('giou' or 'inner_mpdiou').
            inner_ratio (float): Auxiliary box scale ratio for Inner-MPDIoU.
            o2m_k (int): Ground-truth replication factor for RT-DETRv3 O2M-T branch.
            o2m_loss_weight (float): Weight for O2M-T auxiliary branch loss.
        """
        super().__init__()

        if loss_gain is None:
            loss_gain = {"class": 1, "bbox": 5, "giou": 2, "no_object": 0.1, "mask": 1, "dice": 1}
        self.nc = nc
        self.matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2})
        self.loss_gain = loss_gain
        self.aux_loss = aux_loss
        self.fl = FocalLoss() if use_fl else None
        self.loss_cls = str(loss_cls)
        self.loss_iou = str(loss_iou)
        self.inner_ratio = float(inner_ratio)
        self.o2m_k = int(o2m_k)
        self.o2m_scale_aware = bool(o2m_scale_aware)
        self.o2m_loss_weight = float(o2m_loss_weight)
        self.ordinal_mode = ordinal_mode
        self.ordinal_weight = float(ordinal_weight)
        self.ordinal_margin = float(ordinal_margin)
        self.coms_weight = float(coms_weight)
        self.coms_mode = str(coms_mode)
        if ordinal_mode not in ('off', 'batch', 'image') or (ordinal_mode != 'off' and
                (nc != 3 or self.ordinal_weight <= 0 or self.ordinal_margin < 0)):
            raise ValueError('Invalid adjacent maturity ranking configuration')
        if self.coms_weight < 0 or (self.coms_weight > 0 and nc != 3) or self.coms_mode not in ('v1', 'v2'):
            raise ValueError('Invalid cumulative ordinal maturity supervision (COMS) configuration')
        if self.inner_ratio <= 0 or self.o2m_k < 1 or self.o2m_loss_weight < 0:
            raise ValueError("Invalid Inner-MPDIoU or O2M loss configuration")
        if not use_vfl:
            self.vfl = None
        elif self.loss_cls == "mal":
            self.vfl = MatchabilityAwareLoss(gamma=1.5, alpha=1.0)
        elif self.loss_cls == "vfl":
            self.vfl = VarifocalLoss()
        else:
            raise ValueError(f"Unsupported loss_cls: {self.loss_cls}")
        if self.loss_iou not in ("giou", "inner_mpdiou", "wiou_v3"):
            raise ValueError(f"Unsupported loss_iou: {self.loss_iou}")
        self.wiou_v3 = WIoUv3Loss() if self.loss_iou == "wiou_v3" else None

        self.use_uni_match = use_uni_match
        self.uni_match_ind = uni_match_ind
        self.device = None

    def _get_loss_class(self, pred_scores, targets, gt_scores, num_gts, postfix=""):
        """Computes the classification loss based on predictions, target values, and ground truth scores."""
        # Logits: [b, query, num_classes], gt_class: list[[n, 1]]
        name_class = f"loss_class{postfix}"
        bs, nq = pred_scores.shape[:2]
        # one_hot = F.one_hot(targets, self.nc + 1)[..., :-1]  # (bs, num_queries, num_classes)
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1]
        gt_scores = gt_scores.view(bs, nq, 1) * one_hot

        if self.fl:
            if self.vfl and (num_gts or isinstance(self.vfl, MatchabilityAwareLoss)):
                loss_cls = self.vfl(pred_scores, gt_scores, one_hot)
            else:
                loss_cls = self.fl(pred_scores, one_hot.float())
            loss_cls /= max(num_gts, 1) / nq
        else:
            loss_cls = nn.BCEWithLogitsLoss(reduction="none")(pred_scores, gt_scores).mean(1).sum()  # YOLO CLS loss

        return {name_class: loss_cls.squeeze() * self.loss_gain["class"]}

    def _get_loss_bbox(self, pred_bboxes, gt_bboxes, postfix="", update_mean=False):
        """Calculates and returns the bounding box loss and GIoU loss for the predicted and ground truth bounding
        boxes.
        """
        # Boxes: [b, query, 4], gt_bbox: list[[n, 4]]
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"

        loss = {}
        if len(gt_bboxes) == 0:
            loss[name_bbox] = pred_bboxes[..., :0].sum()
            loss[name_giou] = pred_bboxes[..., :0].sum()
            return loss

        loss[name_bbox] = self.loss_gain["bbox"] * F.l1_loss(pred_bboxes, gt_bboxes, reduction="sum") / len(gt_bboxes)
        loss_iou_type = getattr(self, "loss_iou", "giou")
        if loss_iou_type == "wiou_v3":
            wiou_vals = self.wiou_v3(pred_bboxes, gt_bboxes, update_mean=(self.training and update_mean))
            loss[name_giou] = self.loss_gain["giou"] * wiou_vals.sum() / len(gt_bboxes)
        else:
            if loss_iou_type == "inner_mpdiou":
                iou_val = inner_mpdiou_xywh(pred_bboxes, gt_bboxes, ratio=self.inner_ratio)
            else:
                iou_val = bbox_iou(pred_bboxes, gt_bboxes, xywh=True, GIoU=True)
            loss[name_giou] = self.loss_gain["giou"] * (1.0 - iou_val).sum() / len(gt_bboxes)
        return {k: v.squeeze() for k, v in loss.items()}

    # This function is for future RT-DETR Segment models
    # def _get_loss_mask(self, masks, gt_mask, match_indices, postfix=''):
    #     # masks: [b, query, h, w], gt_mask: list[[n, H, W]]
    #     name_mask = f'loss_mask{postfix}'
    #     name_dice = f'loss_dice{postfix}'
    #
    #     loss = {}
    #     if sum(len(a) for a in gt_mask) == 0:
    #         loss[name_mask] = torch.tensor(0., device=self.device)
    #         loss[name_dice] = torch.tensor(0., device=self.device)
    #         return loss
    #
    #     num_gts = len(gt_mask)
    #     src_masks, target_masks = self._get_assigned_bboxes(masks, gt_mask, match_indices)
    #     src_masks = F.interpolate(src_masks.unsqueeze(0), size=target_masks.shape[-2:], mode='bilinear')[0]
    #     # TODO: torch does not have `sigmoid_focal_loss`, but it's not urgent since we don't use mask branch for now.
    #     loss[name_mask] = self.loss_gain['mask'] * F.sigmoid_focal_loss(src_masks, target_masks,
    #                                                                     torch.tensor([num_gts], dtype=torch.float32))
    #     loss[name_dice] = self.loss_gain['dice'] * self._dice_loss(src_masks, target_masks, num_gts)
    #     return loss

    # This function is for future RT-DETR Segment models
    # @staticmethod
    # def _dice_loss(inputs, targets, num_gts):
    #     inputs = F.sigmoid(inputs).flatten(1)
    #     targets = targets.flatten(1)
    #     numerator = 2 * (inputs * targets).sum(1)
    #     denominator = inputs.sum(-1) + targets.sum(-1)
    #     loss = 1 - (numerator + 1) / (denominator + 1)
    #     return loss.sum() / num_gts

    def _get_loss_aux(
        self,
        pred_bboxes,
        pred_scores,
        gt_bboxes,
        gt_cls,
        gt_groups,
        match_indices=None,
        postfix="",
        masks=None,
        gt_mask=None,
    ):
        """Get auxiliary losses."""
        # NOTE: loss class, bbox, giou, mask, dice
        loss = torch.zeros(5 if masks is not None else 3, device=pred_bboxes.device)
        if match_indices is None and self.use_uni_match:
            match_indices = self.matcher(
                pred_bboxes[self.uni_match_ind],
                pred_scores[self.uni_match_ind],
                gt_bboxes,
                gt_cls,
                gt_groups,
                masks=masks[self.uni_match_ind] if masks is not None else None,
                gt_mask=gt_mask,
            )
        for i, (aux_bboxes, aux_scores) in enumerate(zip(pred_bboxes, pred_scores)):
            aux_masks = masks[i] if masks is not None else None
            loss_ = self._get_loss(
                aux_bboxes,
                aux_scores,
                gt_bboxes,
                gt_cls,
                gt_groups,
                masks=aux_masks,
                gt_mask=gt_mask,
                postfix=postfix,
                match_indices=match_indices,
            )
            loss[0] += loss_[f"loss_class{postfix}"]
            loss[1] += loss_[f"loss_bbox{postfix}"]
            loss[2] += loss_[f"loss_giou{postfix}"]
            # if masks is not None and gt_mask is not None:
            #     loss_ = self._get_loss_mask(aux_masks, gt_mask, match_indices, postfix)
            #     loss[3] += loss_[f'loss_mask{postfix}']
            #     loss[4] += loss_[f'loss_dice{postfix}']

        loss = {
            f"loss_class_aux{postfix}": loss[0],
            f"loss_bbox_aux{postfix}": loss[1],
            f"loss_giou_aux{postfix}": loss[2],
        }
        # if masks is not None and gt_mask is not None:
        #     loss[f'loss_mask_aux{postfix}'] = loss[3]
        #     loss[f'loss_dice_aux{postfix}'] = loss[4]
        return loss

    @staticmethod
    def _get_index(match_indices):
        """Returns batch indices, source indices, and destination indices from provided match indices."""
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(match_indices)])
        src_idx = torch.cat([src for (src, _) in match_indices])
        dst_idx = torch.cat([dst for (_, dst) in match_indices])
        return (batch_idx, src_idx), dst_idx

    def _get_assigned_bboxes(self, pred_bboxes, gt_bboxes, match_indices):
        """Assigns predicted bounding boxes to ground truth bounding boxes based on the match indices."""
        pred_assigned = torch.cat(
            [
                t[i] if len(i) > 0 else torch.zeros(0, t.shape[-1], device=self.device)
                for t, (i, _) in zip(pred_bboxes, match_indices)
            ]
        )
        gt_assigned = torch.cat(
            [
                t[j] if len(j) > 0 else torch.zeros(0, t.shape[-1], device=self.device)
                for t, (_, j) in zip(gt_bboxes, match_indices)
            ]
        )
        return pred_assigned, gt_assigned

    def _get_loss(
        self,
        pred_bboxes,
        pred_scores,
        gt_bboxes,
        gt_cls,
        gt_groups,
        masks=None,
        gt_mask=None,
        postfix="",
        match_indices=None,
        ordinal=False,
        coms_logits=None,
        update_mean=False,
    ):
        """Get losses."""
        if match_indices is None:
            match_indices = self.matcher(
                pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=masks, gt_mask=gt_mask
            )

        idx, gt_idx = self._get_index(match_indices)
        pred_bboxes, gt_bboxes = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device)
        if len(gt_bboxes):
            gt_scores[idx] = bbox_iou(pred_bboxes.detach(), gt_bboxes, xywh=True).squeeze(-1)

        loss = {}
        loss.update(self._get_loss_class(pred_scores, targets, gt_scores, len(gt_bboxes), postfix))
        loss.update(self._get_loss_bbox(pred_bboxes, gt_bboxes, postfix, update_mean))
        if ordinal and not postfix and getattr(self, 'ordinal_mode', 'off') != 'off':
            loss['loss_ordinal'] = self.ordinal_weight * adjacent_ordinal_loss(
                pred_scores[idx], gt_cls[gt_idx], idx[0], self.ordinal_mode, self.ordinal_margin)
        if not postfix and coms_logits is not None and getattr(self, 'coms_weight', 0.0) > 0.0:
            if getattr(self, 'coms_mode', 'v1') == 'v2':
                loss['loss_coms'] = self.coms_weight * cumulative_ordinal_loss_v2(
                    coms_logits[idx], gt_cls[gt_idx], gt_scores[idx]
                )
            else:
                loss['loss_coms'] = self.coms_weight * cumulative_ordinal_loss(coms_logits[idx], gt_cls[gt_idx])
        # if masks is not None and gt_mask is not None:
        #     loss.update(self._get_loss_mask(masks, gt_mask, match_indices, postfix))
        return loss

    def forward(self, pred_bboxes, pred_scores, batch, postfix="", **kwargs):
        """
        Args:
            pred_bboxes (torch.Tensor): [l, b, query, 4]
            pred_scores (torch.Tensor): [l, b, query, num_classes]
            batch (dict): A dict includes:
                gt_cls (torch.Tensor) with shape [num_gts, ],
                gt_bboxes (torch.Tensor): [num_gts, 4],
                gt_groups (List(int)): a list of batch size length includes the number of gts of each image.
            postfix (str): postfix of loss name.
        """
        self.device = pred_bboxes.device
        match_indices = kwargs.get("match_indices", None)
        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]

        total_loss = self._get_loss(
            pred_bboxes[-1], pred_scores[-1], gt_bboxes, gt_cls, gt_groups, postfix=postfix,
            match_indices=match_indices, ordinal=kwargs.get('ordinal', False),
            coms_logits=kwargs.get('coms_logits', None), update_mean=not postfix
        )

        if self.aux_loss:
            total_loss.update(
                self._get_loss_aux(
                    pred_bboxes[:-1], pred_scores[:-1], gt_bboxes, gt_cls, gt_groups, match_indices, postfix
                )
            )

        return total_loss


class RTDETRDetectionLoss(DETRLoss):
    """
    Real-Time DeepTracker (RT-DETR) Detection Loss class that extends the DETRLoss.

    This class computes the detection loss for the RT-DETR model, which includes the standard detection loss as well as
    an additional denoising training loss when provided with denoising metadata.
    """

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, o2m_aux=None, ordinal=False, coms_logits=None):
        """
        Forward pass to compute the detection loss.

        Args:
            preds (tuple): Predicted bounding boxes and scores.
            batch (dict): Batch data containing ground truth information.
            dn_bboxes (torch.Tensor, optional): Denoising bounding boxes. Default is None.
            dn_scores (torch.Tensor, optional): Denoising scores. Default is None.
            dn_meta (dict, optional): Metadata for denoising. Default is None.
            o2m_aux (tuple, optional): RT-DETRv3 O2M-T auxiliary outputs
                (o2m_dec_bboxes, o2m_dec_scores, o2m_enc_bboxes, o2m_enc_scores).
            ordinal (bool): Whether to enable pairwise adjacent ordinal loss on final O2O positives.
            coms_logits (torch.Tensor, optional): Final-layer O2O COMS cumulative logits [B, 300, 2].

        Returns:
            (dict): Dictionary containing the total loss and, if applicable, denoising, O2M-T, and COMS losses.
        """
        pred_bboxes, pred_scores = preds
        total_loss = super().forward(pred_bboxes, pred_scores, batch, ordinal=ordinal, coms_logits=coms_logits)

        # Check for denoising metadata to compute denoising training loss
        if dn_meta is not None:
            dn_pos_idx, dn_num_group = dn_meta["dn_pos_idx"], dn_meta["dn_num_group"]
            assert len(batch["gt_groups"]) == len(dn_pos_idx)

            # Get the match indices for denoising
            match_indices = self.get_dn_match_indices(dn_pos_idx, dn_num_group, batch["gt_groups"])

            # Compute the denoising training loss
            dn_loss = super().forward(dn_bboxes, dn_scores, batch, postfix="_dn", match_indices=match_indices)
            total_loss.update(dn_loss)
        else:
            # If no denoising metadata is provided, set denoising loss to zero
            total_loss.update({
                f"{k}_dn": torch.tensor(0.0, device=self.device)
                for k in total_loss
                if k not in ('loss_ordinal', 'loss_coms')
            })

        # RT-DETRv3 O2M-T training-only dense positive supervision (per-image GT replication, optional cosine anneal)
        if o2m_aux is not None and self.o2m_k > 1 and self.o2m_loss_weight > 0.0:
            o2m_dec_bboxes, o2m_dec_scores, o2m_enc_bboxes, o2m_enc_scores = o2m_aux
            o2m_nq = o2m_dec_bboxes.shape[2]
            gt_groups = batch["gt_groups"]
            if sum(gt_groups) > 0:
                cls_chunks = batch["cls"].split(gt_groups)
                box_chunks = batch["bboxes"].split(gt_groups)
                o2m_cls_list, o2m_box_list, o2m_groups = [], [], []
                for c_img, b_img, g_n in zip(cls_chunks, box_chunks, gt_groups):
                    if g_n == 0:
                        o2m_groups.append(0)
                        continue
                    if getattr(self, 'o2m_scale_aware', False):
                        indices = scale_aware_indices(b_img, o2m_nq)
                        o2m_cls_list.append(c_img[indices])
                        o2m_box_list.append(b_img[indices])
                        o2m_groups.append(indices.numel())
                        continue
                    k_i = max(1, min(self.o2m_k, o2m_nq // g_n))
                    o2m_cls_list.append(c_img.repeat(k_i))
                    o2m_box_list.append(b_img.repeat(k_i, 1))
                    o2m_groups.append(g_n * k_i)
                o2m_batch = {
                    "cls": torch.cat(o2m_cls_list, dim=0),
                    "bboxes": torch.cat(o2m_box_list, dim=0),
                    "gt_groups": o2m_groups,
                }
            else:
                o2m_batch = batch
            o2m_all_bboxes = torch.cat([o2m_enc_bboxes.unsqueeze(0), o2m_dec_bboxes], dim=0)
            o2m_all_scores = torch.cat([o2m_enc_scores.unsqueeze(0), o2m_dec_scores], dim=0)
            o2m_loss = super().forward(o2m_all_bboxes, o2m_all_scores, o2m_batch, postfix="_o2m")
            if self.o2m_loss_weight != 1.0:
                o2m_loss = {k: v * self.o2m_loss_weight for k, v in o2m_loss.items()}
            total_loss.update(o2m_loss)

        return total_loss

    @staticmethod
    def get_dn_match_indices(dn_pos_idx, dn_num_group, gt_groups):
        """
        Get the match indices for denoising.

        Args:
            dn_pos_idx (List[torch.Tensor]): List of tensors containing positive indices for denoising.
            dn_num_group (int): Number of denoising groups.
            gt_groups (List[int]): List of integers representing the number of ground truths for each image.

        Returns:
            (List[tuple]): List of tuples containing matched indices for denoising.
        """
        dn_match_indices = []
        idx_groups = torch.as_tensor([0, *gt_groups[:-1]]).cumsum_(0)
        for i, num_gt in enumerate(gt_groups):
            if num_gt > 0:
                gt_idx = torch.arange(end=num_gt, dtype=torch.long) + idx_groups[i]
                gt_idx = gt_idx.repeat(dn_num_group)
                assert len(dn_pos_idx[i]) == len(gt_idx), "Expected the same length, "
                f"but got {len(dn_pos_idx[i])} and {len(gt_idx)} respectively."
                dn_match_indices.append((dn_pos_idx[i], gt_idx))
            else:
                dn_match_indices.append((torch.zeros([0], dtype=torch.long), torch.zeros([0], dtype=torch.long)))
        return dn_match_indices
