"""Chapter 3 modules for U8.0.201_RT-DETR-R18 (v2.1 frozen specification).

Includes:
  - IASFFM: Illumination-Aware Spatial-Frequency Feature Adaptive Calibration Module
            (1-level orthogonal Haar DWT/IDWT via non-persistent register_buffer,
             Mean+MAD bounded residual affine low-frequency calibration,
             low-frequency-guided bounded bidirectional high-frequency modulation,
             symmetric IDWT reconstruction and learnable residual fusion).
  - DySample: Dynamic point-based upsampling (Liu et al., ICCV 2023, LP style).
  - EMA: Efficient Multi-Scale Attention with Cross-Spatial Learning (Ouyang et al., ICASSP 2023),
         implemented with ONNX/TensorRT-safe ReduceMean equivalents of AdaptiveAvgPool2d.
  - CGD: Contrast-Guided Residual Downsampling (ADCFF v2 Bottom-Up branch),
         preserving pretrained Conv(3x3, s=2) while adding a zero-initialized
         (MaxPool - AvgPool) local feature contrast gate & bottleneck compensation.
  - HiLoAIFI: High/Low-frequency decoupled intra-scale Transformer encoder replacing AIFI (layer 9).
  - P4MSC: P4 Multi-Scale Strip-Context Module for occluded medium-scale targets (40x40 F4),
         combining non-dilated 3x3 + strip (1x7/7x1, 1x11/11x1) depthwise convolutions with spatial
         selective gating and strict zero-initialized residual projection (INT8 DP4A friendly).
  - P4MSCv2: Decoupled, BN-free, physically scale-aligned (3/5/7) lightweight P4 bypass context module
         for IA-SFFM synergy (zero BatchNorm2d, LayerNorm2d per-pixel channel normalization, 256->48->256
         bottleneck with single zero-init expand and uniform-init spatial gate, ~26.8K params, INT8-safe).
  - P4CGF: F4 Cross-Scale Gated Fusion replacing naive Concat([X3_down, Y4]),
         performing bounded channel+spatial gating and zero-initialized cross-branch illumination
         residual injection from calibrated P3/X3_down into Y4 while preserving exact 512ch F4 RepC3 input.
  - FruitRegionCenterRingRefiner (FR-CRR): Lightweight Decoder-side fruit-interior center-ring
         refinement injected ONLY into the final classification query (decoupled from bbox regression).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv
from .transformer import AIFI, LayerNorm2d

__all__ = (
    'IASFFM',
    'DySample',
    'EMA',
    'CGD',
    'HiLoAIFI',
    'P4MSC',
    'P4MSCv2',
    'P4CGF',
    'FruitRegionCenterRingRefiner',
)


class IASFFM(nn.Module):
    """Illumination-Aware Spatial-Frequency Feature Adaptive Calibration Module (v2.1)."""

    def __init__(
        self,
        channels: int = 256,
        reduction_channels: int = 32,
        alpha: float = 0.5,
        beta_h: float = 0.5,
        eca_k: int = 5,
        init_lambda: float = 0.1,
        magnitude_pool: bool = False,
        ablation: str = 'full',
    ) -> None:
        super().__init__()
        if eca_k % 2 == 0 or eca_k < 1:
            raise ValueError(f'eca_k must be a positive odd integer, got {eca_k}')
        self.channels = int(channels)
        self.reduction_channels = int(reduction_channels)
        self.alpha = float(alpha)
        self.beta_h = float(beta_h)
        self.magnitude_pool = bool(magnitude_pool)
        if ablation not in ('full', 'no_lf', 'no_hf', 'std', 'no_res'):
            raise ValueError(f'Unknown IA-SFFM ablation: {ablation}')
        self.ablation = ablation
        self.eca_k = int(eca_k)

        # Fixed 1-level orthogonal 2D Haar kernels (4*C, 1, 2, 2).
        # Registered as non-persistent buffer so:
        #   1) ultralytics/engine/trainer.py (lines 218-230) never unfreezes it;
        #   2) ModelEMA.update() never introduces floating-point drift;
        #   3) .to(device) / .half() / .float() still move & cast it cleanly.
        k_ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        k_lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32)
        k_hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32)
        k_hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        haar_base = torch.stack([k_ll, k_lh, k_hl, k_hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
        haar_weight = haar_base.repeat(self.channels, 1, 1, 1).contiguous()    # (4C, 1, 2, 2)
        self.register_buffer('haar_weight', haar_weight, persistent=False)

        # Low-frequency branch: per-image Mean + MAD -> 2C -> reduction_channels -> 2C (zero-init last layer)
        self.lf_mlp = nn.Sequential(
            nn.Linear(2 * self.channels, self.reduction_channels),
            nn.ReLU(inplace=False),
            nn.Linear(self.reduction_channels, 2 * self.channels),
        )
        nn.init.zeros_(self.lf_mlp[-1].weight)
        nn.init.zeros_(self.lf_mlp[-1].bias)

        # High-frequency branch:
        #   S_c: ECA-inspired 1D Conv (k=5, no Sigmoid) over GAP(F_H)
        #   S_s: low-frequency-guided 1x1 Conv (no Sigmoid) over calibrated F_LL_hat
        self.hf_eca = nn.Conv1d(1, 1, kernel_size=self.eca_k, padding=self.eca_k // 2, bias=True)
        nn.init.zeros_(self.hf_eca.weight)
        nn.init.zeros_(self.hf_eca.bias)

        self.hf_spatial = nn.Conv2d(self.channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.hf_spatial.weight)
        nn.init.zeros_(self.hf_spatial.bias)

        # Outer approximate-identity residual gate: Y = X + lambda * (Z - X)
        self.res_lambda = nn.Parameter(torch.tensor(float(init_lambda), dtype=torch.float32))

        # Construct in the same order to preserve RNG for downstream layers.
        if ablation == 'no_lf':
            del self.lf_mlp
        elif ablation == 'no_hf':
            del self.hf_eca, self.hf_spatial
        elif ablation == 'no_res':
            del self.res_lambda

    def dwt(self, x: torch.Tensor):
        """Orthogonal 1-level Haar DWT returning (F_LL, F_LH, F_HL, F_HH)."""
        b, c, h, w = x.shape
        weight = self.haar_weight.to(dtype=x.dtype)
        sub = F.conv2d(x, weight, stride=2, groups=self.channels)
        # Grouped conv interleaves 4 subbands per channel -> reshape + unbind (NEVER chunk(4))
        return sub.reshape(b, c, 4, h // 2, w // 2).unbind(dim=2)

    def idwt(self, f_ll: torch.Tensor, f_lh: torch.Tensor, f_hl: torch.Tensor, f_hh: torch.Tensor) -> torch.Tensor:
        """Symmetric 1-level Haar IDWT reconstructing spatial feature map."""
        b, c, h2, w2 = f_ll.shape
        weight = self.haar_weight.to(dtype=f_ll.dtype)
        packed = torch.stack([f_ll, f_lh, f_hl, f_hh], dim=2).reshape(b, 4 * c, h2, w2)
        return F.conv_transpose2d(packed, weight, stride=2, groups=self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate') if (pad_h or pad_w) else x

        # 1. Orthogonal Haar decomposition
        f_ll, f_lh, f_hl, f_hh = self.dwt(x_in)
        f_h = torch.cat([f_lh, f_hl, f_hh], dim=1)  # (B, 3C, H/2, W/2)

        # 2. Low-frequency branch: Mean + MAD bounded residual affine calibration
        mode = getattr(self, 'ablation', 'full')  # checkpoints predating the ablations
        if mode == 'no_lf':
            f_ll_hat = f_ll
        else:
            mu = f_ll.mean(dim=(2, 3), keepdim=True)
            delta = f_ll - mu
            if mode == 'std':
                dispersion = delta.square().mean(dim=(2, 3), keepdim=True).clamp_min(1e-12).sqrt()
            else:
                dispersion = delta.abs().mean(dim=(2, 3), keepdim=True)
            stat = torch.cat([mu, dispersion], dim=1).flatten(1)  # (B, 2C)
            gamma, beta = self.lf_mlp(stat).view(b, 2 * c, 1, 1).chunk(2, dim=1)
            f_ll_hat = (1.0 + self.alpha * torch.tanh(gamma)) * f_ll + beta

        if mode == 'no_hf':
            f_h_hat = f_h
        else:
            # 3. High-frequency branch: low-frequency-guided bounded bidirectional modulation
            # Only change the descriptor. Keep signed coefficients for modulation and IDWT.
            descriptor = f_h.abs() if getattr(self, 'magnitude_pool', False) else f_h
            gap_h = descriptor.mean(dim=(2, 3)).unsqueeze(1)                # (B, 1, 3C)
            s_c = self.hf_eca(gap_h).transpose(1, 2).unsqueeze(-1)          # (B, 3C, 1, 1)
            s_s = self.hf_spatial(f_ll_hat)                                 # (B, 1, H/2, W/2)
            a_h = torch.tanh(s_c + s_s)                                     # (-1, 1)
            f_h_hat = f_h * (1.0 + self.beta_h * a_h)                       # (0.5, 1.5)

        # 4. Symmetric multi-subband reconstruction & residual fusion
        f_lh_hat, f_hl_hat, f_hh_hat = f_h_hat.chunk(3, dim=1)
        z = self.idwt(f_ll_hat, f_lh_hat, f_hl_hat, f_hh_hat)
        if pad_h or pad_w:
            z = z[:, :, :h, :w]
        if mode == 'no_res':
            return z
        return x + self.res_lambda * (z - x)


class DySample(nn.Module):
    """Dynamic point-based upsampling (Liu et al., ICCV 2023).

    Default frozen v2.1 setting: style='lp', scale=2, groups=4, dyscope=False.
    """

    def __init__(
        self,
        in_channels: int,
        scale: int = 2,
        style: str = 'lp',
        groups: int = 4,
        dyscope: bool = False,
    ) -> None:
        super().__init__()
        self.scale = int(scale)
        self.style = str(style)
        self.groups = int(groups)
        self.dyscope = bool(dyscope)
        assert self.style in ('lp', 'pl'), f'Unsupported DySample style: {self.style}'
        if self.style == 'pl':
            assert in_channels >= self.scale ** 2 and in_channels % self.scale ** 2 == 0
        assert in_channels >= self.groups and in_channels % self.groups == 0

        if self.style == 'pl':
            in_ch = in_channels // self.scale ** 2
            out_ch = 2 * self.groups
        else:
            in_ch = in_channels
            out_ch = 2 * self.groups * self.scale ** 2

        self.offset = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.offset.bias)

        if self.dyscope:
            self.scope = nn.Conv2d(in_ch, out_ch, kernel_size=1)
            nn.init.zeros_(self.scope.weight)
            nn.init.zeros_(self.scope.bias)

        self.register_buffer('init_pos', self._init_pos(), persistent=False)

    def _init_pos(self) -> torch.Tensor:
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1, dtype=torch.float32) / self.scale
        grid = torch.stack(torch.meshgrid([h, h], indexing='ij')).transpose(1, 2)
        return grid.repeat(1, self.groups, 1).reshape(1, -1, 1, 1).contiguous()

    def sample(self, x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        b, _, h, w = offset.shape
        offset = offset.view(b, 2, -1, h, w)
        coords_h = torch.arange(h, device=x.device, dtype=x.dtype) + 0.5
        coords_w = torch.arange(w, device=x.device, dtype=x.dtype) + 0.5
        coords = (
            torch.stack(torch.meshgrid([coords_w, coords_h], indexing='ij'))
            .transpose(1, 2)
            .unsqueeze(1)
            .unsqueeze(0)
        )
        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2.0 * (coords + offset) / normalizer - 1.0
        coords = (
            F.pixel_shuffle(coords.view(b, -1, h, w), self.scale)
            .view(b, 2, -1, self.scale * h, self.scale * w)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )
        return F.grid_sample(
            x.reshape(b * self.groups, -1, h, w),
            coords,
            mode='bilinear',
            align_corners=False,
            padding_mode='border',
        ).view(b, -1, self.scale * h, self.scale * w)

    def forward_lp(self, x: torch.Tensor) -> torch.Tensor:
        init_pos = self.init_pos.to(dtype=x.dtype)
        if self.dyscope:
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + init_pos
        else:
            offset = self.offset(x) * 0.25 + init_pos
        return self.sample(x, offset)

    def forward_pl(self, x: torch.Tensor) -> torch.Tensor:
        x_ = F.pixel_shuffle(x, self.scale)
        init_pos = self.init_pos.to(dtype=x.dtype)
        if self.dyscope:
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + init_pos
        return self.sample(x, offset)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.style == 'pl':
            return self.forward_pl(x)
        return self.forward_lp(x)


class EMA(nn.Module):
    """Efficient Multi-Scale Attention with Cross-Spatial Learning (Ouyang et al., ICASSP 2023).

    Uses exact mathematical ReduceMean equivalents of AdaptiveAvgPool2d((None, 1)),
    AdaptiveAvgPool2d((1, None)), and AdaptiveAvgPool2d((1, 1)) for clean ONNX/TensorRT export.
    """

    def __init__(self, channels: int, factor: int = 32) -> None:
        super().__init__()
        self.groups = int(factor)
        assert channels % self.groups == 0, f'channels ({channels}) must be divisible by factor ({self.groups})'
        c_g = channels // self.groups
        self.softmax = nn.Softmax(dim=-1)
        self.gn = nn.GroupNorm(c_g, c_g)
        self.conv1x1 = nn.Conv2d(c_g, c_g, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(c_g, c_g, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        c_g = c // self.groups
        group_x = x.reshape(b * self.groups, c_g, h, w)

        # 1x1 branch with H/W directional pooling (ONNX-safe ReduceMean)
        x_h = group_x.mean(dim=3, keepdim=True)                           # (B*g, c_g, H, 1)
        x_w = group_x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)       # (B*g, c_g, W, 1)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))                   # (B*g, c_g, H+W, 1)
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())

        # 3x3 local branch
        x2 = self.conv3x3(group_x)

        # Cross-spatial learning
        x11 = self.softmax(x1.mean(dim=(2, 3)).unsqueeze(1))              # (B*g, 1, c_g)
        x12 = x2.reshape(b * self.groups, c_g, h * w)                     # (B*g, c_g, H*W)
        x21 = self.softmax(x2.mean(dim=(2, 3)).unsqueeze(1))              # (B*g, 1, c_g)
        x22 = x1.reshape(b * self.groups, c_g, h * w)                     # (B*g, c_g, H*W)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


class CGD(nn.Module):
    """Contrast-Guided Residual Downsampling (ADCFF v2 Bottom-Up branch).

    Retains the exact pretrained `Conv(c1, c2, k=3, s=2)` as `self.main` so all
    524/533 pretrained weights transfer cleanly and BaseModel.fuse() fuses `self.main`
    automatically. Adds a normalization-free local feature contrast branch:
        F_diff = MaxPool2d(2, 2)(x) - AvgPool2d(2, 2)(x)  (>= 0; ~0 on uniform leaves)
        gate   = 1 + alpha * tanh(spatial_gate(F_diff))   (zero-init -> 1.0 identity)
        comp   = comp_expand(SiLU(comp_reduce(comp_dw(F_diff))))  (zero-init -> 0.0)
        y      = main(x) * gate + comp
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        reduction: int = 4,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.alpha = float(alpha)
        c_mid = max(16, self.c1 // int(reduction))

        # Exact pretrained Conv(3x3, s=2) main path (auto-fused by BaseModel.fuse())
        self.main = Conv(self.c1, self.c2, k=3, s=2)

        # Local feature contrast on aligned 2x2 windows
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # Bounded spatial re-weighting gate (zero-init -> exact identity 1.0 at step 0)
        self.spatial_gate = nn.Conv2d(self.c1, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

        # Lightweight depthwise-separable bottleneck detail compensation (zero-init output -> 0.0 at step 0)
        self.comp_dw = nn.Conv2d(self.c1, self.c1, kernel_size=3, stride=1, padding=1, groups=self.c1, bias=True)
        self.comp_reduce = nn.Conv2d(self.c1, c_mid, kernel_size=1, stride=1, padding=0, bias=True)
        self.comp_act = nn.SiLU(inplace=False)
        self.comp_expand = nn.Conv2d(c_mid, self.c2, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.zeros_(self.comp_expand.weight)
        nn.init.zeros_(self.comp_expand.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main_out = self.main(x)
        _, _, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        x_pool = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate') if (pad_h or pad_w) else x
        f_diff = self.max_pool(x_pool) - self.avg_pool(x_pool)

        gate = 1.0 + self.alpha * torch.tanh(self.spatial_gate(f_diff))
        comp = self.comp_expand(self.comp_act(self.comp_reduce(self.comp_dw(f_diff))))
        return main_out * gate + comp


class HiLoAIFI(nn.Module):
    """HiLo-Attention Intra-scale Feature Interaction (Scheme C, layer 9).

    Based on Pan et al., "Fast Vision Transformers with HiLo Attention" (NeurIPS 2022),
    adapted for RT-DETR AIFI (256ch, 20x20 P5 feature map):
      - Hi-Fi heads (0..h_heads-1): local window self-attention (window_size=2 -> 2x2 local detail windows)
      - Lo-Fi heads (h_heads..num_heads-1): global attention over AvgPool2d(window_size)-pooled K/V tokens
      - Exact DETR AIFI positional-encoding semantics: 2D sin-cos pos_embed added to Q/K only (V=src)
      - Unified cross-frequency `out_proj` + head-partitioned Q/K/V allow head-wise reuse of the 12
        pretrained AIFI tensors (ma.in_proj, ma.out_proj, fc1, fc2, norm1, norm2) -> 524/533 (same parameter count, different attention neighborhoods).
    """

    def __init__(
        self,
        c1: int = 256,
        cm: int = 1024,
        num_heads: int = 8,
        window_size: int = 2,
        alpha: float = 0.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert c1 % num_heads == 0, f'c1 ({c1}) must be divisible by num_heads ({num_heads})'
        self.c1 = int(c1)
        self.num_heads = int(num_heads)
        self.head_dim = self.c1 // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.ws = int(window_size)

        self.l_heads = int(self.num_heads * float(alpha))
        self.h_heads = self.num_heads - self.l_heads
        assert self.l_heads > 0 and self.h_heads > 0, 'Both Hi-Fi and Lo-Fi require >= 1 attention head'
        self.l_dim = self.l_heads * self.head_dim
        self.h_dim = self.h_heads * self.head_dim

        # Hi-Fi local window attention (heads 0..h_heads-1)
        self.h_q = nn.Linear(self.c1, self.h_dim, bias=True)
        self.h_k = nn.Linear(self.c1, self.h_dim, bias=True)
        self.h_v = nn.Linear(self.c1, self.h_dim, bias=True)

        # Lo-Fi global pooled attention (heads h_heads..num_heads-1)
        self.l_q = nn.Linear(self.c1, self.l_dim, bias=True)
        self.l_k = nn.Linear(self.c1, self.l_dim, bias=True)
        self.l_v = nn.Linear(self.c1, self.l_dim, bias=True)
        self.sr = nn.AvgPool2d(kernel_size=self.ws, stride=self.ws)

        # Unified cross-frequency output projection (exact match to pretrained AIFI ma.out_proj)
        self.out_proj = nn.Linear(self.c1, self.c1, bias=True)

        # FFN and LayerNorms (exact AIFI names for pretrained weight transfer)
        self.fc1 = nn.Linear(self.c1, int(cm))
        self.fc2 = nn.Linear(int(cm), self.c1)
        self.norm1 = nn.LayerNorm(self.c1)
        self.norm2 = nn.LayerNorm(self.c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.act = nn.GELU()

        self._init_hilo_weights()

    def _init_hilo_weights(self) -> None:
        for lin in (self.h_q, self.h_k, self.h_v, self.l_q, self.l_k, self.l_v, self.out_proj):
            nn.init.trunc_normal_(lin.weight, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def _hifi(self, qk_hwc: torch.Tensor, v_hwc: torch.Tensor) -> torch.Tensor:
        b, h, w, c = qk_hwc.shape
        h_g, w_g = h // self.ws, w // self.ws
        ws2 = self.ws * self.ws
        qk_win = qk_hwc.reshape(b, h_g, self.ws, w_g, self.ws, c).permute(0, 1, 3, 2, 4, 5).reshape(
            b * h_g * w_g, ws2, c
        )
        v_win = v_hwc.reshape(b, h_g, self.ws, w_g, self.ws, c).permute(0, 1, 3, 2, 4, 5).reshape(
            b * h_g * w_g, ws2, c
        )
        q = self.h_q(qk_win).reshape(b * h_g * w_g, ws2, self.h_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.h_k(qk_win).reshape(b * h_g * w_g, ws2, self.h_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.h_v(v_win).reshape(b * h_g * w_g, ws2, self.h_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b * h_g * w_g, ws2, self.h_dim)
        out = out.reshape(b, h_g, w_g, self.ws, self.ws, self.h_dim).permute(0, 1, 3, 2, 4, 5).reshape(
            b, h, w, self.h_dim
        )
        return out

    def _lofi(self, qk_hwc: torch.Tensor, v_hwc: torch.Tensor) -> torch.Tensor:
        b, h, w, c = qk_hwc.shape
        q = self.l_q(qk_hwc).reshape(b, h * w, self.l_heads, self.head_dim).permute(0, 2, 1, 3)
        k_pool = self.sr(qk_hwc.permute(0, 3, 1, 2)).reshape(b, c, -1).permute(0, 2, 1)
        v_pool = self.sr(v_hwc.permute(0, 3, 1, 2)).reshape(b, c, -1).permute(0, 2, 1)
        n_pool = k_pool.shape[1]
        k = self.l_k(k_pool).reshape(b, n_pool, self.l_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.l_v(v_pool).reshape(b, n_pool, self.l_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, h, w, self.l_dim)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pad_h = (self.ws - h % self.ws) % self.ws
        pad_w = (self.ws - w % self.ws) % self.ws
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate') if (pad_h or pad_w) else x
        hp, wp = x_in.shape[2], x_in.shape[3]

        pos_embed = AIFI.build_2d_sincos_position_embedding(wp, hp, c).to(device=x.device, dtype=x.dtype)
        src = x_in.flatten(2).permute(0, 2, 1)  # (B, hp*wp, C)
        qk_hwc = (src + pos_embed).reshape(b, hp, wp, c)
        v_hwc = src.reshape(b, hp, wp, c)

        attn_cat = torch.cat([self._hifi(qk_hwc, v_hwc), self._lofi(qk_hwc, v_hwc)], dim=-1).reshape(b, hp * wp, c)
        attn_out = self.out_proj(attn_cat)
        src = self.norm1(src + self.dropout1(attn_out))
        ffn_out = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = self.norm2(src + self.dropout2(ffn_out))

        out = src.permute(0, 2, 1).reshape(b, c, hp, wp)
        if pad_h or pad_w:
            out = out[:, :, :h, :w]
        return out.contiguous()


class P4MSC(nn.Module):
    """P4 Multi-Scale Strip-Context Module (P4-MSC) for occluded medium-scale tomatoes (40x40 F4).

    Targets the dominant medium-scale subset (87.1% of tomato_clean_v2 boxes) orthogonally to
    P3 IA-SFFM (80x80). Combines non-dilated multi-scale depthwise branches (3x3 local contour,
    1x7+7x1 leaf-crossing context, 1x11+11x1 cluster context) with a lightweight spatial selective
    gate and a strictly zero-initialized 1x1 residual projection (`Y = X + res_lambda * proj(ctx)`).

    All operations are standard Conv2d/DWConv/BN/Softmax (zero GridSample or dilation artifacts),
    preserving 524/533 pretrained weights and full TensorRT INT8 DP4A friendliness.
    """

    def __init__(
        self,
        c1: int = 256,
        k_mid: int = 7,
        k_long: int = 11,
        init_lambda: float = 0.1,
    ) -> None:
        super().__init__()
        if k_mid % 2 == 0 or k_long % 2 == 0 or k_mid < 3 or k_long < 3:
            raise ValueError(f'Strip kernels must be odd integers >= 3, got k_mid={k_mid}, k_long={k_long}')
        self.c1 = int(c1)
        self.k_mid = int(k_mid)
        self.k_long = int(k_long)

        # Branch 1: fine local contour (3x3 DWConv)
        self.dw3 = nn.Conv2d(self.c1, self.c1, kernel_size=3, padding=1, groups=self.c1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.c1)

        # Branch 2: leaf-crossing strip context (1xk_mid -> k_midx1 DWConv)
        pm = self.k_mid // 2
        self.dw_mid = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=(1, self.k_mid), padding=(0, pm), groups=self.c1, bias=False),
            nn.Conv2d(self.c1, self.c1, kernel_size=(self.k_mid, 1), padding=(pm, 0), groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1),
        )

        # Branch 3: cluster-level long strip context (1xk_long -> k_longx1 DWConv)
        pl = self.k_long // 2
        self.dw_long = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=(1, self.k_long), padding=(0, pl), groups=self.c1, bias=False),
            nn.Conv2d(self.c1, self.c1, kernel_size=(self.k_long, 1), padding=(pl, 0), groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1),
        )

        self.act = nn.SiLU(inplace=False)

        # Spatial selective gate over the 3 receptive-field scales
        self.gate_conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=True)

        # Zero-initialized residual output projection -> exact identity at epoch 0
        self.proj = nn.Conv2d(self.c1, self.c1, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        self.res_lambda = nn.Parameter(torch.tensor(float(init_lambda), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.act(self.bn3(self.dw3(x)))
        b2 = self.act(self.dw_mid(x))
        b3 = self.act(self.dw_long(x))

        fused = b1 + b2 + b3
        desc = torch.cat([fused.mean(dim=1, keepdim=True), fused.amax(dim=1, keepdim=True)], dim=1)
        weights = self.gate_conv(desc).softmax(dim=1)  # (B, 3, H, W)

        ctx = weights[:, 0:1] * b1 + weights[:, 1:2] * b2 + weights[:, 2:3] * b3
        return x + self.res_lambda * self.proj(ctx)


class P4MSCv2(nn.Module):
    """Decoupled, BN-free, physically scale-aligned P4 Multi-Scale Strip-Context Module (P4-MSC-v2).

    Fixes all 4 code/topology defects found when pairing P4-MSC (v1) with P3 IA-SFFM:
      1. Topology (via YAML): attached strictly as a Decoder-P4 bypass branch (downsample_convs.1 -> F5
         reads directly from pretrained F4 RepC3, zero F5 cascade perturbation).
      2. Zero BatchNorm2d: replaces v1's 3 fresh BatchNorm2d(momentum=0.03) layers (which drifted under
         batch=8 downstream of IA-SFFM and were missed by BaseModel.fuse()) with per-pixel LayerNorm2d
         (100% batch-independent, invariant to IA-SFFM global affine shifts, pure opset-16/TRT-8.6 ops).
      3. Physical medium-target scale alignment: uses (3, 5, 7) strip kernels on 40x40 P4 (stride 16 ->
         48 / 80 / 112 px receptive fields matching 32-96 px medium tomatoes, instead of 176 px k=11
         which smeared adjacent fruits of different maturity stages).
      4. Lightweight clean zero-init startup: 256->d->256 bottleneck (~26.8K params for d=48, 3x lighter
         than v1's 78.6K) with uniform-init spatial gate and single zero-init expand (no res_lambda=0.1
         double damping).
    """

    def __init__(
        self,
        c1: int = 256,
        k_mid: int = 5,
        k_long: int = 7,
        bottleneck: int = 48,
    ) -> None:
        super().__init__()
        if k_mid % 2 == 0 or k_long % 2 == 0 or k_mid < 3 or k_long < 3:
            raise ValueError(f'Strip kernels must be odd integers >= 3, got k_mid={k_mid}, k_long={k_long}')
        if bottleneck <= 0:
            raise ValueError(f'bottleneck must be positive, got {bottleneck}')
        self.c1 = int(c1)
        self.k_mid = int(k_mid)
        self.k_long = int(k_long)
        self.bottleneck = int(bottleneck)

        # Per-pixel channel normalization in low-rank subspace (0 BatchNorm2d, batch-size invariant)
        self.reduce = nn.Conv2d(self.c1, self.bottleneck, kernel_size=1, bias=True)
        self.norm = LayerNorm2d(self.bottleneck, eps=1e-5)
        self.act = nn.SiLU(inplace=False)

        # Physically scale-aligned BN-free depthwise strip branches (48 / 80 / 112 px on 640x640 P4)
        self.dw3 = nn.Conv2d(
            self.bottleneck, self.bottleneck, kernel_size=3, padding=1, groups=self.bottleneck, bias=True
        )
        pm = self.k_mid // 2
        self.dw_mid = nn.Sequential(
            nn.Conv2d(
                self.bottleneck, self.bottleneck, kernel_size=(1, self.k_mid),
                padding=(0, pm), groups=self.bottleneck, bias=False,
            ),
            nn.Conv2d(
                self.bottleneck, self.bottleneck, kernel_size=(self.k_mid, 1),
                padding=(pm, 0), groups=self.bottleneck, bias=True,
            ),
        )
        pl = self.k_long // 2
        self.dw_long = nn.Sequential(
            nn.Conv2d(
                self.bottleneck, self.bottleneck, kernel_size=(1, self.k_long),
                padding=(0, pl), groups=self.bottleneck, bias=False,
            ),
            nn.Conv2d(
                self.bottleneck, self.bottleneck, kernel_size=(self.k_long, 1),
                padding=(pl, 0), groups=self.bottleneck, bias=True,
            ),
        )

        # Zero-init spatial selective gate -> strictly uniform [1/3, 1/3, 1/3] at epoch 0
        self.gate_conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.gate_conv.weight)
        nn.init.zeros_(self.gate_conv.bias)

        # Single zero-init residual expand -> exact identity at step 0 with full-LR wake-up (no 0.1 damping)
        self.expand = nn.Conv2d(self.bottleneck, self.c1, kernel_size=1, bias=True)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.act(self.norm(self.reduce(x)))
        b1 = self.act(self.dw3(u))
        b2 = self.act(self.dw_mid(u))
        b3 = self.act(self.dw_long(u))

        fused = b1 + b2 + b3
        desc = torch.cat([fused.mean(dim=1, keepdim=True), fused.amax(dim=1, keepdim=True)], dim=1)
        weights = self.gate_conv(desc).softmax(dim=1)  # (B, 3, H, W)
        ctx = weights[:, 0:1] * b1 + weights[:, 1:2] * b2 + weights[:, 2:3] * b3
        return x + self.expand(ctx)


class P4CGF(nn.Module):
    """F4 Cross-Scale Gated Fusion (P4-CGF) replacing naive Concat([X3_down, Y4]).

    Receives [x_bu (256ch from P3/IA-SFFM downsample), x_td (256ch from Y4 top-down)] and returns
    a 512ch feature map matching the exact pretrained input layout of F4 RepC3:
      1. Bounded channel-wise cross-scale calibration gate (GAP -> 512 -> hidden -> 512, zero-init)
      2. Bounded spatial foreground/illumination gate (mean+max over both streams -> 2 maps, zero-init)
      3. Zero-initialized lightweight cross-branch projection injecting calibrated x_bu residuals into x_td

    At initialization, g_bu == 1, g_td == 1, cross_proj == 0 -> bit-for-bit identical to Concat([x_bu, x_td]).
    """

    def __init__(
        self,
        c1: int = 256,
        reduction: int = 8,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.alpha = float(alpha)
        c_mid = max(16, (2 * self.c1) // int(reduction))
        c_cross = max(16, self.c1 // int(reduction))

        # Channel-wise cross-scale gate (1x1 Conv on ONNX-safe ReduceMean GAP)
        self.c_mlp = nn.Sequential(
            nn.Conv2d(2 * self.c1, c_mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(c_mid, 2 * self.c1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.c_mlp[-1].weight)
        nn.init.zeros_(self.c_mlp[-1].bias)

        # Spatial-wise cross-scale gate (2 maps: [s_bu, s_td])
        self.s_conv = nn.Conv2d(4, 2, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.s_conv.weight)
        nn.init.zeros_(self.s_conv.bias)

        # Cross-branch residual projection: calibrated x_bu -> uncalibrated x_td (Y4)
        self.cross_proj = nn.Sequential(
            nn.Conv2d(self.c1, c_cross, kernel_size=1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(c_cross, self.c1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.cross_proj[-1].weight)
        nn.init.zeros_(self.cross_proj[-1].bias)

    def forward(self, x):
        x_bu, x_td = x[0], x[1]
        x_cat = torch.cat([x_bu, x_td], dim=1)

        gap = x_cat.mean(dim=(2, 3), keepdim=True)
        c_bu, c_td = self.c_mlp(gap).chunk(2, dim=1)

        s_desc = torch.cat([
            x_bu.mean(dim=1, keepdim=True),
            x_bu.amax(dim=1, keepdim=True),
            x_td.mean(dim=1, keepdim=True),
            x_td.amax(dim=1, keepdim=True),
        ], dim=1)
        s_bu, s_td = self.s_conv(s_desc).chunk(2, dim=1)

        g_bu = 1.0 + self.alpha * torch.tanh(c_bu + s_bu)
        g_td = 1.0 + self.alpha * torch.tanh(c_td + s_td)

        x_bu_out = x_bu * g_bu
        x_td_out = x_td * g_td + self.cross_proj(x_bu)
        return torch.cat([x_bu_out, x_td_out], dim=1)


class FruitRegionCenterRingRefiner(nn.Module):
    """Lightweight Decoder-side Fruit-Region Center-Ring Refinement (FR-CRR) for tomato maturity classification.

    Addresses the medium-target maturity classification gap (useCats=0 R18 beats YOLOv8m while half/ripe
    classification lags) without stacking a second trainable module in the Neck (avoiding ep-7 overfitting).

    Key properties:
      1. Task-aware spatial decoupling (TSD CVPR 2020; Decoupled DETR ICCV 2023): refines ONLY the final
         classification query using detached predicted boxes; bbox regression stays 100% untouched.
      2. Non-uniform tomato ripening prior: samples 13 static interior points on calibrated P3 (80x80):
         5 core points (r=0.14) + 8 elliptical ring points (r=0.34, strictly inside the fruit pericarp
         and clear of all 4 rectangular corners where green leaves reside), fusing [F_center, F_ring, F_center-F_ring].
         Also supports `mode='avg'` (plain uniform 13-point average) as an exact scientific ablation control.
      3. Anti-overfitting & TensorRT/ONNX safety: low-rank 1x1 projection BEFORE grid_sample (256->48,
         total <50K params = +0.25% of R18, 4x lower sampling bandwidth), LayerNorm + Dropout(0.1),
         zero-initialized residual output projection with learnable gate lambda=0.1, non-persistent offset
         buffer, and standard static 4D F.grid_sample (ONNX opset 16 compatible).
    """

    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 256,
        bottleneck_dim: int = 48,
        mode: str = 'center_ring',
        dropout: float = 0.1,
        init_lambda: float = 0.1,
        center_radius: float = 0.14,
        ring_radius: float = 0.34,
    ) -> None:
        super().__init__()
        if mode not in ('center_ring', 'avg'):
            raise ValueError(f'Unsupported FR-CRR mode: {mode}')
        if bottleneck_dim <= 0 or not (0.0 <= dropout < 1.0):
            raise ValueError(f'Invalid FR-CRR bottleneck_dim={bottleneck_dim} or dropout={dropout}')
        self.mode = mode
        self.in_channels = int(in_channels)
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.n_center = 5
        self.n_ring = 8

        # 5 core points (center + 4 inner cross) + 8 elliptical ring points (r=0.34 avoids box corners)
        pts = [
            (0.0, 0.0),
            (float(center_radius), 0.0),
            (-float(center_radius), 0.0),
            (0.0, float(center_radius)),
            (0.0, -float(center_radius)),
        ]
        for k in range(self.n_ring):
            theta = 2.0 * math.pi * k / self.n_ring
            pts.append((float(ring_radius) * math.cos(theta), float(ring_radius) * math.sin(theta)))
        offsets = torch.tensor(pts, dtype=torch.float32).view(1, 1, len(pts), 2).contiguous()
        # Non-persistent buffer: immune to trainer.py parameter unfreezing and excluded from state_dict
        self.register_buffer('sample_offsets', offsets, persistent=False)

        # Low-rank projection on P3 once per image before grid_sample (ReLU for INT8 quantization friendliness)
        self.in_proj = nn.Sequential(
            nn.Conv2d(self.in_channels, self.bottleneck_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.bottleneck_dim),
            nn.ReLU(inplace=False),
        )
        fused_dim = self.bottleneck_dim * 3 if mode == 'center_ring' else self.bottleneck_dim
        self.norm = nn.LayerNorm(fused_dim)
        self.drop = nn.Dropout(float(dropout))
        self.out_proj = nn.Linear(fused_dim, self.hidden_dim)
        self.res_lambda = nn.Parameter(torch.tensor(float(init_lambda)))

        # Strict zero-init identity at epoch 0 so pretrained classification head starts undisturbed
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def extract_region_features(self, p3_feat: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
        """Sample P3 interior features using detached normalized xywh boxes [B, Nq, 4]."""
        feat_low = self.in_proj(p3_feat)  # [B, d, H, W]
        boxes = pred_boxes.detach()
        offsets = self.sample_offsets.to(device=boxes.device, dtype=boxes.dtype)
        # Map normalized [0, 1] box coordinates -> [-1, 1] grid for align_corners=False bilinear sampling
        pts_01 = boxes[..., None, :2] + boxes[..., None, 2:] * offsets  # [B, Nq, 13, 2]
        grid = (pts_01 * 2.0 - 1.0).clamp(-1.0, 1.0).to(dtype=feat_low.dtype)

        sampled = F.grid_sample(
            feat_low,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        ).permute(0, 2, 3, 1)  # [B, Nq, 13, d]

        if self.mode == 'center_ring':
            f_center = sampled[:, :, :self.n_center, :].mean(dim=2)
            f_ring = sampled[:, :, self.n_center:, :].mean(dim=2)
            return torch.cat([f_center, f_ring, f_center - f_ring], dim=-1)  # [B, Nq, 3d]
        return sampled.mean(dim=2)  # [B, Nq, d]

    def forward(self, query: torch.Tensor, p3_feat: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
        """Refine classification query only: Q_cls' = Q + lambda * out_proj(drop(norm(region_feat)))."""
        region_feat = self.extract_region_features(p3_feat, pred_boxes)
        delta = self.out_proj(self.drop(self.norm(region_feat)))
        return query + self.res_lambda * delta
