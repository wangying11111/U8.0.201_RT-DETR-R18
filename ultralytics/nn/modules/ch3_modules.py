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
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv

__all__ = ('IASFFM', 'DySample', 'EMA', 'CGD')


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
    ) -> None:
        super().__init__()
        if eca_k % 2 == 0 or eca_k < 1:
            raise ValueError(f'eca_k must be a positive odd integer, got {eca_k}')
        self.channels = int(channels)
        self.reduction_channels = int(reduction_channels)
        self.alpha = float(alpha)
        self.beta_h = float(beta_h)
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
        mu = f_ll.mean(dim=(2, 3), keepdim=True)
        mad = (f_ll - mu).abs().mean(dim=(2, 3), keepdim=True)
        stat = torch.cat([mu, mad], dim=1).flatten(1)  # (B, 2C)
        gamma, beta = self.lf_mlp(stat).view(b, 2 * c, 1, 1).chunk(2, dim=1)
        f_ll_hat = (1.0 + self.alpha * torch.tanh(gamma)) * f_ll + beta

        # 3. High-frequency branch: low-frequency-guided bounded bidirectional modulation
        gap_h = f_h.mean(dim=(2, 3)).unsqueeze(1)                       # (B, 1, 3C)
        s_c = self.hf_eca(gap_h).transpose(1, 2).unsqueeze(-1)          # (B, 3C, 1, 1)
        s_s = self.hf_spatial(f_ll_hat)                                 # (B, 1, H/2, W/2)
        a_h = torch.tanh(s_c + s_s)                                     # (-1, 1)
        f_h_hat = f_h * (1.0 + self.beta_h * a_h)                       # (0.5, 1.5)

        # 4. Symmetric multi-subband reconstruction & residual fusion
        f_lh_hat, f_hl_hat, f_hh_hat = f_h_hat.chunk(3, dim=1)
        z = self.idwt(f_ll_hat, f_lh_hat, f_hl_hat, f_hh_hat)
        if pad_h or pad_w:
            z = z[:, :, :h, :w]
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
