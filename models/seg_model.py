# SPDX-License-Identifier: LicenseRef-L2S-CTA-Research-1.0
# L2S-CTA licensing notice updated 2026-12-16. See LICENSE for scope and prior grants.
import math

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalAttnBlock2D(nn.Module):
    def __init__(
        self,
        channels: int,
        radius: int = 3,
        num_heads: int = 4,
        gn_groups: int = 8,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_ratio: float = 2.0,
        use_ffn: bool = True,
        init_scale: float = 1e-3,
    ):
        super().__init__()
        if channels % gn_groups != 0:
            gn_groups = 7
            num_heads = 7
        self.norm1 = nn.GroupNorm(num_groups=min(gn_groups, channels), num_channels=channels)
        self.attn = LocalQKVAttention2D(
            in_channels=channels,
            radius=radius,
            num_heads=min(num_heads, channels),
            normalize=True,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )

        self.gamma1 = nn.Parameter(torch.ones(1) * init_scale)

        self.use_ffn = use_ffn
        if use_ffn:
            hidden = int(channels * ffn_ratio)
            self.norm2 = nn.GroupNorm(num_groups=min(gn_groups, channels), num_channels=channels)
            self.ffn = nn.Sequential(
                nn.Conv2d(channels, hidden, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(hidden, channels, 1, bias=False),
            )
            self.gamma2 = nn.Parameter(torch.ones(1) * init_scale)

    def forward(self, x_ref, x_src):
        h = self.norm1(x_ref)
        a = self.attn(h, x_src)
        x = x_ref + self.gamma1 * a

        if self.use_ffn:
            h2 = self.norm2(x)
            f = self.ffn(h2)
            x = x + self.gamma2 * f

        return x


class LocalQKVAttention2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 256,
        qk_channels: int = None,
        v_channels: int = None,
        out_channels: int = None,
        radius: int = 3,
        num_heads: int = 4,
        bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        normalize: bool = True,
        temperature: float = None,
    ):
        super().__init__()
        self.r = int(radius)
        self.k = 2 * self.r + 1
        self.kk = self.k * self.k

        self.in_channels = int(in_channels)
        self.num_heads = int(num_heads)

        qk_channels = qk_channels or in_channels
        v_channels = v_channels or in_channels
        out_channels = out_channels or in_channels

        assert qk_channels % self.num_heads == 0, "qk_channels must be divisible by num_heads"
        assert v_channels % self.num_heads == 0, "v_channels must be divisible by num_heads"

        self.qk_channels = int(qk_channels)
        self.v_channels = int(v_channels)
        self.out_channels = int(out_channels)

        self.head_dim_qk = self.qk_channels // self.num_heads
        self.head_dim_v = self.v_channels // self.num_heads

        self.to_q = nn.Conv2d(self.in_channels, self.qk_channels, kernel_size=1, bias=bias)
        self.to_k = nn.Conv2d(self.in_channels, self.qk_channels, kernel_size=1, bias=bias)
        self.to_v = nn.Conv2d(self.in_channels, self.v_channels, kernel_size=1, bias=bias)

        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        self.proj = nn.Conv2d(self.v_channels, self.out_channels, kernel_size=1, bias=bias)
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

        self.normalize_qk = bool(normalize)
        if temperature is None:
            self.scale = 1.0 / math.sqrt(self.head_dim_qk)
        else:
            self.scale = float(temperature)

    def forward(self, f_ref: torch.Tensor, f_src: torch.Tensor) -> torch.Tensor:
        assert f_ref.ndim == 4 and f_src.ndim == 4
        assert f_ref.shape == f_src.shape
        B, C, H, W = f_ref.shape
        HW = H * W

        q = self.to_q(f_ref)
        k = self.to_k(f_src)
        v = self.to_v(f_src)

        if self.normalize_qk:
            q = F.normalize(q, dim=1, eps=1e-6)
            k = F.normalize(k, dim=1, eps=1e-6)

        q = q.view(B, self.num_heads, self.head_dim_qk, HW)

        k_unf = F.unfold(k, kernel_size=self.k, padding=self.r, stride=1)
        k_unf = k_unf.view(B, self.num_heads, self.head_dim_qk, self.kk, HW)

        v_unf = F.unfold(v, kernel_size=self.k, padding=self.r, stride=1)
        v_unf = v_unf.view(B, self.num_heads, self.head_dim_v, self.kk, HW)

        attn_logits = (q.unsqueeze(3) * k_unf).sum(dim=2) * self.scale

        attn = F.softmax(attn_logits, dim=2)
        attn = self.attn_drop(attn)

        out = (v_unf * attn.unsqueeze(2)).sum(dim=3)

        out = out.view(B, self.v_channels, H, W)

        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class CorrFusionUNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = 'efficientnet-b6',
        in_channels: int = 1,
        classes: int = 1,
        corr_radius: int = 3,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=in_channels,
            classes=classes,
        )

        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        stage_channels = list(self.base.encoder.out_channels)

        self.corr = nn.ModuleList()
        self.fuse = nn.ModuleList()

        for ch in stage_channels:
            self.corr.append(
                LocalAttnBlock2D(
                    channels=ch,
                    radius=corr_radius,
                    num_heads=min(num_heads, ch),
                )
            )
            self.fuse.append(
                nn.Sequential(
                    nn.Conv2d(ch * 3, ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(ch),
                    nn.ReLU(inplace=True),
                )
            )

    def _to_bthw(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input, got {x.shape}")
        if x.shape[1] in (1, 3) and x.shape[2] not in (1, 3):
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        return x

    def forward(self, x: torch.Tensor):
        x = self._to_bthw(x)
        B, T, C, H, W = x.shape
        if T < 3:
            raise ValueError("Need at least 3 frames (t-1,t,t+1).")
        center = T // 2

        x_flat = x.view(B * T, C, H, W)
        feats = self.base.encoder(x_flat)
        feats_bt = [f.view(B, T, f.shape[1], f.shape[2], f.shape[3]) for f in feats]
        feats_center = [f[:, center] for f in feats_bt]

        for i, f_stage in enumerate(feats_bt):
            f_t = f_stage[:, center]
            f_prev = f_stage[:, center - 1]
            f_next = f_stage[:, center + 1] if center + 1 < T else f_stage[:, center]

            a_prev = self.corr[i](f_t, f_prev)
            a_next = self.corr[i](f_t, f_next)

            f_fused = torch.cat([f_t, a_prev, a_next], dim=1)
            f_fused = self.drop(self.fuse[i](f_fused))

            feats_center[i] = f_fused

        dec = self.base.decoder(feats_center)
        logits = self.base.segmentation_head(dec)
        return logits, dec
