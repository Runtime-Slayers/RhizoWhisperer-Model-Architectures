"""
RhizoHybridTransformer: Edge-Lightweight CNN-Transformer Hybrid
==============================================================

Combines:
1. 3-stage depthwise-separable CNN stem (multi-scale local inductive bias)
2. Topology-Guided Positional Encoding (2D sinusoidal + learned radial bias)
3. Windowed Root Self-Attention (W-MSA / SW-MSA with wired relative position bias)
4. Root Query Cross-Attention (4 learned root archetype tokens with LayerNorm)
5. Progressive upsampling decoder

Default edge profile: embed_dim=48, num_heads=4, depth=2 (~80K parameters).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RhizoCNNStem(nn.Module):
    """Lightweight 3-stage depthwise-separable CNN stem."""

    def __init__(self, in_channels: int, embed_dim: int, depths=(2, 2, 2)):
        super().__init__()
        dims = [in_channels, max(embed_dim // 4, 4), max(embed_dim // 2, 8), embed_dim]

        self.stages = nn.ModuleList()
        for i, depth in enumerate(depths):
            layers = []
            for j in range(depth):
                in_ch = dims[i] if j == 0 else dims[i + 1]
                out_ch = dims[i + 1]
                layers.extend([
                    nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=max(1, in_ch), bias=False),
                    nn.BatchNorm2d(in_ch),
                    nn.ELU(inplace=True),
                    nn.Conv2d(in_ch, out_ch, 1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ELU(inplace=True),
                ])
            self.stages.append(nn.Sequential(*layers))

        self.downsamples = nn.ModuleList([nn.AvgPool2d(2, 2) for _ in range(len(depths) - 1)])

    def forward(self, x: torch.Tensor):
        features = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            features.append(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        return features


class TopologyGuidedPE(nn.Module):
    """2D sinusoidal positional encoding plus learned radial growth bias."""

    def __init__(self, embed_dim: int, max_size: int = 64):
        super().__init__()
        self.embed_dim = embed_dim

        pe = torch.zeros(embed_dim, max_size, max_size)
        half_c = embed_dim // 2
        y_pos = torch.arange(max_size, dtype=torch.float32).unsqueeze(1)
        x_pos = torch.arange(max_size, dtype=torch.float32).unsqueeze(1)

        if half_c >= 2:
            div_y = torch.exp(torch.arange(0, half_c - (half_c % 2), 2, dtype=torch.float32) * (-math.log(10000.0) / half_c))
            sin_y = torch.sin(y_pos * div_y)  # [max_size, k]
            cos_y = torch.cos(y_pos * div_y)
            for idx in range(div_y.numel()):
                pe[2 * idx, :, :] = sin_y[:, idx].view(max_size, 1).expand(max_size, max_size)
                pe[2 * idx + 1, :, :] = cos_y[:, idx].view(max_size, 1).expand(max_size, max_size)

        rem_c = embed_dim - half_c
        if rem_c >= 2:
            div_x = torch.exp(torch.arange(0, rem_c - (rem_c % 2), 2, dtype=torch.float32) * (-math.log(10000.0) / rem_c))
            sin_x = torch.sin(x_pos * div_x)
            cos_x = torch.cos(x_pos * div_x)
            for idx in range(div_x.numel()):
                pe[half_c + 2 * idx, :, :] = sin_x[:, idx].view(1, max_size).expand(max_size, max_size)
                pe[half_c + 2 * idx + 1, :, :] = cos_x[:, idx].view(1, max_size).expand(max_size, max_size)

        self.register_buffer("pe", pe.unsqueeze(0))
        self.radial_bias = nn.Parameter(torch.zeros(1, embed_dim, 1, 1))
        self.radial_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, c, h, w = x.shape
        pe = F.interpolate(self.pe[:, :c], size=(h, w), mode="bilinear", align_corners=False)

        y_coords = torch.arange(h, device=x.device, dtype=x.dtype) - (h / 2.0)
        x_coords = torch.arange(w, device=x.device, dtype=x.dtype) - (w / 2.0)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
        radial_dist = torch.sqrt(xx ** 2 + yy ** 2)
        radial_dist = radial_dist / (radial_dist.max() + 1e-6)
        radial_map = radial_dist.unsqueeze(0).unsqueeze(0)

        return x + pe + (self.radial_bias * radial_map * self.radial_scale)


class WindowedRootSelfAttention(nn.Module):
    """Windowed / shifted-window multi-head self-attention with relative position bias."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 8, shift: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift = shift
        self.shift_size = window_size // 2 if shift else 0
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, ws, ws]
        coords_flat = torch.flatten(coords, 1)  # [2, ws*ws]
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # [2, N, N]
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        rel_index = rel_coords.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", rel_index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ws = self.window_size

        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, [0, pad_w, 0, pad_h])
        _, _, hp, wp = x.shape

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))

        nh, nw = hp // ws, wp // ws
        x = x.view(b, c, nh, ws, nw, ws).permute(0, 2, 4, 3, 5, 1).contiguous()
        x = x.view(b * nh * nw, ws * ws, c)
        x = self.norm(x)

        qkv = self.qkv(x).reshape(-1, ws * ws, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            ws * ws, ws * ws, self.num_heads
        )
        attn = attn + rpb.permute(2, 0, 1).unsqueeze(0)
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, c)
        x = self.proj(x)

        x = x.view(b, nh, nw, ws, ws, c).permute(0, 5, 1, 3, 2, 4).contiguous().view(b, c, hp, wp)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(2, 3))

        return x[:, :, :h, :w]


class RootQueryCrossAttention(nn.Module):
    """Cross-attention between spatial features and learned Root Query Tokens."""

    def __init__(self, dim: int, num_queries: int = 4, num_heads: int = 4):
        super().__init__()
        self.num_queries = num_queries
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.root_queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w).permute(0, 2, 1)  # [B, HW, C]
        queries = self.root_queries.expand(b, -1, -1)  # [B, Q, C]

        q = self.q_proj(queries).view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_flat).view(b, h * w, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_flat).view(b, h * w, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, Q, HW]
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(b, self.num_queries, c)
        out = self.norm(self.out_proj(out))

        # Normalize per-pixel contribution over queries
        attn_spatial = attn.mean(dim=1)  # [B, Q, HW]
        attn_spatial = attn_spatial / (attn_spatial.sum(dim=1, keepdim=True) + 1e-6)
        query_contribution = torch.bmm(attn_spatial.transpose(1, 2), out).permute(0, 2, 1).view(b, c, h, w)

        return x + query_contribution


class RhizoTransformerBlock(nn.Module):
    """Transformer block: W-MSA/SW-MSA -> Root Query Attention -> Conv FFN."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 8, shift: bool = False, mlp_ratio: float = 2.0, num_queries: int = 4):
        super().__init__()
        self.window_attn = WindowedRootSelfAttention(dim, num_heads, window_size, shift)
        self.root_query_attn = RootQueryCrossAttention(dim, num_queries=num_queries, num_heads=num_heads)
        mlp_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, mlp_dim, 1),
            nn.ELU(inplace=True),
            nn.Conv2d(mlp_dim, dim, 1),
        )
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.window_attn(self.norm1(x))
        x = self.root_query_attn(x)
        x = x + self.ffn(self.norm2(x))
        return x


class RhizoHybridTransformer(nn.Module):
    """Ultra-lightweight CNN-Transformer hybrid for edge/drone root segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        embed_dim: int = 48,
        num_heads: int = 4,
        depth: int = 2,
        window_size: int = 8,
        num_queries: int = 4,
    ):
        super().__init__()
        self.stem = RhizoCNNStem(in_channels, embed_dim)
        self.pos_enc = TopologyGuidedPE(embed_dim)

        self.transformer_blocks = nn.ModuleList([
            RhizoTransformerBlock(embed_dim, num_heads, window_size, shift=(i % 2 == 1), num_queries=num_queries)
            for i in range(depth)
        ])

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, 2, 2),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ELU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ELU(inplace=True),
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, 2, 2),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ELU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(embed_dim // 4, embed_dim // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ELU(inplace=True),
        )

        self.final = nn.Sequential(
            nn.Conv2d(embed_dim // 4, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(inplace=True),
            nn.Conv2d(16, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        stem_features = self.stem(x)

        feat = self.pos_enc(stem_features[-1])
        for block in self.transformer_blocks:
            feat = block(feat)

        x = self.up1(feat)
        skip2 = stem_features[1]
        diff_h, diff_w = skip2.size(2) - x.size(2), skip2.size(3) - x.size(3)
        if diff_h or diff_w:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = self.dec1(x + skip2)

        x = self.up2(x)
        skip1 = stem_features[0]
        diff_h, diff_w = skip1.size(2) - x.size(2), skip1.size(3) - x.size(3)
        if diff_h or diff_w:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = self.dec2(x + skip1)

        out = self.final(x)
        if out.shape[2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
        return out
