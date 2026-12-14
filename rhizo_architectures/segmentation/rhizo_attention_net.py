"""
RhizoAttentionNet: Tubular Attention Network for Root Segmentation
===================================================================

Domain-specific architecture for filamentary root networks combining:
1. Oriented Tubular Attention Module (OTAM): learnable depthwise directional
   strip/ridge filters initialized at 0, 45, 90, 135 deg (or arbitrary N angles).
2. Root-Aware Squeeze-and-Excitation (RASE): channel calibration with frequency bias.
3. Multi-Scale Root Feature Pyramid (MSRFP): dilated branches (r=1,3,5) + global context.
4. Deep supervision auxiliary heads across decoder levels.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_oriented_ridge_kernel(angle_deg: float, kernel_length: int) -> torch.Tensor:
    """Build a normalized 2D directional ridge kernel oriented at ``angle_deg``."""
    k = kernel_length | 1  # Ensure odd kernel size
    half = k // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    theta = math.radians(angle_deg)
    # Coordinates along and perpendicular to the root axis
    along = xx * math.cos(theta) + yy * math.sin(theta)
    perp = -xx * math.sin(theta) + yy * math.cos(theta)

    sigma_along = max(k / 3.0, 1.0)
    sigma_perp = 0.75
    kernel = torch.exp(-(along ** 2) / (2.0 * sigma_along ** 2) - (perp ** 2) / (2.0 * sigma_perp ** 2))
    kernel = kernel / (kernel.sum() + 1e-8)
    return kernel


class OrientedTubularAttention(nn.Module):
    """
    Applies directional depthwise filtering along ``num_orientations`` angles
    (default 4 cardinal orientations: 0, 45, 90, 135 deg) with strip length
    ``kernel_length`` and aggregates via per-pixel spatial softmax gating.
    """

    def __init__(self, channels: int, num_orientations: int = 4, kernel_length: int = 11):
        super().__init__()
        self.num_orientations = num_orientations
        self.kernel_length = kernel_length | 1
        pad = self.kernel_length // 2

        self.oriented_convs = nn.ModuleList()
        for i in range(num_orientations):
            angle = i * (180.0 / num_orientations)
            conv = nn.Conv2d(
                channels,
                channels,
                kernel_size=self.kernel_length,
                padding=pad,
                groups=channels,
                bias=False,
            )
            with torch.no_grad():
                base_k = _build_oriented_ridge_kernel(angle, self.kernel_length)
                conv.weight.copy_(base_k.view(1, 1, self.kernel_length, self.kernel_length).expand(channels, 1, -1, -1))
            self.oriented_convs.append(
                nn.Sequential(
                    conv,
                    nn.BatchNorm2d(channels),
                    nn.ELU(inplace=True),
                )
            )

        self.orientation_gate = nn.Sequential(
            nn.Conv2d(channels * num_orientations, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ELU(inplace=True),
            nn.Conv2d(channels, num_orientations, kernel_size=1),
            nn.Softmax(dim=1),
        )

        self.project = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        oriented_features = [conv(x) for conv in self.oriented_convs]
        stacked = torch.cat(oriented_features, dim=1)
        weights = self.orientation_gate(stacked)  # [B, N, H, W]

        combined = torch.zeros_like(x)
        for i, feat in enumerate(oriented_features):
            combined = combined + feat * weights[:, i:i + 1, :, :]

        return x + self.project(combined)


class RootAwareSE(nn.Module):
    """Channel attention with a learnable per-channel prior bias."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ELU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )
        self.root_bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.squeeze(x).view(b, c)
        scale = self.excitation(scale).view(b, c, 1, 1)
        scale = scale + torch.sigmoid(self.root_bias)
        return x * scale


class MultiScaleRootPyramid(nn.Module):
    """Multi-scale dilated convolution pyramid (rates 1, 3, 5) + global pooling."""

    def __init__(self, channels: int):
        super().__init__()
        branch_ch = max(channels // 4, 1)

        self.fine_branch = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ELU(inplace=True),
        )
        self.medium_branch = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ELU(inplace=True),
        )
        self.thick_branch = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=3, padding=5, dilation=5, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ELU(inplace=True),
        )
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.ELU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fine = self.fine_branch(x)
        medium = self.medium_branch(x)
        thick = self.thick_branch(x)
        glob = F.interpolate(self.global_branch(x), size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([fine, medium, thick, glob], dim=1))


class RhizoAttnEncoderBlock(nn.Module):
    """Encoder block integrating optional OTAM and RASE."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        use_otam: bool = True,
        num_orientations: int = 4,
        kernel_length: int = 11,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )
        self.otam = (
            OrientedTubularAttention(out_ch, num_orientations=num_orientations, kernel_length=kernel_length)
            if use_otam
            else nn.Identity()
        )
        self.rase = RootAwareSE(out_ch)
        self.pool = nn.AvgPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.otam(x)
        x = self.rase(x)
        return x, self.pool(x)


class RhizoAttnDecoderBlock(nn.Module):
    """Decoder block integrating MSRFP multi-scale fusion."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_msrfp: bool = True, dropout: float = 0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.skip_adapt = nn.Conv2d(skip_ch, out_ch, 1) if skip_ch != out_ch else nn.Identity()
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )
        self.msrfp = MultiScaleRootPyramid(out_ch) if use_msrfp else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        if diff_h != 0 or diff_w != 0:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = x + self.skip_adapt(skip)
        x = self.conv(x)
        return self.msrfp(x)


class RhizoAttentionNet(nn.Module):
    """Highest-accuracy RHIZO-NET segmentation backbone (OTAM + MSRFP + RASE)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features=None,
        num_orientations: int = 4,
        kernel_length: int = 11,
        dropout: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [24, 48, 96, 192, 384]
        self.features = list(features)

        self.encoders = nn.ModuleList()
        prev_ch = in_channels
        for i, feat in enumerate(self.features[:-1]):
            use_otam = i >= 1
            self.encoders.append(
                RhizoAttnEncoderBlock(
                    prev_ch,
                    feat,
                    use_otam=use_otam,
                    num_orientations=num_orientations,
                    kernel_length=kernel_length,
                    dropout=dropout,
                )
            )
            prev_ch = feat

        self.bottleneck = nn.Sequential(
            nn.Conv2d(self.features[-2], self.features[-1], 3, padding=1, bias=False),
            nn.BatchNorm2d(self.features[-1]),
            nn.ELU(inplace=True),
            MultiScaleRootPyramid(self.features[-1]),
            nn.Conv2d(self.features[-1], self.features[-1], 3, padding=1, bias=False),
            nn.BatchNorm2d(self.features[-1]),
            nn.ELU(inplace=True),
        )

        self.decoders = nn.ModuleList()
        for i in range(len(self.features) - 2, -1, -1):
            in_ch = self.features[i + 1]
            self.decoders.append(RhizoAttnDecoderBlock(in_ch, self.features[i], self.features[i], True, dropout))

        self.deep_supervision_heads = nn.ModuleList([nn.Conv2d(feat, out_channels, 1) for feat in self.features[:-1]])
        self.final_conv = nn.Conv2d(self.features[0], out_channels, 1)

    def forward(self, x: torch.Tensor, return_deep: bool = False):
        input_size = x.shape[2:]

        skips = []
        for enc in self.encoders:
            skip, x = enc(x)
            skips.append(skip)

        x = self.bottleneck(x)

        skips = skips[::-1]
        deep_outputs = []
        for i, dec in enumerate(self.decoders):
            x = dec(x, skips[i])
            if return_deep:
                ds_out = self.deep_supervision_heads[len(self.decoders) - 1 - i](x)
                ds_out = F.interpolate(ds_out, size=input_size, mode="bilinear", align_corners=False)
                deep_outputs.append(ds_out)

        out = self.final_conv(x)
        if return_deep:
            return out, deep_outputs
        return out
