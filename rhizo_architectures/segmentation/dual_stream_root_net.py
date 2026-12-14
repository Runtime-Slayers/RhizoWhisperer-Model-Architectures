"""
DualStreamRootNet: Dual-Path Architecture for Root Segmentation
================================================================

Processes root imagery through two complementary encoder streams:
1. Spatial Stream: Adaptive contrast enhancement + RGB convolutional features.
2. Tubularity Stream: Differentiable multi-scale Frangi Hessian vesselness
   at sigma = 1.0, 2.0, 4.0 px with magnitude-ordered eigenvalues (|l1| <= |l2|).
Fused per-level via memory-safe bidirectional Cross-Stream Attention Fusion (CSAF).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveContrastModule(nn.Module):
    """Differentiable local contrast enhancement inspired by CLAHE."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.contrast = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1),
            nn.ELU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=4),
            nn.ELU(inplace=True),
            nn.Conv2d(16, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.local_mean = nn.AvgPool2d(kernel_size=31, stride=1, padding=15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_contrast = x - self.local_mean(x)
        enhancement = self.contrast(x)
        return x + local_contrast * enhancement


def _gaussian_kernel_2d(sigma: float, kernel_size: int) -> torch.Tensor:
    """Create a normalized 2D Gaussian smoothing kernel."""
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / (kernel.sum() + 1e-8)


class HessianTubularityExtractor(nn.Module):
    """
    Differentiable multi-scale Frangi Hessian tubularity extractor.

    Computes 2D Hessian eigenvalues sorted by magnitude (|lambda_small| <= |lambda_large|)
    across spatial scales sigma in {1.0, 2.0, 4.0} px so both bright-on-dark
    and dark-on-bright roots produce strong vesselness responses.
    """

    def __init__(self, in_channels: int = 3, scales=(1.0, 2.0, 4.0)):
        super().__init__()
        self.scales_sigma = tuple(scales)
        self.num_scales = len(self.scales_sigma)

        self.to_gray = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.to_gray.weight.fill_(1.0 / in_channels)

        self.scales = nn.ModuleList()
        for sigma in self.scales_sigma:
            kernel_size = int(6 * sigma + 1) | 1
            blur = nn.Conv2d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
            with torch.no_grad():
                blur.weight.copy_(_gaussian_kernel_2d(sigma, kernel_size).view(1, 1, kernel_size, kernel_size))
            self.scales.append(nn.Sequential(blur, nn.BatchNorm2d(1)))

        self.dxx = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.dyy = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.dxy = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)

        with torch.no_grad():
            self.dxx.weight.copy_(torch.tensor([[[[0, 0, 0], [1, -2, 1], [0, 0, 0]]]], dtype=torch.float32))
            self.dyy.weight.copy_(torch.tensor([[[[0, 1, 0], [0, -2, 0], [0, 1, 0]]]], dtype=torch.float32))
            self.dxy.weight.copy_(torch.tensor([[[[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]]]], dtype=torch.float32))

        self.combine = nn.Sequential(
            nn.Conv2d(self.num_scales, 8, kernel_size=1),
            nn.ELU(inplace=True),
            nn.Conv2d(8, in_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = self.to_gray(x)
        tubularity_maps = []

        for sigma, scale_conv in zip(self.scales_sigma, self.scales):
            smoothed = scale_conv(gray)
            scale_norm = sigma ** 2
            ixx = self.dxx(smoothed) * scale_norm
            iyy = self.dyy(smoothed) * scale_norm
            ixy = self.dxy(smoothed) * scale_norm

            trace = ixx + iyy
            det = ixx * iyy - ixy * ixy
            discriminant = torch.clamp(trace * trace - 4.0 * det, min=1e-8)
            sqrt_disc = torch.sqrt(discriminant)

            eig_a = 0.5 * (trace + sqrt_disc)
            eig_b = 0.5 * (trace - sqrt_disc)

            # Sort by magnitude: |lambda1| <= |lambda2|
            swap = torch.abs(eig_a) > torch.abs(eig_b)
            lambda_small = torch.where(swap, eig_b, eig_a)
            lambda_large = torch.where(swap, eig_a, eig_b)

            rb_sq = (lambda_small / (torch.abs(lambda_large) + 1e-6)) ** 2
            tubularity = torch.abs(lambda_large) * torch.exp(-0.5 * rb_sq)
            tubularity_maps.append(tubularity)

        return self.combine(torch.cat(tubularity_maps, dim=1))


class CrossStreamAttentionFusion(nn.Module):
    """
    Memory-safe bidirectional cross-stream channel-spatial fusion (O(C^2 + HW)
    instead of O(HW^2)).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.s2t_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.t2s_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, spatial: torch.Tensor, tubular: torch.Tensor) -> torch.Tensor:
        joint = torch.cat([spatial, tubular], dim=1)
        w_t = self.s2t_channel(joint)
        w_s = self.t2s_channel(joint)
        s2t_out = tubular * w_t
        t2s_out = spatial * w_s

        alpha = self.gate(torch.cat([s2t_out, t2s_out], dim=1))
        fused = alpha * (spatial + s2t_out) + (1.0 - alpha) * (tubular + t2s_out)
        return self.norm(fused)


class DualStreamEncoder(nn.Module):
    """Single-stream encoder block with AvgPool downsampling."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )
        self.pool = nn.AvgPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        feat = self.conv(x)
        return feat, self.pool(feat)


class _DecoderStage(nn.Module):
    """Explicit upsample + skip addition + double-conv stage for clean ONNX export."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.skip_adapt = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        if diff_h != 0 or diff_w != 0:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = x + self.skip_adapt(skip)
        return self.conv(x)


class DualStreamRootNet(nn.Module):
    """Dual-stream spatial + Frangi Hessian vesselness segmentation network."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features=None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [24, 48, 96, 192, 384]
        self.features = list(features)

        self.contrast_enhance = AdaptiveContrastModule(in_channels)
        self.tubularity_extract = HessianTubularityExtractor(in_channels)

        self.spatial_encoders = nn.ModuleList()
        self.tubular_encoders = nn.ModuleList()
        prev = in_channels
        for feat in self.features[:-1]:
            self.spatial_encoders.append(DualStreamEncoder(prev, feat, dropout))
            self.tubular_encoders.append(DualStreamEncoder(prev, feat, dropout))
            prev = feat

        self.cross_fusions = nn.ModuleList([CrossStreamAttentionFusion(feat) for feat in self.features[:-1]])

        self.bottleneck = nn.Sequential(
            nn.Conv2d(self.features[-2], self.features[-1], 3, padding=1, bias=False),
            nn.BatchNorm2d(self.features[-1]),
            nn.ELU(inplace=True),
            nn.Conv2d(self.features[-1], self.features[-1], 3, padding=1, bias=False),
            nn.BatchNorm2d(self.features[-1]),
            nn.ELU(inplace=True),
        )

        self.decoders = nn.ModuleList()
        for i in range(len(self.features) - 2, -1, -1):
            self.decoders.append(_DecoderStage(self.features[i + 1], self.features[i]))

        self.seg_head = nn.Conv2d(self.features[0], out_channels, kernel_size=1)
        self.centerline_head = nn.Conv2d(self.features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, return_centerline: bool = False):
        s_x = self.contrast_enhance(x)
        t_x = self.tubularity_extract(x)

        fused_skips = []
        for s_enc, t_enc, fusion in zip(self.spatial_encoders, self.tubular_encoders, self.cross_fusions):
            s_feat, s_x = s_enc(s_x)
            t_feat, t_x = t_enc(t_x)
            fused_skips.append(fusion(s_feat, t_feat))

        x = self.bottleneck(s_x + t_x)

        for skip, decoder in zip(reversed(fused_skips), self.decoders):
            x = decoder(x, skip)

        seg = self.seg_head(x)
        if return_centerline:
            return seg, self.centerline_head(x)
        return seg
