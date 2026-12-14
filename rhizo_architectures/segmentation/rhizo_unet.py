"""
RhizoUNet: Modified U-Net for Root Segmentation
===============================================

Lightweight encoder-decoder optimized for thin, tubular plant root masks:
1. 4x reduced channel widths: [16, 32, 64, 128, 256]
2. ELU activations to prevent dying ReLU gradients on sparse foreground masks
3. Average pooling (2x2) to preserve 1-2 px lateral roots without noise spikes
4. Additive residual skip connections (ResUNet style)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double 3x3 convolution block with BatchNorm, ELU, and Dropout2d."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class EncoderBlock(nn.Module):
    """Encoder block: ConvBlock followed by 2x2 average pooling."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels, dropout)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor):
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled


class DecoderBlock(nn.Module):
    """Decoder block with transposed upsampling and additive residual skip connection."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.skip_adapt = (
            nn.Conv2d(skip_channels, out_channels, kernel_size=1)
            if skip_channels != out_channels
            else nn.Identity()
        )
        self.conv = ConvBlock(out_channels, out_channels, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        if diff_h != 0 or diff_w != 0:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = x + self.skip_adapt(skip)
        return self.conv(x)


class RhizoUNet(nn.Module):
    """Modified lightweight U-Net tailored for root segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features=None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [16, 32, 64, 128, 256]

        self.features = list(features)

        self.encoders = nn.ModuleList()
        prev_channels = in_channels
        for feat in self.features[:-1]:
            self.encoders.append(EncoderBlock(prev_channels, feat, dropout))
            prev_channels = feat

        self.bottleneck = ConvBlock(self.features[-2], self.features[-1], dropout)

        self.decoders = nn.ModuleList()
        for i in range(len(self.features) - 2, -1, -1):
            in_ch = self.features[i + 1]
            skip_ch = self.features[i]
            out_ch = self.features[i]
            self.decoders.append(DecoderBlock(in_ch, skip_ch, out_ch, dropout))

        self.final_conv = nn.Conv2d(self.features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skip_connections.append(skip)

        x = self.bottleneck(x)

        for skip, decoder in zip(reversed(skip_connections), self.decoders):
            x = decoder(x, skip)

        return self.final_conv(x)

    def get_confidence(self, x: torch.Tensor):
        """
        Return probability map and per-image foreground-calibrated confidence.

        Computes confidence from decision certainty ``|2p - 1|`` weighted toward
        uncertain/foreground pixels rather than averaging sparse root probabilities
        over >98% background pixels.
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        eps = 1e-6
        # Certainty per pixel: 1 at 0 or 1, 0 at p = 0.5
        certainty = torch.abs(2.0 * probs - 1.0)
        # Weight candidate root region (p > 0.1) more heavily when present
        active = (probs > 0.1).float()
        active_count = active.sum(dim=[1, 2, 3])
        global_conf = certainty.mean(dim=[1, 2, 3])
        fg_conf = (certainty * active).sum(dim=[1, 2, 3]) / (active_count + eps)
        confidence = torch.where(active_count > 0, fg_conf, global_conf)
        return probs, confidence


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
