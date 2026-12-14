"""Typed configuration dataclasses and registry for RHIZO-NET neural architectures."""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class RhizoUNetConfig:
    """Configuration for RhizoUNet."""

    in_channels: int = 3
    out_channels: int = 1
    features: List[int] = field(default_factory=lambda: [16, 32, 64, 128, 256])
    dropout: float = 0.1


@dataclass(frozen=True)
class RhizoAttentionNetConfig:
    """Configuration for RhizoAttentionNet (OTAM + MSRFP + RASE)."""

    in_channels: int = 3
    out_channels: int = 1
    features: List[int] = field(default_factory=lambda: [24, 48, 96, 192, 384])
    num_orientations: int = 4
    kernel_length: int = 11
    dropout: float = 0.1


@dataclass(frozen=True)
class DualStreamRootNetConfig:
    """Configuration for DualStreamRootNet (Spatial + Frangi Hessian)."""

    in_channels: int = 3
    out_channels: int = 1
    features: List[int] = field(default_factory=lambda: [24, 48, 96, 192, 384])
    num_scales: int = 3
    dropout: float = 0.1


@dataclass(frozen=True)
class RhizoHybridTransformerConfig:
    """Configuration for RhizoHybridTransformer (79,749-param edge profile)."""

    in_channels: int = 3
    out_channels: int = 1
    embed_dim: int = 48
    num_heads: int = 4
    depth: int = 2
    window_size: int = 8
    num_queries: int = 4


@dataclass(frozen=True)
class RhizoGraphFormerConfig:
    """Configuration for RhizoGraphFormer (LPE + Edge-Featured Attention)."""

    in_channels: int = 8
    hidden_dim: int = 64
    out_channels: int = 128
    num_layers: int = 3
    num_heads: int = 4
    lpe_k: int = 4
    edge_dim: int = 4
    dropout: float = 0.1


@dataclass(frozen=True)
class RhizoFusionNetConfig:
    """Configuration for RhizoFusionNet multi-modal deficiency classifier."""

    num_numerical_features: int = 17
    num_classes: int = 5
    hidden_dim: int = 256
    num_species: int = 30
    num_stages: int = 10
    dropout: float = 0.3
