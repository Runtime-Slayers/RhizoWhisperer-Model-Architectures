"""
rhizo_architectures: Neural Architectures & Losses for RHIZO-NET
================================================================

Architecture-defining repository for RHIZO-NET root phenotyping:
- Segmentation: RhizoUNet, RhizoAttentionNet, DualStreamRootNet, RhizoHybridTransformer
- Graph Encoding: RootGNNEncoder, RhizoGraphFormer (with LPE & edge attention)
- Multi-Modal Fusion: RhizoFusionNet, CrossModalAttention
- Losses: BCEDiceLoss, DiceLoss, FocalLoss, clDiceLoss, PIET-Loss, TopologyAwareLoss
"""

import inspect
from .configs import (
    RhizoUNetConfig,
    RhizoAttentionNetConfig,
    DualStreamRootNetConfig,
    RhizoHybridTransformerConfig,
    RhizoGraphFormerConfig,
    RhizoFusionNetConfig,
)
from .segmentation import (
    RhizoUNet,
    RhizoAttentionNet,
    DualStreamRootNet,
    RhizoHybridTransformer,
    count_parameters,
)
from .graph import RootGNNEncoder, RhizoGraphFormer, compute_laplacian_pe
from .fusion import CrossModalAttention, RhizoFusionNet
from .losses import (
    DiceLoss,
    BCEDiceLoss,
    FocalLoss,
    clDiceLoss,
    PhysicsInformedEdaphicTransportLoss,
    TopologyAwareLoss,
    soft_skeletonize,
)

MODEL_REGISTRY = {
    "rhizo_unet": RhizoUNet,
    "rhizo_attention_net": RhizoAttentionNet,
    "dual_stream_root_net": DualStreamRootNet,
    "rhizo_hybrid_transformer": RhizoHybridTransformer,
    "rhizo_graph_former": RhizoGraphFormer,
    "root_gnn_encoder": RootGNNEncoder,
    "rhizo_fusion_net": RhizoFusionNet,
}


def create_model(model_name: str, **kwargs):
    """Instantiate a registered architecture filtering only accepted kwargs."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}")
    cls = MODEL_REGISTRY[model_name]
    sig = inspect.signature(cls.__init__)
    accepted = set(sig.parameters.keys()) - {"self"}
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(**filtered)


__all__ = [
    "MODEL_REGISTRY",
    "create_model",
    "count_parameters",
    "RhizoUNetConfig",
    "RhizoAttentionNetConfig",
    "DualStreamRootNetConfig",
    "RhizoHybridTransformerConfig",
    "RhizoGraphFormerConfig",
    "RhizoFusionNetConfig",
    "RhizoUNet",
    "RhizoAttentionNet",
    "DualStreamRootNet",
    "RhizoHybridTransformer",
    "RootGNNEncoder",
    "RhizoGraphFormer",
    "compute_laplacian_pe",
    "CrossModalAttention",
    "RhizoFusionNet",
    "DiceLoss",
    "BCEDiceLoss",
    "FocalLoss",
    "clDiceLoss",
    "PhysicsInformedEdaphicTransportLoss",
    "TopologyAwareLoss",
    "soft_skeletonize",
]
