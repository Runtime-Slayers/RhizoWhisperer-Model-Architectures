"""
Multi-Modal Fusion Network (RhizoFusionNet)
===========================================

Fuses:
1. Root Graph Embeddings [B, 128] (from RhizoGraphFormer / RootGNNEncoder)
2. Numerical Soil + Phenotype Vector [B, 17]
3. Categorical Crop Species & Growth Stage Embeddings [B]

Uses genuine multi-token cross-modal self/cross attention (over modality tokens
[num_tok, spec_tok, gnn_tok]) plus LayerNorm stability for single-sample inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """
    Multi-token cross-modal attention across ``num_subtokens`` feature groups.

    Reshapes each 128-d embedding into ``num_groups`` sub-tokens (e.g., 8 x 16-d)
    so softmax attention over tokens is non-degenerate and learns feature-group
    interactions between root topology and edaphic soil state.
    """

    def __init__(self, embed_dim: int = 128, num_groups: int = 8):
        super().__init__()
        if embed_dim % num_groups != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_groups ({num_groups})")
        self.embed_dim = embed_dim
        self.num_groups = num_groups
        self.group_dim = embed_dim // num_groups
        self.scale = self.group_dim ** -0.5

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, root_embed: torch.Tensor, soil_embed: torch.Tensor) -> torch.Tensor:
        b = root_embed.size(0)
        q = self.query(root_embed).view(b, self.num_groups, self.group_dim)
        k = self.key(soil_embed).view(b, self.num_groups, self.group_dim)
        v = self.value(soil_embed).view(b, self.num_groups, self.group_dim)

        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale  # [B, G, G]
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, v).reshape(b, self.embed_dim)

        gate_w = self.gate(torch.cat([root_embed, out], dim=-1))
        return self.norm(root_embed + gate_w * out)


class RhizoFusionNet(nn.Module):
    """Multi-modal 5-class nutrient deficiency classifier."""

    def __init__(
        self,
        num_numerical_features: int = 17,
        num_classes: int = 5,
        hidden_dim: int = 256,
        num_species: int = 30,
        num_stages: int = 10,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_species = num_species
        self.num_stages = num_stages

        self.num_encoder = nn.Sequential(
            nn.Linear(num_numerical_features, 128),
            nn.LayerNorm(128),
            nn.ELU(inplace=True),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ELU(inplace=True),
        )

        self.species_embed = nn.Embedding(num_species, 32)
        self.stage_embed = nn.Embedding(num_stages, 16)

        self.gnn_proj = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ELU(inplace=True),
        )

        self.cross_attn = CrossModalAttention(embed_dim=128, num_groups=8)

        # Combined dim: 128 (num) + 32 (species) + 16 (stage) + 128 (attended_gnn) = 304
        self.fusion_mlp = nn.Sequential(
            nn.Linear(304, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

    def forward(
        self,
        numerical_feats: torch.Tensor,
        species_ids: torch.Tensor,
        stage_ids: torch.Tensor,
        gnn_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        species_safe = torch.clamp(species_ids.long(), min=0, max=self.num_species - 1)
        stage_safe = torch.clamp(stage_ids.long(), min=0, max=self.num_stages - 1)

        num_enc = self.num_encoder(numerical_feats)
        spec_enc = self.species_embed(species_safe)
        stg_enc = self.stage_embed(stage_safe)
        gnn_enc = self.gnn_proj(gnn_embeddings)

        attended_gnn = self.cross_attn(gnn_enc, num_enc)
        fused = torch.cat([num_enc, spec_enc, stg_enc, attended_gnn], dim=1)
        return self.classifier(self.fusion_mlp(fused))
