"""
RhizoGraphFormer: Graph Transformer for Root Topology
======================================================

Processes extracted root skeleton graphs G = (V, E) using:
1. Laplacian Positional Encoding (LPE): smallest non-trivial eigenvectors of
   normalized graph Laplacian L_sym = I - D^{-1/2} A D^{-1/2}.
2. Edge-Featured Sparse Graph Attention: multi-head neighbor attention over
   ``edge_index`` modulated by 4-D edge features (length, Euclidean distance,
   tortuosity, orientation cosine).
3. Global mean + max pooling projected into a 128-d topological vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import global_mean_pool, global_max_pool
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


def compute_laplacian_pe(edge_index: torch.Tensor, num_nodes: int, k: int = 4, device=None, dtype=torch.float32) -> torch.Tensor:
    """
    Compute top-k smallest non-trivial eigenvectors of the normalized graph Laplacian.

    Returns tensor of shape ``[num_nodes, k]`` safely zero-padded if ``num_nodes <= 1``.
    """
    if device is None:
        device = edge_index.device if edge_index is not None else torch.device("cpu")

    if num_nodes <= 1:
        return torch.zeros((num_nodes, k), device=device, dtype=dtype)

    adj = torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)
    if edge_index is not None and edge_index.numel() > 0:
        src, dst = edge_index[0].long(), edge_index[1].long()
        valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes) & (src != dst)
        src, dst = src[valid], dst[valid]
        adj[src, dst] = 1.0
        adj[dst, src] = 1.0

    deg = adj.sum(dim=1)
    deg_inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    norm_adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    laplacian = torch.eye(num_nodes, device=device, dtype=dtype) - norm_adj

    # Eigen-decomposition of symmetric matrix (ascending eigenvalues)
    _, eigvecs = torch.linalg.eigh(laplacian)
    # Skip trivial constant eigenvector 0; take next k eigenvectors
    avail = min(k, max(num_nodes - 1, 0))
    lpe = torch.zeros((num_nodes, k), device=device, dtype=dtype)
    if avail > 0:
        lpe[:, :avail] = eigvecs[:, 1:1 + avail]
    return lpe


class RhizoGraphFormerLayer(nn.Module):
    """Edge-featured sparse multi-head graph attention layer."""

    def __init__(self, in_dim: int = 64, out_dim: int = 64, num_heads: int = 4, edge_dim: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(in_dim, out_dim)
        self.k_proj = nn.Linear(in_dim, out_dim)
        self.v_proj = nn.Linear(in_dim, out_dim)
        self.edge_proj = nn.Linear(edge_dim, num_heads)
        self.out_proj = nn.Linear(out_dim, out_dim)

        self.norm1 = nn.LayerNorm(out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor = None) -> torch.Tensor:
        num_nodes, dim = x.shape
        q = self.q_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(num_nodes, self.num_heads, self.head_dim)

        # Include self-loops so isolated nodes retain signal
        self_idx = torch.arange(num_nodes, device=x.device, dtype=torch.long)
        self_edges = torch.stack([self_idx, self_idx], dim=0)

        if edge_index is not None and edge_index.numel() > 0:
            all_edges = torch.cat([edge_index.long(), self_edges], dim=1)
            if edge_attr is not None and edge_attr.size(0) == edge_index.size(1):
                self_attr = torch.zeros((num_nodes, edge_attr.size(1)), device=x.device, dtype=x.dtype)
                all_attr = torch.cat([edge_attr, self_attr], dim=0)
            else:
                all_attr = None
        else:
            all_edges = self_edges
            all_attr = None

        src, dst = all_edges[0], all_edges[1]
        scores = (q[dst] * k[src]).sum(dim=-1) * self.scale  # [E, H]
        if all_attr is not None:
            scores = scores + self.edge_proj(all_attr)

        # Numerically stable edge-wise softmax over incoming edges per dst node
        max_scores = torch.full((num_nodes, self.num_heads), -1e9, device=x.device, dtype=x.dtype)
        max_scores.scatter_reduce_(0, dst.unsqueeze(1).expand(-1, self.num_heads), scores, reduce="amax", include_self=True)
        exp_scores = torch.exp(scores - max_scores[dst])
        sum_exp = torch.zeros((num_nodes, self.num_heads), device=x.device, dtype=x.dtype)
        sum_exp.index_add_(0, dst, exp_scores)
        attn = exp_scores / (sum_exp[dst] + 1e-8)

        msg = attn.unsqueeze(-1) * v[src]  # [E, H, D]
        out = torch.zeros((num_nodes, self.num_heads, self.head_dim), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, msg)
        out = out.reshape(num_nodes, dim)

        x = self.norm1(x + self.dropout(self.out_proj(out)))
        x = self.norm2(x + self.ffn(x))
        return x


class RhizoGraphFormer(nn.Module):
    """Graph Transformer encoding root topology + LPE into a 128-d embedding."""

    def __init__(
        self,
        in_channels: int = 8,
        hidden_dim: int = 64,
        out_channels: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        lpe_k: int = 4,
        edge_dim: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lpe_k = lpe_k
        self.hidden_dim = hidden_dim
        self.out_channels = out_channels

        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(inplace=True),
        )
        self.lpe_encoder = nn.Linear(lpe_k, hidden_dim)

        self.layers = nn.ModuleList([
            RhizoGraphFormerLayer(hidden_dim, hidden_dim, num_heads=num_heads, edge_dim=edge_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_channels),
            nn.LayerNorm(out_channels),
            nn.ELU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor = None,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        if x.size(0) == 0:
            return torch.zeros((1, self.out_channels), device=x.device, dtype=x.dtype)

        lpe = compute_laplacian_pe(edge_index, x.size(0), k=self.lpe_k, device=x.device, dtype=x.dtype)
        h = self.node_encoder(x) + self.lpe_encoder(lpe)

        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        if HAS_PYG:
            pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        else:
            num_graphs = int(batch.max().item()) + 1
            sum_p = torch.zeros((num_graphs, h.size(1)), device=h.device, dtype=h.dtype)
            sum_p.scatter_add_(0, batch.unsqueeze(1).expand_as(h), h)
            counts = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype).scatter_add_(
                0, batch.unsqueeze(1), torch.ones((h.size(0), 1), device=h.device, dtype=h.dtype)
            )
            mean_p = sum_p / torch.clamp(counts, min=1.0)
            max_p = sum_p.clone().fill_(-1e9)
            max_p.scatter_reduce_(0, batch.unsqueeze(1).expand_as(h), h, reduce="amax", include_self=True)
            pooled = torch.cat([mean_p, max_p], dim=-1)

        return self.head(pooled)
