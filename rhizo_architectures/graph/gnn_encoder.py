"""
PyG 2.0 GNN Encoder for Root Topology Graphs
=============================================

Encodes root network graphs (nodes=junctions/tips, edges=segments) into fixed
graph embeddings using GATConv / GCNConv with LayerNorm stability (safe for
batch=1 / single-node graphs) and configurable global pooling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv, GCNConv, global_mean_pool, global_max_pool
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


class RootGNNEncoder(nn.Module):
    """Graph Neural Network encoder for root topological skeleton graphs."""

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 64,
        out_channels: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.2,
        gnn_type: str = "GAT",
        pool: str = "mean",
    ):
        super().__init__()
        self.gnn_type = gnn_type
        self.num_layers = num_layers
        self.out_channels = out_channels
        self.dropout = dropout
        self.pool = pool

        if not HAS_PYG:
            # Pure-PyTorch sparse message-passing fallback matching output shape
            self.fallback_layers = nn.ModuleList()
            self.fallback_norms = nn.ModuleList()
            prev = in_channels
            for i in range(num_layers):
                dim = out_channels if i == num_layers - 1 else hidden_channels
                self.fallback_layers.append(nn.Linear(prev * 2, dim))
                self.fallback_norms.append(nn.LayerNorm(dim))
                prev = dim
            return

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        prev_dim = in_channels
        for i in range(num_layers):
            is_last = i == num_layers - 1
            out_dim = out_channels if is_last else hidden_channels
            if gnn_type == "GAT":
                num_heads = 1 if (is_last or out_dim % heads != 0) else heads
                conv = GATConv(prev_dim, out_dim // num_heads, heads=num_heads, concat=True)
            else:
                conv = GCNConv(prev_dim, out_dim)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(out_dim))
            prev_dim = out_dim

    def _pool_nodes(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if HAS_PYG:
            mean_p = global_mean_pool(x, batch)
            if self.pool == "mean":
                return mean_p
            return mean_p + global_max_pool(x, batch)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        sum_p = torch.zeros(num_graphs, x.size(1), device=x.device, dtype=x.dtype)
        sum_p.scatter_add_(0, batch.unsqueeze(1).expand_as(x), x)
        counts = torch.zeros(num_graphs, 1, device=x.device, dtype=x.dtype).scatter_add_(
            0, batch.unsqueeze(1), torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)
        )
        mean_p = sum_p / torch.clamp(counts, min=1.0)
        if self.pool == "mean":
            return mean_p
        max_p = sum_p.clone().fill_(-1e9)
        max_p.scatter_reduce_(0, batch.unsqueeze(1).expand_as(x), x, reduce="amax", include_self=True)
        return mean_p + max_p

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch=None) -> torch.Tensor:
        if x.size(0) == 0:
            return torch.zeros(1, self.out_channels, device=x.device, dtype=x.dtype)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        if not HAS_PYG:
            for i, (layer, norm) in enumerate(zip(self.fallback_layers, self.fallback_norms)):
                agg = torch.zeros_like(x)
                if edge_index is not None and edge_index.numel() > 0:
                    src, dst = edge_index[0], edge_index[1]
                    agg.index_add_(0, dst, x[src])
                    deg = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
                    deg.index_add_(0, dst, torch.ones(src.size(0), 1, device=x.device, dtype=x.dtype))
                    agg = agg / torch.clamp(deg, min=1.0)
                x = layer(torch.cat([x, agg], dim=-1))
                x = norm(x)
                if i < self.num_layers - 1:
                    x = F.elu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
            return self._pool_nodes(x, batch)

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            if i < self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return self._pool_nodes(x, batch)
