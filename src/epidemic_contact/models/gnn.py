# InfectionGNN supports optional bidirectional message passing.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, ModuleList, RMSNorm
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv


class SwiGLU(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm([dim])
        self.w1 = Linear(dim, 8 * dim // 3)
        self.w2 = Linear(dim, 8 * dim // 3)
        self.w3 = Linear(8 * dim // 3, dim)

    def forward(self, x: Tensor) -> Tensor:
        x_ = self.norm(x)
        return x + self.w3(F.silu(self.w1(x_)) * self.w2(x_))


class AdjConv(nn.Module):
    def __init__(self, dim: int, conv_type: str = "gcn", dropout: float = 0.0,
                 n_heads: int = 4, edge_dim: int = 0):
        super().__init__()
        self.norm = RMSNorm([dim])
        if conv_type == "gcn":
            self.conv = GCNConv(dim, dim, add_self_loops=True)
        elif conv_type == "sage":
            self.conv = SAGEConv(dim, dim)
        elif conv_type == "gat":
            self.conv = GATv2Conv(
                dim, dim // n_heads, heads=n_heads, concat=True,
                edge_dim=edge_dim if edge_dim > 0 else None,
            )
        else:
            raise ValueError(f"Unknown conv_type {conv_type!r}. Choose 'gcn', 'sage' or 'gat'.")
        self.dropout  = dropout
        self.uses_edge = (conv_type == "gat" and edge_dim > 0)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor | None = None) -> Tensor:
        x_ = self.norm(x)
        x_ = self.conv(x_, edge_index, edge_attr=edge_attr) if self.uses_edge else self.conv(x_, edge_index)
        x  = x + x_
        if self.training and self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=True)
        return x


class InfectionGNN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
        conv_type: str = "gcn",
        dropout: float = 0.0,
        n_heads: int = 4,
        edge_dim: int = 0,
        bidir: bool = True,
    ) -> None:
        super().__init__()
        self.bidir      = bidir
        self.input_proj = Linear(in_channels, hidden_dim)
        self.convs   = ModuleList([AdjConv(hidden_dim, conv_type, dropout, n_heads, edge_dim) for _ in range(n_layers)])
        self.acts    = ModuleList([SwiGLU(hidden_dim) for _ in range(n_layers)])
        if bidir:
            self.convs_T = ModuleList([AdjConv(hidden_dim, conv_type, dropout, n_heads, edge_dim) for _ in range(n_layers)])
            self.acts_T  = ModuleList([SwiGLU(hidden_dim) for _ in range(n_layers)])
        self.head = Linear(hidden_dim * 2 if bidir else hidden_dim, 1, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor | None = None) -> Tensor:
        x = self.input_proj(x)
        if self.bidir:
            edge_T = edge_index[[1, 0]]
            for i in range(len(self.convs)):
                x  = self.acts[i](self.convs[i](x, edge_index, edge_attr))
                xp = self.acts_T[i](self.convs_T[i](x, edge_T, edge_attr))
            return self.head(torch.cat([x, xp], dim=1)).squeeze(-1)
        for i in range(len(self.convs)):
            x = self.acts[i](self.convs[i](x, edge_index, edge_attr))
        return self.head(x).squeeze(-1)

    def __repr__(self) -> str:
        return (
            f"InfectionGNN("
            f"in={self.input_proj.in_features}, "
            f"hidden={self.input_proj.out_features}, "
            f"layers={len(self.convs)}, "
            f"conv={self.convs[0].conv.__class__.__name__}, "
            f"bidir={self.bidir})"
        )
