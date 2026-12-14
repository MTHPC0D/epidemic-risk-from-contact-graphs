# A compact binary classification GNN for the time-decayed line graph.

import torch
from torch import Tensor
from torch.nn import Linear, ModuleList

from epidemic_contact.models.gnn import AdjConv, SwiGLU


class TDLGNet(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 32,
        n_layers: int = 1,
        conv_type: str = "gcn",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_proj = Linear(in_channels, hidden_dim)
        self.convs   = ModuleList([AdjConv(hidden_dim, conv_type, dropout) for _ in range(n_layers)])
        self.convs_T = ModuleList([AdjConv(hidden_dim, conv_type, dropout) for _ in range(n_layers)])
        self.acts    = ModuleList([SwiGLU(hidden_dim) for _ in range(n_layers)])
        self.acts_T  = ModuleList([SwiGLU(hidden_dim) for _ in range(n_layers)])
        self.head    = Linear(hidden_dim * 2, 1, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x  = self.input_proj(x)
        edge_T = edge_index[[1, 0]]
        for i in range(len(self.convs)):
            x  = self.acts[i](self.convs[i](x, edge_index))
            xp = self.acts_T[i](self.convs_T[i](x, edge_T))
        return self.head(torch.cat([x, xp], dim=1)).squeeze(-1)

    def __repr__(self) -> str:
        return (
            f"TDLGNet("
            f"in={self.input_proj.in_features}, "
            f"hidden={self.input_proj.out_features}, "
            f"layers={len(self.convs)}, "
            f"conv={self.convs[0].conv.__class__.__name__})"
        )
