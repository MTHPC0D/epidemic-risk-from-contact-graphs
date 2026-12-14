# Combine a GCN and GRU for temporal prediction.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class TemporalGCN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int = 1):
        super().__init__()
        self.gcn    = GCNConv(in_channels, hidden_channels)
        self.gru    = nn.GRUCell(hidden_channels, hidden_channels)
        self.linear = nn.Linear(hidden_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z      = F.relu(self.gcn(x, edge_index, edge_weight=edge_weight))
        h_next = self.gru(z, h)
        out    = self.linear(h_next)
        return out, h_next
