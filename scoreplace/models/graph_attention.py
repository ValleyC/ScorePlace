"""Time-modulated graph and global attention."""

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from .batch import GraphBatch


class GraphBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.convs = nn.ModuleList(
            GATv2Conv(width, width // heads, heads=heads, edge_dim=4) for _ in range(2)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.convs)
        self.modulation = nn.Linear(width, width * 2)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width)
        )

    def forward(self, h, graph, time):
        modulation = self.modulation(time)
        if isinstance(graph, GraphBatch):
            modulation = modulation[graph.owner]
        scale, shift = modulation.chunk(2, dim=-1)
        for norm, conv in zip(self.norms, self.convs):
            update = conv(norm(h), graph.edge_index, graph.edge_attr)
            h = h + torch.nn.functional.silu(update * (1 + scale) + shift)
        q = self.norm(h)
        if isinstance(graph, GraphBatch):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=graph.bf16):
                h = h + graph.attend(self.attention, q)
                return h + self.ff(h)
        q = q[None]
        h = h + self.attention(q, q, q, need_weights=False)[0][0]
        return h + self.ff(h)
