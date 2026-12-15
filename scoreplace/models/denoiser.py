"""Time-conditioned graph denoiser."""

import math

import torch
from torch import nn

from .graph_attention import GraphBlock


class Denoiser(nn.Module):
    """Predict velocity in macro displacement space with fixed graph context."""

    def __init__(self, width=256, heads=4):
        super().__init__()
        self.register_buffer("frequencies", torch.logspace(0, 3, 16) * math.pi)
        self.time = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Linear(26, width)
        self.blocks = nn.ModuleList(GraphBlock(width, heads) for _ in range(2))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, graph, condition, noisy, t):
        xy = graph.anchor.clone()
        xy[graph.movable] = condition[:, :2]
        aux = xy.new_zeros((len(xy), 8))
        aux[graph.movable, :6] = torch.cat([noisy, condition[:, 2:]], dim=1)
        if hasattr(graph, "criticality"):
            aux[:, 6] = graph.criticality
        features = torch.cat([graph.x, aux], dim=1)
        angle = t.reshape(-1, 1) * self.frequencies
        time = self.time(torch.cat([angle.sin(), angle.cos()], dim=1))
        h = self.input(torch.cat([xy, features, graph.fixed[:, None].float()], dim=1))
        for block in self.blocks:
            h = block(h, graph, time)
        return self.output(h[graph.movable])


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Denoiser(width=checkpoint["input.weight"].shape[0])
    model.load_state_dict(checkpoint)
    return model.to(device).eval()
