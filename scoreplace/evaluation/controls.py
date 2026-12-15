"""Evaluation controls that operate on legal procedural starts."""

import csv

import numpy as np
import torch

from ..placement.spacing import finish
from .selection import select_candidate

PROCEDURAL = ("procedural", "archive-search", "hpwl-gradient", "timing-gradient")


def path_weights(graph, path):
    """Read static net weights for the path-weighted HPWL control."""
    ids = {name: i for i, name in enumerate(graph.net_names)}
    weights = np.zeros(len(ids))
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["net"].replace("\\", "")
            if name in ids:
                weights[ids[name]] = float(row["weight"])
    if not np.isfinite(weights).all() or weights.min() < 0 or weights.max() <= 0:
        raise ValueError("Expected nonnegative weights with at least one positive mapped net")
    return weights / weights.max()


def descent(ctx, base, weights=None, steps=20):
    """Projected Adam on macro-incident net bounding boxes, with fixed cluster anchors."""
    graph = ctx.graph
    edges = graph.edge_index.t()
    pins = graph.edge_attr.reshape(-1, 2, 2)
    ids = graph.nets[:, None].expand(-1, 2).reshape(-1, 1).expand(-1, 2)
    limits = 1 - graph.x[graph.movable, :2] / 2
    xy = torch.tensor(base, dtype=graph.anchor.dtype, requires_grad=True)
    span = (graph.die[1] - graph.die[0]).float() / 2
    mass = torch.ones(len(graph.net_names))
    if weights is not None:
        mass += torch.as_tensor(weights, dtype=mass.dtype)
    optimizer = torch.optim.Adam([xy], lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        centers = graph.anchor.clone()
        centers[graph.movable] = xy
        pts = (centers[edges] + pins).reshape(-1, 2)
        zero = pts.new_zeros(len(mass), 2)
        low = zero.scatter_reduce(0, ids, pts, reduce="amin", include_self=False)
        high = zero.scatter_reduce(0, ids, pts, reduce="amax", include_self=False)
        (mass @ ((high - low) @ span)).backward()
        optimizer.step()
        with torch.no_grad():
            xy.clamp_(-limits, limits)
    return xy.detach().numpy()


def control_sample(ctx, seed, variant, records, weights):
    base = ctx.start(seed)
    if variant == "archive-search" and records:
        best = select_candidate(records).centers
        # Each new draw replaces a subset of the incumbent macros with a fresh proposal.
        use_new = np.random.default_rng(seed).random((len(base), 1)) < 0.25
        base = np.where(use_new, base, best)
    elif variant in ("hpwl-gradient", "timing-gradient"):
        base = descent(ctx, base, weights)
    legal = ctx.project(base)
    return legal, finish(ctx.project, legal)
