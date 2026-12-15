"""Candidate features, legal starts and a bank of unattempted model draws."""

from dataclasses import dataclass

import numpy as np

from ..data.graph import macro_sizes
from ..diffusion.sampling import sample_pair_member
from ..placement.spacing import finish
from .acquisition import acquire_pair


class RoutingFeatures:
    def __init__(self, graph):
        self.sizes = macro_sizes(graph)
        self.movable = graph.movable.numpy()
        self.anchor = graph.anchor.numpy().astype(float)
        self.ends = graph.edge_index.numpy().T
        self.offsets = graph.edge_attr.numpy().reshape(-1, 2, 2)
        self.nets = graph.nets.numpy()
        self.count = len(graph.net_names)
        self.span = np.ptp(graph.die.numpy(), axis=0) / 2
        self.macro_nets = np.unique(self.nets[np.isin(self.ends, self.movable).any(axis=1)])
        self.boundaries = np.linspace(-1, 1, 17)

    def __call__(self, centers, paths=None):
        if paths is None:
            paths = np.zeros(self.count)
        xy = self.anchor.copy()
        xy[self.movable] = centers
        pins = xy[self.ends] + self.offsets
        low = np.full((len(paths), 2), np.inf)
        high = np.full_like(low, -np.inf)
        np.minimum.at(low, self.nets, pins.min(axis=1))
        np.maximum.at(high, self.nets, pins.max(axis=1))
        lengths = ((high - low) * self.span).sum(1)
        half = self.sizes / 2
        bins = self.boundaries
        lo = np.maximum(centers[:, :, None] - half[:, :, None], bins[:-1])
        hi = np.minimum(centers[:, :, None] + half[:, :, None], bins[1:])
        overlap = (hi - lo).clip(min=0) / (bins[1] - bins[0])
        density = overlap[:, 0].T @ overlap[:, 1]
        boundary = (np.abs(centers) + half > 0.9).any(axis=1).mean()
        return np.array(
            [
                paths @ lengths,
                lengths[self.macro_nets].sum(),
                density.var(),
                boundary,
                density.max(),
            ]
        )


def anchor(context, seed):
    for key in range(seed, seed + 16):
        try:
            return context.start(key)
        except ValueError:
            continue
    raise ValueError("No feasible peripheral layout")


@dataclass
class Candidate:
    start: int
    base: np.ndarray
    legal: np.ndarray
    centers: np.ndarray


class Bank:
    """Keep unused draws across rounds, grouping layouts by their shared start."""

    def __init__(self, context):
        self.context = context
        self.features = RoutingFeatures(context.graph)
        self.pool = []
        self.attempted = []

    def propose(self, model, seed, count, graph):
        context = self.context
        p = context.project
        base = anchor(context, seed)
        added = 0
        for k in range(max(64, count)):
            raw = sample_pair_member(model, context, base, seed + 30 + k, graph=graph)
            try:
                legal = p(raw)
                xy = finish(p, legal)
                p.shift(xy)
            except ValueError:
                continue
            if any(np.max(np.abs(xy - z)) < 1e-7 for z in self.attempted):
                continue
            if any(np.max(np.abs(xy - c.centers)) < 1e-7 for c in self.pool):
                continue
            self.pool.append(Candidate(seed, base, legal, xy))
            added += 1
            if added == count:
                break

    def choose(self, archive, seed, *, proxy_only=False):
        starts = np.array([c.start for c in self.pool])
        groups, counts = np.unique(starts, return_counts=True)
        eligible = np.flatnonzero(np.isin(starts, groups[counts >= 2]))
        if not len(eligible):
            raise ValueError("No two feasible candidates share a start")
        features = np.stack([self.features(self.pool[i].legal, archive.paths) for i in eligible])
        i, j, policy = acquire_pair(
            features, starts[eligible], [] if proxy_only else archive.history, seed
        )
        selected = [self.pool[eligible[k]] for k in (i, j)]
        for index in sorted([eligible[i], eligible[j]], reverse=True):
            self.pool.pop(index)
        self.attempted.extend(c.centers for c in selected)
        return selected, features[[i, j]], policy
