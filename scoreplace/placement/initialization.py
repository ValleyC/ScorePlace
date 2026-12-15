"""Connectivity-aware sampling with a size-dependent boundary preference."""

import numpy as np

from ..data.layout import lower_left


def pack(p, target, order, weights):
    area = (p.sizes + 2 * p.graph.halo).prod(1).sum() / np.prod(p.high - p.low)
    band = float((1 - np.sqrt(max(0, 1 - area))) / 2)
    site = p.grid.pack(lower_left(p.graph, target), order, weights, band)
    return 2 * (site + p.sizes / 2 - p.origin) / p.span - 1


def prior(p, seed, A):
    """Sample large macros near the rim and allow smaller ones to fill the interior."""
    rng = np.random.default_rng(seed)
    sizes = p.sizes
    n = len(sizes)
    order = np.lexsort((rng.random(n), -sizes.prod(1)))
    q = np.empty((n, 2))

    area = sizes.prod(1)
    rank = (area[:, None] >= area).mean(1)
    force = 32 * np.clip((rank - 0.56) / 0.19, 0, 1) ** 2
    done = np.zeros(n, bool)
    for i in order:
        # Random edge points. Favor sides with the shorter footprint along the edge.
        h, w = sizes[i, 1], sizes[i, 0]
        sides = rng.random(4) < w / (w + h)
        d = rng.uniform(0.003, 0.024, 4)
        options = rng.uniform(0, 1, (4, 2))
        options[np.arange(4), sides.astype(int)] = np.where(rng.random(4) < 0.5, d, 1 - d)
        # Smaller macros can occupy the interior when their connections favor it.
        interior = rng.random(4) > np.clip((rank[i] - 0.35) / 0.40, 0, 1)
        options[interior] = rng.random((int(interior.sum()), 2))
        opts = p.low + sizes[i] / 2 + options * (p.high - p.low - sizes[i])
        value = rng.uniform(0, 0.34, 4)
        if done.any():
            delta = (opts[:, None, :] - q[None, done, :]) / p.span
            value += abs(delta).sum(-1) @ A[i, done]
            gap = abs(opts[:, None, :] - q[None, done, :]) - (sizes[i] + sizes[done]) / 2
            value += 0.50 * np.sum((gap < 2 * p.pitch.max()).all(-1), axis=1)
        q[i] = opts[value.argmin()]
        done[i] = True
    return pack(p, 2 * (q - p.origin) / p.span - 1, order, force)
