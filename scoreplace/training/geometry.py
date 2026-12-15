"""Self-generated macro displacements scored with temporary cluster locations."""

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter

from ..data.context import data_edges
from ..data.layout import lower_left
from ..placement.spacing import finish
from .proposals import anchor


class Geometry:
    """Solve a smooth density field over clusters without changing graph anchors."""

    def __init__(self, ctx, B=16):
        self.ctx = ctx
        g = ctx.graph
        p = ctx.project
        self.B = B
        self.w = p.high - p.low
        self.m = g.movable.numpy()
        self.cell = np.where((~g.ports & g.fixed).numpy())[0]
        self.area = g.x[self.cell, :2].numpy().prod(1) * np.prod(p.span / 2) / self.w.prod()
        self.P = g.anchor.numpy().astype(float)
        A = ctx.adjacency.tocsr()
        transition = A.multiply(1 / np.maximum(A.sum(1).A, 1e-12)).tocsr()
        self.pull = transition[self.cell]
        self.macro = transition[self.m]
        # Harmonic start with a small regularizer for disconnected components.
        self.solve = np.linalg.inv(
            np.eye(len(self.cell)) * 1.005 - self.pull[:, self.cell].toarray()
        )
        lam = 2 - 2 * np.cos(np.arange(B) * np.pi / B)
        self.ev = lam[:, None] + lam[None, :]
        self.ev[0, 0] = 1.0
        u, v, _, mask = data_edges(g)
        # Use unique endpoint-net pairs, retaining physical macro pin offsets.
        ids = g.nets.numpy()[mask]
        edge = np.stack([u, v], 1).reshape(-1)
        pins = g.edge_attr.numpy()[mask].reshape(-1, 2)
        nid = np.repeat(ids, 2)
        key = np.rec.fromarrays([nid, edge, pins[:, 0], pins[:, 1]])
        _, idx = np.unique(key, return_index=True)
        self.nodes = edge[idx]
        self.pin = pins[idx]
        self.first = (
            np.r_[0, np.flatnonzero(np.diff(nid[idx])) + 1] if len(idx) else np.empty(0, dtype=int)
        )
        self.ticks = np.linspace(0, 1, B + 1)

    def available(self, xy):
        p = self.ctx.project
        low = (lower_left(p.graph, xy) - p.low) / self.w
        high = low + p.sizes / self.w
        delta = np.minimum(high[:, :, None], self.ticks[None, None, 1:]) - np.maximum(
            low[:, :, None], self.ticks[None, None, :-1]
        )
        dx, dy = delta.clip(0).transpose(1, 0, 2)
        return np.maximum(0.0, 1 - (dx.T @ dy) * self.B**2)

    def density(self, xy):
        B = self.B
        v = np.clip(xy * B - 0.5, 0, B - 1.00001)
        i = v.astype(int)
        x, y = (v - i).T
        idx = (i[:, 0] * B + i[:, 1])[:, None] + np.array([0, 1, B, B + 1])
        weights = np.stack([(1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y], 1)
        fill = np.bincount(
            idx.ravel(), (weights * self.area[:, None] * B**2).ravel(), minlength=B**2
        )
        return fill.reshape(B, B), idx, weights

    def solve_cells(self, x, room):
        p = self.ctx.project
        B = self.B
        P = self.P.copy()
        P[self.m] = x
        if not self.area.sum():
            return P, 0.0
        P[self.cell] = self.solve @ (self.pull @ P)
        target = room * (self.area.sum() / max(room.mean(), 1e-12))
        for k in range(19):
            xy = ((P[self.cell] + 1) * p.span / 2 + p.origin - p.low) / self.w
            fill, ids, weight = self.density(xy)
            if k == 18:
                break
            charge = gaussian_filter(fill - target, 0.65)
            phi = idctn(dctn(charge, norm="ortho") / self.ev, norm="ortho")
            field = -np.stack(np.gradient(phi), 2).reshape(-1, 2)
            drift = (field[ids] * weight[:, :, None]).sum(1)
            drift = drift / (0.5 + np.linalg.norm(drift, axis=1, keepdims=True))
            step = 0.15 * (self.pull @ P - P[self.cell]) + 1.9 * drift / B
            P[self.cell] = np.clip(P[self.cell] + step, -0.965, 0.965)
        cap = room * max(0.6, 1.05 * self.area.sum() / max(room.mean(), 1e-12))
        over = np.maximum(gaussian_filter(fill - cap, 0.8), 0.0).mean() / self.area.sum()
        return P, over

    def cost(self, x):
        p = self.ctx.project
        B = self.B
        room = self.available(x)
        P, over = self.solve_cells(x, room)
        pts = (P[self.nodes] + self.pin + 1) * p.span / 2
        lo = np.minimum.reduceat(pts, self.first, axis=0)
        hi = np.maximum.reduceat(pts, self.first, axis=0)
        hp = (hi - lo).sum(1)
        # Spread the net length uniformly over all bins touched by its box.
        a, b = np.clip(((lo + p.origin - p.low) * B / self.w).astype(int), 0, B - 1).T
        c, d = np.clip(((hi + p.origin - p.low) * B / self.w).astype(int), 0, B - 1).T + 1
        wt = hp / ((c - a) * (d - b))
        idx = np.concatenate([a * (B + 1) + b, c * (B + 1) + d, a * (B + 1) + d, c * (B + 1) + b])
        delta = np.bincount(idx, np.r_[wt, wt, -wt, -wt], minlength=(B + 1) ** 2).reshape(
            B + 1, B + 1
        )
        demand = delta.cumsum(0).cumsum(1)[:-1, :-1] / (0.65 + 0.35 * room)
        k = int(np.ceil(B * B / 10))
        tail = np.partition(demand.ravel(), -k)[-k:].mean()
        return np.array([hp.sum(), tail, over]), P

    def target(self, seed):
        """Two groups of eight trials. Each group starts from the current best."""
        rng = np.random.default_rng(seed)
        ctx, p = self.ctx, self.ctx.project
        base = anchor(ctx, seed)
        baseline, points = self.cost(base)
        best, value = base, 0.0
        modes = ("edge", "gravity", "spread", "exchange", "slide", "cell", "cell", "mixed")
        for wave in range(2):
            parent, locations = best, points
            for mode in modes:
                if mode == "cell":
                    delta = self.macro @ locations - parent
                    delta[np.diff(self.macro.indptr) == 0] = 0.0
                    raw = parent + delta * rng.uniform(0.12, 0.42) * rng.uniform(
                        0.2, 1, (len(base), 1)
                    )
                else:
                    raw = alternative(p, ctx.links, parent, rng, mode)
                if wave and mode != "exchange":
                    raw = parent + (raw - parent) * rng.uniform(0.25, 0.85)
                try:
                    candidate = finish(p, p(raw))
                except ValueError:
                    continue
                costs, estimates = self.cost(candidate)
                gain = (baseline - costs) / np.maximum(baseline, 1e-12)
                score = gain @ [0.5, 0.3, 0.2]
                if score > value:
                    best, value, points = candidate, score, estimates
        return base, best


def alternative(p, A, x, rng, mode):
    ctr = p.origin + (x + 1) * p.span / 2
    lo = ctr - p.low - p.sizes / 2
    hi = p.high - ctr - p.sizes / 2
    axis = np.minimum(lo, hi).argmin(1)
    outward = np.zeros_like(x)
    outward[np.arange(len(x)), axis] = np.where((lo - hi)[np.arange(len(x)), axis] > 0, 1.0, -1.0)
    tangent = 1 - np.abs(outward)
    net = A @ x - x * A.sum(1, keepdims=True)
    sel = rng.choice(len(x), max(1, int(len(x) * rng.uniform(0.20, 0.75))), replace=False)
    y = x.copy()
    if mode == "edge":
        change = tangent * net * rng.uniform(0.15, 0.80)
    elif mode == "slide":
        change = tangent * rng.normal(0, 0.19, x.shape) + outward * rng.uniform(0.015, 0.08)
    elif mode == "gravity":
        change = net * rng.uniform(0.14, 0.55)
    elif mode == "spread":
        change = outward * rng.uniform(0.03, 0.18) + tangent * net * rng.uniform(0.08, 0.35)
    elif mode == "exchange" and len(x) > 1:
        i = sel[0]
        similarity = np.abs(np.log(p.sizes / p.sizes[i])).sum(1)
        similarity[i] = np.inf
        near = np.linalg.norm(x - x[i], axis=1)
        j = (similarity + 0.35 * near + rng.random(len(x)) * 0.40).argmin()
        y[[i, j]] = x[[j, i]]
        return y
    else:
        change = net * rng.uniform(-0.5, 0.5, size=(len(x), 1)) + rng.normal(0, 0.045, x.shape)
    y[sel] += change[sel]
    return y
