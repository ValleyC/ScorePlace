"""Channel spacing by rectangle separation with a constrained axis-choice fallback."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..data.layout import lower_left


def push(c, wh, core, halo, iters=350):
    """Overlapping grown rectangles are pushed apart along the axis of least penetration."""
    c = c.copy()
    big = wh + 2 * halo
    lo = core[:2] + big / 2
    hi = core[2:] - big / 2
    if (lo > hi + 1e-9).any():
        return None
    c = np.clip(c, lo, hi)
    for _ in range(iters):
        pen = (big[:, None, :] + big[None, :, :]) / 2 - np.abs(c[:, None, :] - c[None, :, :])
        bad = (pen[..., 0] > 1e-6) & (pen[..., 1] > 1e-6)
        np.fill_diagonal(bad, False)
        ii, jj = np.nonzero(np.triu(bad, 1))
        if len(ii) == 0:
            return c
        for i, j in zip(ii, jj):
            p = (big[i] + big[j]) / 2 - np.abs(c[i] - c[j])
            if p[0] > 1e-6 and p[1] > 1e-6:
                k = 0 if p[0] <= p[1] else 1
                s = 1.0 if c[i, k] >= c[j, k] else -1.0
                c[i, k] += s * (p[k] / 2 + 1e-4)
                c[j, k] -= s * (p[k] / 2 + 1e-4)
        c = np.clip(c, lo, hi)
    return None


def solve(x, w, core, h, band, quantum):
    """Choose the separation axis for nearby pairs and minimize total displacement."""
    n = len(w)
    p = n * 2
    b = 2 * h
    lo, hi = core
    lower = np.ceil((lo + h - x) / quantum - 1e-7).ravel()
    upper = np.floor((hi - h - w - x) / quantum + 1e-7).ravel()
    row = []
    col = []
    val = []
    ub = []

    def add(a, r):
        for k, v in a:
            row.append(len(ub))
            col.append(k)
            val.append(v)
        ub.append(r)

    for k in range(p):
        add([(k, 1), (p + k, -1)], 0)
        add([(k, -1), (p + k, -1)], 0)
    nv = 0
    for i, j in zip(*np.triu_indices(n, 1)):
        gaps = np.maximum(x[i] - x[j] - w[j], x[j] - x[i] - w[i])
        axis = np.argmax(gaps)
        flexible = min(gaps) > -band and max(gaps) < b + band
        for k in [0, 1] if flexible else [axis]:
            l, r = (i, j) if x[i, k] + w[i, k] / 2 <= x[j, k] + w[j, k] / 2 else (j, i)
            limit = np.floor((x[r, k] - x[l, k] - w[l, k] - b) / quantum[k] + 1.0e-7)
            left = 2 * l + k
            right = 2 * r + k
            t = [(left, 1), (right, -1)]
            if flexible:
                M = max(0, upper[left] - lower[right] - limit)
                t.append((2 * p + nv, -M if k == 0 else M))
                if k == 1:
                    limit += M
            add(t, limit)
        nv += int(flexible)
    A = coo_matrix((val, (row, col)), shape=(len(ub), 2 * p + nv)).tocsc()
    bounds = Bounds(np.r_[lower, np.zeros(p + nv)], np.r_[upper, np.full(p, np.inf), np.ones(nv)])
    objective = np.r_[np.zeros(p), np.tile(quantum, n), np.zeros(nv)]
    res = milp(
        objective,
        integrality=np.r_[np.zeros(2 * p), np.ones(nv)],
        bounds=bounds,
        constraints=LinearConstraint(A, -np.inf, np.asarray(ub)),
        # Bound the search by work so machine load does not pick the incumbent.
        options={"node_limit": 512, "mip_rel_gap": 0.001},
    )
    if res.x is None:
        return None
    y = x + np.rint(res.x[:p]).reshape(n, 2) * quantum
    i, j = np.triu_indices(n, 1)
    if np.any((np.maximum(y[i], y[j]) - np.minimum(y[i] + w[i], y[j] + w[j]) < b - 1.0e-6).all(1)):
        return None
    if np.any(y < lo + h - 1e-6) or np.any(y + w > hi - h + 1e-6):
        return None
    return y


def check(p, centers, *, halo=None):
    """Check per-side clearance to neighbors, fixed geometry and the core."""
    x = lower_left(p.graph, centers)
    w = p.sizes
    h = p.graph.halo if halo is None else halo
    i, j = np.triu_indices(len(w), 1)
    gap = np.maximum(x[i] - x[j] - w[j], x[j] - x[i] - w[i])
    if (gap.max(1) < 2 * h - 1e-6).any() or np.minimum(x - p.low, p.high - x - w).min() < h - 1e-6:
        raise ValueError("Insufficient channel or boundary clearance")
    fixed = p.graph.obstacles
    if len(fixed):
        for a, b in zip(x - h, x + w + h):
            if ((fixed[:, :2] < b - 1e-6) & (fixed[:, 2:] > a + 1e-6)).all(1).any():
                raise ValueError("Fixed obstacle in halo")


def finish(p, centers):
    """Apply the same channel rule to training targets and inference results."""
    if not p.obstructed:
        w = p.sizes
        x = lower_left(p.graph, centers)
        h = p.graph.halo
        core = np.stack([p.low, p.high - [p.pitch[0], 0.0]])
        # On Nangate45 a horizontal step spans 14 sites and a vertical step one row.
        quantum = np.array([round(p.pitch[0] * max(1, round(2.66 / p.pitch[0])), 10), p.pitch[1]])
        goal = push(x + w / 2, w, core.ravel(), h + quantum / 2)
        if goal is not None:
            y = x + np.rint((goal - w / 2 - x) / quantum) * quantum
        else:
            for band in (20, 60, 120):
                y = solve(x, w, core, h, band, quantum)
                if y is not None:
                    break
            else:
                raise ValueError("No spacing solution")
        centers = 2 * (y + w / 2 - p.origin) / p.span - 1
    check(p, centers)
    return centers
