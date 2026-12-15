"""Row-grid legalization against fixed obstacles and other macros."""

import numpy as np

from ..data.graph import macro_sizes
from ..data.layout import lower_left
from .grid import SiteGrid
from .initialization import prior
from .spacing import check, finish


def nearest_site(target, high, pitch, boxes, size):
    """Find a nearby free lower-left point, relative to the core origin.

    For each axis the closest solution is at the target or against a box edge.
    On a site grid, round outward from each edge. Scan x by distance and test
    intervals in y without materializing a die-sized occupancy array.
    """
    tol = 1e-7
    left, bottom = (boxes[:, :2] - size + tol).T
    right, top = (boxes[:, 2:] - tol).T
    high = np.floor((high + tol) / pitch) * pitch
    base = (np.round(target / pitch) * pitch).clip(0, high)
    xs = np.r_[base[0], np.floor(left / pitch[0]) * pitch[0], np.ceil(right / pitch[0]) * pitch[0]]
    ys = np.r_[base[1], np.floor(bottom / pitch[1]) * pitch[1], np.ceil(top / pitch[1]) * pitch[1]]
    xs = np.unique(xs.clip(0, high[0]))
    ys = np.unique(ys.clip(0, high[1]))
    best, cost = None, np.inf
    for x in xs[np.argsort(abs(xs - target[0]), kind="stable")]:
        dx = (x - target[0]) ** 2
        if dx >= cost:
            break
        active = (left < x) & (x < right)
        changes = np.zeros(len(ys) + 1, dtype=int)
        np.add.at(changes, ys.searchsorted(bottom[active], "right"), 1)
        np.add.at(changes, ys.searchsorted(top[active]), -1)
        free = ys[changes.cumsum()[:-1] == 0]
        if free.size:
            y = free[np.argmin(abs(free - target[1]))]
            distance = dx + (y - target[1]) ** 2
            if distance < cost:
                best, cost = (x, y), distance
    return best


class Projector:
    """Place larger macros first. Fixed boxes include gaps in the row grid."""

    def __init__(self, graph):
        self.graph = graph
        self.low, self.high = graph.core
        self.pitch = graph.pitch
        if np.any(self.pitch <= 0):
            raise ValueError("Site and row pitches must be positive")
        self.origin, die_high = graph.die.numpy()
        self.span = die_high - self.origin
        self.sizes = macro_sizes(graph) * self.span / 2
        self.order = np.argsort(-self.sizes.prod(1), kind="stable")

        self.grid = SiteGrid(self)
        self.obstructed = bool(len(graph.obstacles)) or graph.design.startswith("superblue")

    def __call__(self, desired):
        """Legalize a denoised sample, reserving at least one row on each side."""
        if not np.isfinite(desired).all():
            raise ValueError("Nonfinite coordinates")
        if self.obstructed:
            site = self.grid.pack(lower_left(self.graph, desired), self.order)
            return 2 * (site + self.sizes / 2 - self.origin) / self.span - 1
        return legal(self, desired)

    def shift(self, centers):
        shifted = centers + np.array([2 * self.pitch[0] / self.span[0], 0.0])
        check(self, shifted)
        return shifted

    def align_tracks(self, centers):
        """Snap only x to the nearest macro grid, with no new halo or repacking."""
        if not self.graph.macro_offset_x:
            raise ValueError("Track alignment requires the Nangate45 metal2 grid")
        check(self, centers, halo=0.0)
        xy = lower_left(self.graph, centers)
        x, y = xy.T
        step = self.pitch[0]
        origin = self.grid.low[0] + self.grid.phase[:, 0]
        tol = 1e-7
        # At a half-site tie, prefer the right site. Processing right to left
        # leaves the most room for the remaining macros in each horizontal strip.
        order = np.argsort(-x, kind="stable")
        boxes = np.empty((len(self.graph.obstacles) + len(x), 4))
        boxes[: len(self.graph.obstacles)] = self.graph.obstacles
        for j, i in enumerate(order, start=len(self.graph.obstacles)):
            w, h = self.sizes[i]
            right = origin[i] + np.floor((x[i] - origin[i] + step / 2 + tol) / step) * step
            occupied = boxes[:j]
            strip = occupied[(occupied[:, 1] < y[i] + h - tol) & (occupied[:, 3] > y[i] + tol)]
            for pos in (right, right - step):
                if abs(pos - x[i]) > step / 2 + tol:
                    continue
                if pos < self.low[0] - tol or pos + w > self.high[0] + tol:
                    continue
                if ((strip[:, 0] < pos + w - tol) & (strip[:, 2] > pos + tol)).any():
                    continue
                boxes[j] = [pos, y[i], pos + w, y[i] + h]
                break
            else:
                raise ValueError(f"No legal half-site alignment for {self.graph.names[i]}")
        result = np.array(centers, dtype=float, copy=True)
        delta = boxes[len(self.graph.obstacles) :, 0] - x[order]
        result[order, 0] += 2 * np.where(abs(delta) < tol, 0.0, delta) / self.span[0]
        return result

    def start(self, seed, links):
        raw = prior(self, seed, links)
        x = finish(self, raw)
        self.shift(x)
        return x


def legal(p, desired):
    low, high = p.grid.low, p.high
    grid = p.pitch
    halo = np.ceil(grid.max() / grid) * grid
    sizes = p.sizes + 2 * halo
    xy = lower_left(p.graph, desired) - low - halo - p.grid.phase
    fixed = p.graph.obstacles
    occupied = np.empty((len(fixed) + len(sizes), 4))
    occupied[: len(fixed)] = fixed - np.tile(low, 2)
    for j, i in enumerate(p.order, start=len(fixed)):
        phase = p.grid.phase[i]
        limit = high - low - sizes[i] - phase
        if (limit < 0).any():
            raise ValueError("no packing")
        pos = np.clip(np.rint(xy[i] / grid), 0, np.floor((limit + 1e-7) / grid)) * grid
        boxes = occupied[:j] - np.tile(phase, 2)
        if ((boxes[:, :2] < pos + sizes[i] - 1e-7) & (boxes[:, 2:] > pos + 1e-7)).all(1).any():
            pos = nearest_site(xy[i], limit, grid, boxes, sizes[i])
            if pos is None:
                raise ValueError("no free site")
        xy[i] = pos + phase
        occupied[j] = np.r_[xy[i], xy[i] + sizes[i]]
    return 2 * (xy + low + halo + p.sizes / 2 - p.origin) / p.span - 1
