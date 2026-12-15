"""Integer row packing for size-biased initialization and obstructed floorplans."""

from bisect import bisect_right

import numpy as np


def free_rows(width, height, obstacles, w, h):
    """Sweep rectangular obstructions once per macro footprint, reusing identical rows."""
    nx, ny = width - w + 1, height - h + 1
    if nx <= 0 or ny <= 0:
        return []
    if not len(obstacles):
        return [((0, nx - 1),)] * ny
    left, bottom, right, top = obstacles.T
    left = np.maximum(0, left - w + 1)
    bottom = np.maximum(0, bottom - h + 1)
    right = np.minimum(nx, right)
    top = np.minimum(ny, top)
    valid = (left < right) & (bottom < top)
    left, bottom, right, top = (a[valid] for a in (left, bottom, right, top))
    # The difference array records changes in the number of overlapping obstacles.
    levels, indices = np.unique(np.r_[0, nx, left, right], return_inverse=True)
    a, b = np.split(indices[2:], 2)
    events = np.r_[bottom, top]
    order = events.argsort()
    xs = np.r_[a, a]
    xe = np.r_[b, b]
    sign = np.repeat([1, -1], len(a))
    diff = np.zeros(len(levels), int)
    rows = []
    last = 0
    free = [(0, nx - 1)]
    for y, start, count in zip(*np.unique(events[order], return_index=True, return_counts=True)):
        rows.extend([free] * (y - last))
        last = y
        idx = order[start : start + count]
        np.add.at(diff, xs[idx], sign[idx])
        np.add.at(diff, xe[idx], -sign[idx])
        available = diff.cumsum()[:-1] == 0
        boundaries = levels[np.flatnonzero(np.diff(np.r_[False, available, False]))]
        free = list(zip(boundaries[::2].tolist(), (boundaries[1::2] - 1).tolist()))
    rows.extend([free] * (ny - last))
    return rows


def closest_site(rows, boxes, w, h, x, y, width, height, aspect, weight, band):
    """Minimize displacement, distance to the rim and intrusion into the center."""
    if not rows:
        raise ValueError("Footprint exceeds the available core")
    right, top = width - w, height - h
    depth_x, depth_y = (band or 0.0) * width - w, (band or 0.0) * height - h
    targets = [x]
    penalty = 24.0 if band is not None else 0.0
    if penalty:
        targets.extend(
            [
                x / (1 + weight),
                (x + weight * right) / (1 + weight),
                (x + penalty * depth_x) / (1 + weight + penalty),
                (x + weight * right + penalty * (right - depth_x)) / (1 + weight + penalty),
                depth_x,
                right - depth_x,
            ]
        )
    targets = list(dict.fromkeys(map(round, targets)))
    center = min(max(round(y), 0), len(rows) - 1)
    best = float("inf")
    result = None
    for offset in range(len(rows)):
        if offset > 1 and ((offset - 1) * aspect) ** 2 > best:
            break
        for v in (center - offset, center + offset) if offset else (center,):
            dy2 = (aspect * (v - y)) ** 2
            if dy2 > best or not 0 <= v < len(rows) or not rows[v]:
                continue
            blocked = sorted((l - w + 1, r - 1) for l, b, r, t in boxes if b < v + h and t > v)
            merged = []
            for l, r in blocked:
                if merged and l <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(r, merged[-1][1]))
                else:
                    merged.append((l, r))
            vertical = aspect * min(v, top - v)
            for left, limit in rows[v]:
                for target in targets:
                    u = min(max(target, left), limit)
                    idx = bisect_right(merged, (u, width)) - 1
                    if idx >= 0 and merged[idx][1] >= u:
                        a, b = merged[idx]
                        options = (a - 1, b + 1)
                    else:
                        options = (u,)
                    for pos in options:
                        if not left <= pos <= limit:
                            continue
                        horizontal = min(pos, right - pos)
                        gap = min(horizontal, vertical)
                        depth = max(0.0, min(horizontal - depth_x, vertical - aspect * depth_y))
                        cost = (pos - x) ** 2 + dy2 + weight * gap * gap + penalty * depth * depth
                        if cost < best:
                            best = cost
                            result = (pos, v)
    if result is None:
        raise ValueError("No legal slot for this macro")
    return result


def track_offsets(widths, pitch, origin):
    """Center Nangate45 macro spans between the nearest exterior metal2 tracks."""
    if not origin:
        return np.zeros_like(widths)
    # Work in 5 nm manufacturing steps. A 70 nm wire needs 70 nm clearance.
    step = 0.005
    period = round(pitch / step)
    remainder = np.rint(widths / step).astype(int) % period
    inset = remainder // 2
    # If both exterior tracks cannot fit, put the edge on a blocked track.
    fits = period - (remainder - inset) >= round((0.070 + 0.070 / 2) / step)
    return (origin - np.where(fits, inset, 0) * step) % pitch


class SiteGrid:
    """Pad each macro on both sides and reserve one horizontal site for paired timing."""

    def __init__(self, project):
        self.pitch = project.pitch
        offsets = track_offsets(project.sizes[:, 0], self.pitch[0], project.graph.macro_offset_x)
        self.low = project.low + [offsets.min(), 0.0]
        self.phase = np.zeros_like(project.sizes)
        self.phase[:, 0] = offsets - offsets.min()
        self.width, self.height = (
            np.floor((project.high - self.low) / self.pitch + 1e-8).astype(int).tolist()
        )
        boxes = (project.graph.obstacles - np.tile(self.low, 2)) / np.tile(self.pitch, 2)
        self.obstacles = np.c_[np.floor(boxes[:, :2] + 1e-8), np.ceil(boxes[:, 2:] - 1e-8)].astype(
            int
        )
        self.margin = np.ceil(project.graph.halo / self.pitch - 1e-8).astype(int)
        self.sizes = (
            np.ceil((project.sizes + self.phase) / self.pitch - 1e-8).astype(int)
            + 2 * self.margin
            + [1, 0]
        ).tolist()
        self.rows = {}

    def pack(self, target, order, weights=None, band=None):
        goals = (target - self.low - self.phase) / self.pitch - self.margin
        out = np.empty_like(goals)
        boxes = []
        for i in order:
            w, h = self.sizes[i]
            if (w, h) not in self.rows:
                self.rows[w, h] = free_rows(self.width, self.height, self.obstacles, w, h)
            x, y = closest_site(
                self.rows[w, h],
                boxes,
                w,
                h,
                *goals[i].tolist(),
                self.width,
                self.height,
                float(self.pitch[1] / self.pitch[0]),
                float(weights[i]) if weights is not None else 0.0,
                band,
            )
            out[i] = x, y
            boxes.append((x, y, x + w, y + h))
        return self.low + self.phase + (out + self.margin) * self.pitch
