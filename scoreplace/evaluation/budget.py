"""Relative hypervolume over prefixes of dispatched training calls."""

import json

import numpy as np

from .selection import front


def volume(points, reference=1.1):
    """Volume of the union of boxes [point, reference] for minimization."""
    if not len(points):
        return 0.0
    if points.shape[1] == 1:
        return max(0.0, reference - points.min())
    points = points[front(points)]
    levels = np.unique(points[:, 0])
    return sum(
        (hi - lo) * volume(points[points[:, 0] <= lo, 1:], reference)
        for lo, hi in zip(levels, np.r_[levels[1:], reference])
    )


def trace(root, design, seeds, limits):
    raw = []
    for seed in seeds:
        folder = root / f"train-{seed}" / design
        calls = [
            row["call"]
            for line in (folder / "attempts.jsonl").read_text().splitlines()
            if "call" in (row := json.loads(line))
        ]
        if len(calls) < limits[-1]:
            raise ValueError(f"{folder} has only {len(calls)} physical calls")
        data = json.loads((folder / "archive.json").read_text())
        keep = {row["call"] for row in data["replay"]}
        for row in data["history"]:
            if row["call"] in keep and row["call"] <= limits[-1]:
                raw.append((seed, row["call"], row["objectives"]))
    if not raw:
        raise ValueError(f"Empty archive for {design}")
    model, call, z = map(np.asarray, zip(*raw))
    span = np.ptp(z, axis=0)
    normalized = (z - z.min(0)) / np.where(span > 0, span, 1)
    for seed in seeds:
        final = volume(normalized[model == seed])
        if not final:
            raise ValueError(f"Zero terminal hypervolume for {design}, seed {seed}")
        for limit in limits:
            subset = normalized[(model == seed) & (call <= limit)]
            hv = volume(subset)
            yield {
                "design": design,
                "seed": seed,
                "calls": limit,
                "archive_size": len(subset),
                "hv": hv,
                "relative_hv": hv / final,
            }


def saturation(root, designs, seeds, limits=(8, 16, 24, 32, 40, 48)):
    rows = [r for design in designs for r in trace(root, design, seeds, limits)]
    curve = []
    for limit in limits:
        mean = np.mean([r["relative_hv"] for r in rows if r["calls"] == limit])
        curve.append({"calls": limit, "mean_relative_hv": mean})
    return rows, curve
