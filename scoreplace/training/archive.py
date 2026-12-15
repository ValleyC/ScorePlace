"""Pareto ranking, crowding mass and critical-net feedback for replay."""

import json

import numpy as np

from ..evaluation.metrics import Record
from ..evaluation.selection import front


def crowding(values):
    """Use distinct neighbors so constant objectives and ties are order independent."""
    if len(values) <= 2:
        return np.ones(len(values))
    total = np.zeros(len(values))
    for column in values.T:
        levels, groups = np.unique(column, return_inverse=True)
        if len(levels) > 1:
            credit = np.ones(len(levels))
            credit[1:-1] = (levels[2:] - levels[:-2]) / (levels[-1] - levels[0])
            total += credit[groups]
    return total


def replay_weights(values, *, crowding_mass=True):
    """Compute archive probabilities, front ranks and diversity within each front."""
    lo, hi = np.quantile(values, [0.1, 0.9], axis=0)
    scaled = np.maximum(0.0, (values - lo) / np.maximum(hi - lo, 1e-12))
    remaining = np.arange(len(values))
    ranks = np.zeros(len(values), dtype=int)
    diversity = np.zeros(len(values))
    rank = 0
    while remaining.size:
        layer = remaining[front(scaled[remaining])]
        ranks[layer] = rank
        diversity[layer] = crowding(scaled[layer])
        remaining = np.setdiff1d(remaining, layer)
        rank += 1
    diversity /= max(diversity.max(), 1e-12)
    mass = np.exp(-ranks) * (1 + diversity if crowding_mass else 1)
    return mass / mass.sum(), ranks, diversity


class Archive:
    """Keep valid nominal measurements and the subset with mapped path feedback."""

    def __init__(self, net_count):
        self.crowding_mass = True
        self.path_feedback = True
        self.history = []
        self.records = []
        self.paths = np.zeros(net_count)
        self.weights = np.empty(0)

    def add(self, nominal):
        self.history.extend(nominal)
        fresh = [r for r in nominal if r.measurement.paths]
        if not fresh:
            return False
        self.records.extend(fresh)
        values = np.stack([r.measurement.objectives for r in self.records])
        self.weights, ranks, diversity = replay_weights(values, crowding_mass=self.crowding_mass)
        if not self.path_feedback:
            return True
        self.paths.fill(0)
        for i in np.flatnonzero(ranks == 0):
            ids = np.unique(self.records[i].measurement.paths)
            self.paths[ids] += 1 + diversity[i]
        self.paths /= self.paths.max()
        return True

    def add_proxies(self, candidates, features, round_id):
        """Keep the nondominated geometric proxy records, without physical labels."""
        pool = self.records + [
            Record(c.centers, f, None, round_id, 0, c.base) for c, f in zip(candidates, features)
        ]
        values = np.stack([r.features[1:3] for r in pool])
        ids = front(values)
        self.records = [pool[i] for i in ids]
        self.weights, _, _ = replay_weights(values[ids])

    def draw(self, rng):
        n = len(self.records)
        i = int(rng.integers(n))
        return self.records[i], n * self.weights[i]

    def save(self, folder):
        """The history indexes the physical call directories in attempts.jsonl."""

        rows = [
            {
                "call": r.call,
                "start": r.base.tolist(),
                "centers": r.centers.tolist(),
                "features": r.features.tolist(),
                "objectives": r.measurement.objectives.tolist(),
                "data_nets": list(r.measurement.paths),
            }
            for r in self.history
        ]
        replay = [{"call": r.call, "weight": w} for r, w in zip(self.records, self.weights)]
        (folder / "archive.json").write_text(json.dumps({"history": rows, "replay": replay}))
