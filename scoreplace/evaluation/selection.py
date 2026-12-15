"""Nondominated sets and normalized post-route selection."""

import numpy as np


def front(values):
    """Indices of nondominated rows, with all objectives minimized."""
    result = []
    for i, row in enumerate(values):
        if not np.any(np.all(values <= row, axis=1) & np.any(values < row, axis=1)):
            result.append(i)
    return np.asarray(result, dtype=int)


def select_candidate(records):
    """Minimize normalized worst regret, then total regret and dispatch order."""
    if not records:
        return None
    values = np.stack([r.measurement.objectives for r in records])
    span = np.ptp(values, axis=0)
    scores = (values - values.min(0)) / np.where(span == 0, 1, span)
    chosen = min(front(values), key=lambda i: (scores[i].max(), scores[i].sum(), records[i].call))
    return records[chosen]
