"""Critical data nets and paired timing comparisons."""

import numpy as np


def critical_nets(report, net_ids):
    """Read data nets before the arrival line of each violating full setup path."""
    nets = set()
    path = set()
    reading = False
    for line in report:
        line = line.strip()
        if line.startswith("Startpoint:"):
            path.clear()
            reading = True
        elif "data arrival time" in line:
            reading = False
        elif reading and line.endswith(" (net)"):
            name = line[:-6].strip().replace("\\", "")
            if name in net_ids:
                path.add(net_ids[name])
        elif "slack (VIOLATED)" in line:
            nets.update(path)
    return tuple(sorted(nets))


def preference(a, b):
    """Signed WNS and TNS interval gaps, normalized by the full observed span."""
    if any(result is None for result in (*a, *b)):
        return 0.0, np.zeros(2)
    left, right = (np.array([m.objectives[:2] for m in group]) for group in (a, b))
    gap = np.maximum(0, right.min(0) - left.max(0)) - np.maximum(0, left.min(0) - right.max(0))
    span = np.ptp(np.vstack([left, right]), axis=0)
    votes = np.divide(gap, span, out=np.zeros(2), where=span > 0)
    w, t = votes
    return (float((w + 2 * t) / 3) if w * t >= 0 else 0.0), votes
