"""Summarize prepared circuits and the fraction of the core occupied by macros."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from scoreplace.data.graph import load_graph


def describe(path):
    graph = load_graph(path)
    core = graph.core[1] - graph.core[0]
    sizes = graph.macro_sizes * (graph.die[1] - graph.die[0]).numpy() / 2
    area = sizes.prod(axis=1).sum()
    return {
        "design": graph.design,
        "macros": len(graph.movable),
        "clusters": len(graph.x) - len(graph.movable) - int(graph.ports.sum()),
        "ports": int(graph.ports.sum()),
        "nets": len(graph.net_names),
        "core_width_um": round(float(core[0]), 3),
        "core_height_um": round(float(core[1]), 3),
        "macro_area_pct": round(float(100 * area / np.prod(core)), 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", type=Path, metavar="graph.npz")
    args = parser.parse_args(argv)
    writer = None
    for path in args.graphs:
        row = describe(path)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
