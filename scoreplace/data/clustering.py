"""Partition the connectivity hypergraph into standard-cell clusters."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .lefdef import nets


def partition(path, ids, count, executable):
    """One vertex per component or terminal. Collapse only standard cells after partitioning."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        hypergraph = Path(tmp).resolve() / "nets.hgr"
        edges = 0
        with hypergraph.open("w+") as f:
            f.write(" " * 48 + "\n")
            for _, pins in nets(path, ids):
                nodes = dict.fromkeys(str(i + 1) for i, _ in pins)
                if len(nodes) > 1:
                    f.write(" ".join(nodes) + "\n")
                    edges += 1
            if not edges:
                raise ValueError("No connected vertices to partition")
            f.seek(0)
            f.write(f"{edges} {len(ids)}")
        result = subprocess.run(
            [executable, str(hypergraph), str(count), "5"],
            cwd=tmp,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        file = Path(f"{hypergraph}.part.{count}")
        if result.returncode not in (0, 128) or not file.exists():
            raise RuntimeError(f"shmetis failed: {result.stdout[-800:]}")
        groups = np.fromfile(file, sep=" ", dtype=np.int32)
        if len(groups) != len(ids) or groups.min() < 0 or groups.max() >= count:
            raise ValueError("Incomplete partition from shmetis")
        return groups
