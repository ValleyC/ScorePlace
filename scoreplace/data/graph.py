"""Construct the compact macro and cluster graph and load its network features."""

import re
from array import array
from math import log1p
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from .clustering import partition
from .lefdef import floorplan, library, location, macro_grid_offset, nets, records

# Two sizes and nine static design features precede mean and std of net criticality.
PATH_STATS = slice(11, 13)
DEFAULT_HALOS = {"isa_npu": 2.5, "ethernet": 2.5, "mor1kx": 2.5, "VeriGPU": 5.0}


def load_graph(path: Path, *, training=False, halo=None) -> Data:
    path = Path(path)
    design = path.parent.name
    with np.load(path) as data:
        dimensions = data["sizes"].astype(float)
        sizes = torch.from_numpy(dimensions).float()
        ports = torch.from_numpy(data["ports"]).bool()
        movable = torch.from_numpy(data["macros"]).long()
        edges = torch.from_numpy(data["edges"]).long()
        anchor = torch.zeros_like(sizes)
        anchor[ports] = torch.from_numpy(data["anchor"]).float()[ports]
        fixed = torch.ones(len(sizes), dtype=torch.bool)
        fixed[movable] = False
        if not len(movable) or ports[movable].any() or len(movable) != (~fixed).sum():
            raise ValueError("Expected distinct movable macro indices separate from ports")
        die = data["die"].astype(float).reshape(2, 2)
        names = data["names"].astype(str).tolist()
        if len(names) != len(movable) or len(set(names)) != len(names):
            raise ValueError("Each macro needs one unique instance name")
        ids, edge_net = np.unique(data["nets"], return_inverse=True)
        if len(edge_net) != edges.shape[1]:
            raise ValueError("Provide one net index per edge")
        if "net_names" in data:
            net_names = data["net_names"][ids].astype(str)
        elif training and ids.dtype.kind not in "US":
            raise ValueError(f"{path}: training requires net_names to map routed data nets")
        else:
            net_names = ids.astype(str)
        n, e = len(sizes), edges.shape[1]
        area = sizes.prod(dim=1)
        token = sizes.new_tensor(
            [
                log1p(n) / 10,
                log1p(e) / 12,
                (~ports).float().mean(),
                (~fixed).float().mean(),
                (area[~ports].sum() / 4).clamp(0, 10),
                *sizes.mean(dim=0),
                area.quantile(0.95),
                e / n / 16,
                0,
                0,
                area.std(unbiased=False),
                0,
            ]
        )
        pitch = data["pitch"].astype(float).reshape(2)
        core = data["core"].astype(float).reshape(2, 2)
        offset = (
            float(data["macro_offset_x"])
            if "macro_offset_x" in data
            else macro_grid_offset(path.with_name("design.def"), core, pitch)
        )
        if halo is None:
            default = (
                2 * pitch[1] if design.startswith("superblue") else DEFAULT_HALOS.get(design, 10.0)
            )
            halo = float(data.get("halo_um", default))
        if halo < 0:
            raise ValueError("The per-side halo must be nonnegative")
        return Data(
            design=design,
            halo=halo,
            x=torch.cat([sizes, token.expand(n, -1)], dim=1),
            edge_index=edges,
            edge_attr=torch.from_numpy(data["pins"]).float(),
            nets=torch.as_tensor(edge_net, dtype=torch.long),
            net_names=net_names.tolist(),
            anchor=anchor,
            ports=ports,
            movable=movable,
            fixed=fixed,
            names=names,
            macro_sizes=dimensions[movable.numpy()],
            die=torch.tensor(die),
            core=core,
            macro_offset_x=offset,
            pitch=pitch,
            obstacles=np.asarray(data.get("obstacles", []), float).reshape(-1, 4),
        )


def macro_sizes(graph):
    return graph.macro_sizes


def build_graph(path, lefs, clusters, shmetis, *, contest=False, partition_file=None):
    unit, die, core, pitch, gaps = floorplan(path)
    span = die[1] - die[0]
    scale = 2 / span
    masters = library(lefs)
    ids = {}
    cells = []
    macros = []
    names = []
    fixed = []
    filler = []
    for line in records(path, "COMPONENTS"):
        _, name, kind, *_ = line.split()
        master = masters[kind]
        index = len(cells)
        cells.append(master)
        ids[name] = index
        if master.macro and not (contest and kind.endswith("_0")):
            names.append(name)
            macros.append(index)
        elif "FIXED" in line or "COVER" in line:
            xy = location(line) / unit
            fixed.append([*xy, *(xy + master.size)])
            if master.macro:
                filler.append(index)
    if not macros:
        raise ValueError("No movable BLOCK instances in the floorplan")
    inputs = set()
    ports = []
    for line in records(path, "PINS"):
        name = line.split()[1]
        index = len(cells) + len(ports)
        ids[name] = index
        if re.search(r"DIRECTION\s+INPUT\b", line):
            inputs.add(index)
        ports.append(location(line) / unit)
    if partition_file is None:
        groups = partition(path, ids, clusters, shmetis)
    else:
        groups = np.fromfile(partition_file, sep=" ", dtype=np.int32)
        if len(groups) != len(ids) or groups.min() < 0 or groups.max() >= clusters:
            raise ValueError("Partition does not fit this design and cluster count")
    np.savetxt(path.parent / "clusters.txt", groups, fmt="%d")
    stop = clusters + len(macros)
    n = stop + len(ports)
    groups[macros] = np.arange(clusters, stop)
    groups[len(cells) :] = np.arange(stop, n)
    groups[filler] = -1
    size = np.array([c.size for c in cells]) * scale
    standard = groups[: len(cells)]
    mask = (standard >= 0) & (standard < clusters)
    area = np.bincount(standard[mask], weights=size[mask].prod(1), minlength=clusters)
    sizes = np.zeros((n, 2))
    sizes[:clusters] = np.sqrt(area[:, None])
    sizes[clusters:stop] = size[macros]
    sizes[stop:] = scale
    anchor = np.zeros((n, 2))
    anchor[stop:] = (np.asarray(ports).reshape(-1, 2) - die[0]) * scale - 1
    edges = array("i")
    pins = array("f")
    net_ids = array("i")
    net_names = []
    zero = (0.0, 0.0)
    for name, terms in nets(path, ids):
        driver = next(
            (
                k
                for k, (i, p) in enumerate(terms)
                if i in inputs or (i < len(cells) and p in cells[i].outputs)
            ),
            0,
        )

        def endpoint(i, pin, net_name=name):
            node = groups[i]
            if node < 0:
                raise ValueError(f"Physical filler connected to {net_name}")
            if clusters <= node < stop:
                return node, cells[i].offsets[pin] * scale
            return node, zero

        src, offset = endpoint(*terms.pop(driver))
        idx = len(net_names)
        for i, pin in terms:
            dst, end = endpoint(i, pin)
            if src == dst:
                continue
            if idx == len(net_names):
                net_names.append(name.replace("\\", ""))
            edges.extend((src, dst))
            pins.extend((*offset, *end))
            net_ids.append(idx)
    if not net_names:
        raise ValueError("No connections remain between nodes after clustering")
    edge = np.frombuffer(edges, np.int32).reshape(-1, 2)
    pin = np.frombuffer(pins, np.float32).reshape(-1, 4)
    obstacles = np.vstack([gaps, np.asarray(fixed).reshape(-1, 4)])
    return {
        "die": die,
        "core": core,
        "pitch": pitch,
        "macro_offset_x": 0.0 if contest else macro_grid_offset(path, core, pitch),
        "obstacles": obstacles,
        "sizes": sizes,
        "ports": np.arange(n) >= stop,
        "anchor": anchor,
        "macros": np.arange(clusters, stop),
        "names": np.array(names),
        "edges": np.vstack([edge, edge[:, ::-1]]).T,
        "pins": np.vstack([pin, pin[:, [2, 3, 0, 1]]]),
        "nets": np.tile(np.frombuffer(net_ids, np.int32), 2),
        "net_names": np.array(net_names),
    }
