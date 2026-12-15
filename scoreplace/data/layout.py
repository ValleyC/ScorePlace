"""Convert normalized macro centers to and from physical CSV and DEF coordinates."""

import csv
import re
from pathlib import Path

import numpy as np

from .graph import macro_sizes


def lower_left(graph, centers):
    low, high = graph.die.numpy()
    return low + (np.asarray(centers) + 1 - macro_sizes(graph) / 2) * (high - low) / 2


def write_layout(path, graph, centers):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    low, high = graph.die.numpy()
    wh = macro_sizes(graph) * (high - low) / 2
    with path.open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["instance", "x_um", "y_um", "width_um", "height_um"])
        for name, pos, size in zip(graph.names, lower_left(graph, centers), wh):
            rows.writerow([name, *pos, *size])


def instance_resolver(names):
    """Keep exact names. Accept bus escaping and hierarchy aliases only when unique."""

    def key(value):
        return value.replace("\\", "").replace("/", ".")

    aliases = {}
    for name in names:
        normalized = key(name)
        aliases[normalized] = None if normalized in aliases else name

    def resolve(name):
        return name if name in names else aliases.get(key(name))

    return resolve


def def_positions(stream, names):
    """Stream a placed DEF, keeping only macro locations in micrometers."""
    resolve = instance_resolver(names)
    units = None
    for line in stream:
        unit = re.match(r"\s*UNITS\s+DISTANCE\s+MICRONS\s+(\d+)", line)
        if unit:
            units = int(unit[1])
        if re.match(r"\s*COMPONENTS\s+\d+", line):
            break
    if not units:
        raise ValueError("DEF requires UNITS DISTANCE MICRONS")
    for line in stream:
        fields = line.split(None, 2)
        if fields[:2] == ["END", "COMPONENTS"]:
            break
        if len(fields) < 2 or fields[0] != "-":
            continue
        name = resolve(fields[1])
        if name is None:
            continue
        while ";" not in line:
            continuation = next(stream, None)
            if continuation is None:
                raise ValueError(f"Incomplete DEF placement for {name}")
            line += continuation
        point = re.search(r"\+\s*(?:PLACED|FIXED|COVER)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)", line)
        if point:
            yield name, (int(point[1]) / units, int(point[2]) / units)


def read_layout(path, graph):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".def":
            rows = list(def_positions(f, set(graph.names)))
        else:
            resolve = instance_resolver(set(graph.names))
            rows = [
                (resolve(r["instance"]), (float(r["x_um"]), float(r["y_um"])))
                for r in csv.DictReader(f)
            ]
    xy = dict(rows)
    if len(xy) != len(rows) or set(xy) != set(graph.names):
        raise ValueError("Initializer must match the macro list by instance name")
    low, high = graph.die.numpy()
    positions = np.asarray([xy[name] for name in graph.names])
    centers = positions + macro_sizes(graph) * (high - low) / 4
    return 2 * (centers - low) / (high - low) - 1
