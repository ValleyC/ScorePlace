"""Stream flat LEF cells, DEF rows, terminals and nets."""

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Master:
    size: tuple[float, float]
    macro: bool
    outputs: set[str]
    offsets: dict


def library(lefs):
    masters = {}
    for lef in lefs:
        text = lef.read_text()
        for name, body in re.findall(
            r"^MACRO\s+(\S+)\s+(.*?)^END\s+\1\s*$", text, re.MULTILINE | re.DOTALL
        ):
            size = tuple(map(float, re.search(r"\bSIZE\s+([\d.]+)\s+BY\s+([\d.]+)", body).groups()))
            macro = bool(re.search(r"\bCLASS\s+BLOCK\b", body))
            outputs = set()
            offsets = {}
            for pin, part in re.findall(
                r"^\s*PIN\s+(\S+)\s+(.*?)^\s*END\s+\1\s*$", body, re.MULTILINE | re.DOTALL
            ):
                if re.search(r"DIRECTION\s+OUTPUT", part):
                    outputs.add(pin)
                if macro:
                    rects = re.findall(
                        r"\bRECT\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", part
                    )
                    if rects:
                        boxes = np.asarray(rects, float).reshape(-1, 2, 2)
                        areas = np.prod(boxes[:, 1] - boxes[:, 0], axis=1)
                        centers = boxes.mean(1)
                        center = (
                            np.average(centers, axis=0, weights=areas)
                            if areas.sum()
                            else centers.mean(0)
                        )
                        offsets[pin] = center - np.array(size) / 2
            masters[name] = Master(size, macro, outputs, offsets)
    return masters


def records(path, section):
    """Stream DEF statements, including multi-line nets, without holding a second netlist."""
    with path.open() as stream:
        for line in stream:
            if line.lstrip().startswith(section + " "):
                count = int(line.split()[1])
                break
        else:
            raise ValueError(f"Missing {section} in {path}")
        parts = []
        for line in stream:
            if line.strip() == "END " + section:
                break
            if line.lstrip().startswith("#"):
                continue
            parts.append(line)
            if ";" in line:
                yield "".join(parts).strip().removesuffix(";").strip()
                count -= 1
                parts.clear()
        if count:
            raise ValueError(f"Incomplete {section} section in {path}")


def floorplan(path):
    rows = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "UNITS":
                unit = int(fields[3])
            elif fields[0] == "DIEAREA":
                die = np.asarray(re.findall(r"-?\d+", line), float).reshape(2, 2)
            elif fields[0] == "ROW":
                x, y, width, step = map(int, (fields[3], fields[4], fields[7], fields[11]))
                rows[y].append((x, x + width * step))
            elif fields[0] == "COMPONENTS":
                break
    if len(rows) < 2:
        raise ValueError("Expected a multi-row floorplan")
    height = int(np.gcd.reduce(np.diff(sorted(rows))))
    left = min(min(row)[0] for row in rows.values())
    right = max(max(row)[1] for row in rows.values())
    core = np.array([[left, min(rows)], [right, max(rows) + height]])
    gaps = []
    for y in range(min(rows), max(rows) + height, height):
        start = left
        for lo, hi in sorted(rows[y]):
            if start < lo:
                gaps.append((start, y, lo, y + height))
            start = max(start, hi)
        if start < right:
            gaps.append((start, y, right, y + height))
    return (
        unit,
        die / unit,
        core / unit,
        np.array([step, height]) / unit,
        np.array(gaps, float).reshape(-1, 4) / unit,
    )


def macro_grid_offset(path, core, pitch):
    """Horizontal phase of the Nangate45 metal2 tracks relative to the row origin."""
    if not np.allclose(pitch, (0.19, 1.4)) or not path.is_file():
        return 0.0
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if fields[:3] == ["UNITS", "DISTANCE", "MICRONS"]:
                unit = int(fields[3])
            elif fields[:2] == ["TRACKS", "X"] and "metal2" in fields:
                step = int(fields[6])
                if step == round(pitch[0] * unit):
                    return (int(fields[2]) - round(core[0, 0] * unit)) % step / unit
            elif fields[:1] == ["COMPONENTS"]:
                break
    return 0.0


def location(record):
    point = re.search(r"\+\s*(?:PLACED|FIXED|COVER)\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*\)", record)
    if not point:
        raise ValueError(f"Missing location for {record.split()[1]}")
    return np.array(point.groups(), float)


def nets(path, ids):
    for line in records(path, "NETS"):
        name = line.split(None, 2)[1]
        if "UNCONNECTED" in name:
            continue
        pins = [
            (ids[pin if inst == "PIN" else inst], pin)
            for inst, pin in re.findall(r"\(\s*(\S+)\s+(\S+?)\s*\)", line.split("+", 1)[0])
        ]
        if len(pins) > 1:
            yield name, pins
