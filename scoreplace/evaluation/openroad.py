"""OpenROAD feedback for training and detailed-route evaluation for inference."""

import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..config import FLOWS
from ..data.context import data_edges
from ..data.layout import lower_left, write_layout
from .metrics import Measurement, PostRoute
from .timing import critical_nets


def last(pattern, text):
    matches = re.findall(pattern, text, re.MULTILINE | re.IGNORECASE)
    if not matches:
        raise ValueError(f"Missing OpenROAD measurement: {pattern}")
    return matches[-1]


def parse_timing(log, stage):
    """Read the final setup check and convert the Liberty time unit to ns."""
    body, marker, timing = log.rpartition(f"SCOREPLACE_SETUP {stage}")
    if not marker or "SCOREPLACE_DONE" not in timing:
        raise ValueError(f"Incomplete {stage} timing report")
    magnitude, unit = last(r"^[ \t]*time\s+([\d.]+)\s*(fs|ps|ns|us|ms|s)\s*$", timing)
    scale = (
        float(magnitude)
        * {"fs": 1e-6, "ps": 1e-3, "ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9}[unit.lower()]
    )
    wns = float(last(r"^worst slack max\s+(\S+)", timing)) * scale
    tns = float(last(r"^tns max\s+(\S+)", timing)) * scale
    if not np.isfinite([wns, tns]).all():
        raise ValueError("Nonfinite timing report")
    wns, tns = min(wns, 0.0), min(tns, 0.0)
    if stage == "post_route" and re.search(
        r"(?im)^\[WARNING STA-\d+\].*\.spef\b.*(?:not found|not connected|no name map entry)",
        body,
    ):
        raise ValueError("SPEF names could not be matched to the routed design")
    return body, wns, tns, scale


def parse_report(log, *, stage):
    body, wns, tns, scale = parse_timing(log, stage)
    grt, _, routed = body.rpartition("SCOREPLACE_GRT")
    capacity, demand, overflow = map(
        int, last(r"^[ \t]*Total\s+(\d+)\s+(\d+)\s+[\d.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)\s*$", grt)
    )
    if stage == "post_route":
        layers = routed.partition("SCOREPLACE_WIRES")[2].partition("SCOREPLACE_EXTRACTION")[0]
        lengths = re.findall(r"^\s*\S+\s+([\d.eE+-]+)\s*um\s+[\d.]+%", layers, re.MULTILINE)
        if not lengths or capacity <= 0:
            raise ValueError("Missing detailed wire lengths or routing capacity")
        return PostRoute(wns, tns, sum(map(float, lengths)), demand, capacity)

    length = float(last(r"Total wirelength:\s*([\d.eE+-]+)\s*um", grt))
    endpoints = int(last(r"^SCOREPLACE_ENDPOINTS (\d+)", body))
    return Measurement(wns, tns, length, overflow, endpoints, scale)


def compress_report(path):
    """Archive a completed OpenROAD text report in the new candidate directory."""
    with path.open("rb") as src, gzip.open(str(path) + ".gz", "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    path.unlink()


def retime(design, route, output, executable="openroad", threads=8):
    """Replay setup timing on the routed cells and wires, keeping both inputs intact."""
    database = (route / "routed.odb").resolve(strict=True)
    spef = route / "routed.spef"
    if not spef.exists():
        spef = route / "routed.spef.gz"
    output.mkdir(parents=True, exist_ok=False)
    log = output / "openroad.log"
    # Reuse the prepared setup (including clocks and libraries) with the routed
    # database in place of the floorplan. Only the private SPEF copy is edited.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp).resolve()
        for name in ("setup.tcl", "design.sdc", "contest.tcl", "early.lib"):
            if (design / name).is_file():
                (root / name).symlink_to((design / name).resolve())
        (root / "floorplan.odb").symlink_to(database)
        reader = gzip.open if spef.suffix == ".gz" else open
        with reader(spef, "rb") as src, (root / "routed.spef").open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        script = str(FLOWS / "retime.tcl")
        with log.open("wb") as out:
            subprocess.run(
                [executable, "-no_init", "-threads", str(threads), "-exit", script],
                cwd=output,
                env=dict(os.environ, SCOREPLACE_DESIGN=str(root), SCOREPLACE_STAGE="post_route"),
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    text = log.read_text(errors="replace")
    _, wns, tns, _ = parse_timing(text, "post_route")
    count = int(last(r"^SCOREPLACE_ENDPOINTS (\d+)", text))
    result = dict(wns_ns=wns, tns_ns=tns, violating_endpoints=count)
    (output / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"WNS {wns:g} ns, TNS {tns:g} ns, {count} violating endpoints")


class OpenROAD:
    def __init__(
        self, design, graph, executable="openroad", threads=8, *, stage, timeout=7200, save_db=False
    ):
        self.design = Path(design).resolve()
        self.graph = graph
        self.stage = stage
        self.threads = threads
        self.save_db = save_db
        if stage == "post_grt":
            keep = data_edges(graph)[-1]
            self.net_ids = {
                graph.net_names[i].replace("\\", ""): int(i)
                for i in np.unique(graph.nets.numpy()[keep])
            }
        self.command = [
            executable,
            "-no_init",
            "-threads",
            str(threads),
            "-exit",
            str(FLOWS / "openroad.tcl"),
        ]
        self.timeout = timeout
        if not (self.design / "setup.tcl").is_file():
            raise FileNotFoundError(self.design / "setup.tcl")

    def __call__(self, centers, folder):
        folder.mkdir(parents=True, exist_ok=False)
        write_layout(folder / "macros.csv", self.graph, centers)
        with (folder / "locations.tsv").open("w", encoding="utf-8") as out:
            for name, (x, y) in zip(self.graph.names, lower_left(self.graph, centers)):
                print(name, x, y, sep="\t", file=out)
        log = folder / "openroad.log"
        with log.open("wb") as out:
            subprocess.run(
                self.command,
                cwd=folder,
                timeout=self.timeout,
                check=True,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    SCOREPLACE_DESIGN=str(self.design),
                    SCOREPLACE_STAGE=self.stage,
                    SCOREPLACE_SAVE_DB=str(int(self.save_db)),
                ),
            )
        measurement = parse_report(log.read_text(errors="replace"), stage=self.stage)
        if self.stage == "post_grt":
            paths = folder / "paths.rpt"
            if measurement.endpoint_count:
                with paths.open(errors="replace") as report:
                    measurement.paths = critical_nets(report, self.net_ids)
            if paths.exists():
                compress_report(paths)
        else:
            compress_report(folder / "routed.spef")
        return measurement
