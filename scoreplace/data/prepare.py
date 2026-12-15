"""Prepare benchmark designs for training, inference and routed evaluation."""

import shutil
import subprocess
from pathlib import Path

import numpy as np

from .graph import build_graph


def register(commands):
    cmd = commands.add_parser("prepare", help="Build a compact graph and OpenROAD floorplan")
    cmd.add_argument("--source", type=Path, required=True, help="Directory named after the design")
    cmd.add_argument("--benchmark", choices=("chipbench", "iccad2015"), required=True)
    cmd.add_argument("--flow", type=Path, help="ChiPBench flow root with designs/ and platforms/")
    cmd.add_argument("--io-def", type=Path, help="ChiPBench port geometry donor")
    cmd.add_argument("--clusters", type=int, default=256)
    cmd.add_argument(
        "--partition", type=Path, help="Reuse a previous clusters.txt in DEF vertex order"
    )
    cmd.add_argument("--shmetis", default="shmetis")
    cmd.add_argument("--openroad", default="openroad")
    cmd.add_argument("--output", type=Path, required=True, help="New design directory")


def executable(name):
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"Executable not found: {name}")
    return str(Path(found).resolve())


def prepare(args):
    src = args.source.resolve()
    out = args.output.resolve()
    contest = args.benchmark == "iccad2015"
    if not contest and not args.flow:
        raise SystemExit("ChiPBench requires --flow")
    if args.clusters < 2:
        raise SystemExit("Use at least two standard-cell clusters")
    openroad = executable(args.openroad)
    shmetis = None if args.partition else executable(args.shmetis)
    out.mkdir(parents=True)

    def run(stage, script):
        name = stage + ".tcl"
        (out / name).write_text(script)
        log = out / (stage + ".log")
        with log.open("w") as stream:
            result = subprocess.run(
                [openroad, "-no_init", "-threads", "2", "-exit", name],
                cwd=out,
                check=False,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(f"OpenROAD failed. See {log}")

    if contest:
        from . import iccad2015

        lefs = iccad2015.prepare(src, out, run)
    else:
        from . import chipbench

        lefs = chipbench.prepare(src, args.flow.resolve(), out, run, args.io_def)
    graph = build_graph(
        out / "design.def",
        lefs,
        args.clusters,
        shmetis,
        contest=contest,
        partition_file=args.partition,
    )
    np.savez_compressed(out / "graph.npz", **graph)
    print(
        f"{src.name}: {len(graph['macros'])} macros, {args.clusters} clusters, "
        f"{len(graph['net_names'])} nets. Design in {out}"
    )
