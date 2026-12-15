"""Batch execution and statistics for independent training seeds."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from itertools import product
from pathlib import Path

from .config import EVALUATION, STUDY

TRAIN = tuple(STUDY["train"])
VALIDATION = tuple(STUDY["validation"])
TEST = {key: tuple(names) for key, names in STUDY["test"].items()}
METRICS = ("wns", "tns", "rwl", "congestion")


def register(commands):
    cmd = commands.add_parser("study", help="Run independent seeds or summarize all planned runs")
    cmd.add_argument("stage", choices=("train", "evaluate", "report", "budget"))
    cmd.add_argument("--root", required=True, type=Path, help="Model and result directory")
    cmd.add_argument("--data", type=Path, help="Root of prepared designs")
    cmd.add_argument("--seeds", type=int, nargs="+", default=STUDY["seeds"])
    cmd.add_argument("--designs", nargs="+", help="Override the design list for this stage")
    cmd.add_argument("--benchmark", choices=tuple(TEST), default="chipbench")
    cmd.add_argument(
        "--modes", nargs="+", choices=("direct", "refine"), default=["direct", "refine"]
    )
    cmd.add_argument(
        "--initial-name", default="dreamplace.def", help="Filename in each design for refinement"
    )
    cmd.add_argument("--draw-seed", type=int, default=EVALUATION["draw_seed"])
    cmd.add_argument(
        "--options",
        nargs=argparse.REMAINDER,
        help="Arguments passed to train or evaluate; put last",
    )


def design_list(args):
    if args.designs:
        return args.designs
    return TRAIN if args.stage == "train" else TEST[args.benchmark]


def destination(args, design, mode, seed):
    return args.root / args.benchmark / design / mode / str(seed)


def jobs(args):
    base = [sys.executable, "-m", "scoreplace"]
    from .evaluation.controls import PROCEDURAL

    extra = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra.add_argument("--ablation")
    variant = extra.parse_known_args(args.options or [])[0].ablation
    for seed in args.seeds:
        train = args.root / f"train-{seed}"
        if args.stage == "train":
            yield (
                train,
                [
                    *base,
                    "train",
                    "--data",
                    args.data,
                    "--designs",
                    *design_list(args),
                    "--seed",
                    seed,
                    "--output",
                    train,
                ],
            )
            continue
        for design, mode in product(design_list(args), args.modes):
            path = destination(args, design, mode, seed)
            circuit = args.data / design
            call = [
                *base,
                "evaluate",
                "--design",
                circuit,
                "--benchmark",
                args.benchmark,
                "--weights",
                train / "model.pt",
                "--seed",
                seed if variant in PROCEDURAL else args.draw_seed,
                "--init-seed",
                seed,
                "--output",
                path,
            ]
            if mode == "refine":
                call.extend(["--initial", circuit / args.initial_name])
            yield path, call


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    """Keep the requested denominator even for absent runs and failed first draws."""
    detail = []
    aggregate = []
    for design, mode in product(design_list(args), args.modes):
        runs = []
        for seed in args.seeds:
            path = destination(args, design, mode, seed)
            file = path / "summary.json"
            if file.exists():
                row = json.loads(file.read_text())
                if row["benchmark"] != args.benchmark or row["mode"] != mode:
                    raise ValueError(f"Unexpected benchmark or mode in {file}")
            else:
                row = {}
            runs.append(row)
        for draw in ("first", "selected"):
            values = []
            group = {"benchmark": args.benchmark, "design": design, "mode": mode, "draw": draw}
            counts = {
                "planned": len(runs),
                "missing": 0,
                "unselected": 0,
                "failed": 0,
                "successful": 0,
            }
            for seed, row in zip(args.seeds, runs):
                data = row.get(draw)
                if data:
                    values.append(data)
                    state = "successful"
                elif draw == "first" and row.get("first_status") == "unselected":
                    state = "unselected"
                else:
                    state = "failed" if row else "missing"
                counts[state] += 1
                detail.append(
                    {
                        **group,
                        "model_seed": seed,
                        "status": state,
                        "first_status": row.get("first_status"),
                        "draw_seed": row.get("first_seed")
                        if draw == "first"
                        else (data or {}).get("seed"),
                        **{
                            k: row.get(k)
                            for k in ("generated", "infeasible", "calls", "failed_calls", "routed")
                        },
                        **{k: (data or {}).get(k) for k in METRICS},
                    }
                )
            result = {**group, **counts}
            for key in ("generated", "infeasible", "calls", "failed_calls", "routed"):
                result[key] = sum(r.get(key, 0) for r in runs)
            for key in METRICS:
                xs = [v[key] for v in values]
                result[key + "_mean"] = statistics.mean(xs) if xs else None
                result[key + "_sd"] = statistics.stdev(xs) if len(xs) > 1 else None
            aggregate.append(result)
    folder = args.root / args.benchmark
    folder.mkdir(parents=True, exist_ok=True)
    csv_file(folder / "per_seed.csv", detail)
    csv_file(folder / "summary.csv", aggregate)
    print(f"Statistics written to {folder}")
    return aggregate


def run(args):
    if len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("Use distinct training seeds")
    if args.stage == "budget":
        from .evaluation.budget import saturation

        rows, curve = saturation(args.root, args.designs or ["ethernet", "mor1kx"], args.seeds)
        csv_file(args.root / "hypervolume.csv", rows)
        csv_file(args.root / "budget.csv", curve)
        calls = next(row["calls"] for row in curve if row["mean_relative_hv"] >= 0.9)
        print(f"First mean relative hypervolume of at least 90% at {calls} calls")
        return
    if args.stage == "report":
        report(args)
        return
    if not args.data:
        raise SystemExit("Supply --data for training or evaluation")
    options = args.options or []
    reserved = {
        "--seed",
        "--init-seed",
        "--output",
        "--data",
        "--designs",
        "--initial",
        "--design",
        "--weights",
        "--benchmark",
    }
    if any(k.split("=")[0] in reserved for k in options):
        raise SystemExit("Use study arguments for designs, seeds, paths and modes")
    failures = []
    plan = list(jobs(args))
    for folder, _ in plan:
        if folder.exists():
            raise FileExistsError(folder)
    for folder, command in plan:
        print(f"Running {folder}", flush=True)
        result = subprocess.run([*map(str, command), *options], check=False)
        if result.returncode:
            failures.append(str(folder))
    if args.stage == "evaluate":
        report(args)
    if failures:
        raise SystemExit("Failed runs:\n" + "\n".join(failures))
