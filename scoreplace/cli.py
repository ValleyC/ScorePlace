"""Command line interface for ScorePlace."""

import argparse
import os
import shutil
from pathlib import Path

import torch

from . import study
from .config import EVALUATION, STUDY, TRAINING
from .data import prepare as benchmarks
from .data.context import Context
from .data.graph import load_graph
from .data.layout import read_layout, write_layout
from .diffusion.sampling import sample
from .evaluation.controls import PROCEDURAL, path_weights
from .evaluation.evaluator import Circuit, evaluate
from .evaluation.openroad import OpenROAD, retime
from .models.denoiser import Denoiser, load_model
from .training.trainer import DEFAULT_TRAIN_BUDGET, TrainingCircuit, train


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def routing_workers(value):
    return "auto" if value == "auto" else positive(value)


def parser():
    root = argparse.ArgumentParser(prog="scoreplace", description="Timing-aware macro placement")
    commands = root.add_subparsers(dest="command", required=True)
    benchmarks.register(commands)
    study.register(commands)
    replay = commands.add_parser("retime", help="Recheck setup timing on a saved routed database")
    replay.add_argument("--design", type=Path, required=True, help="Prepared design directory")
    replay.add_argument(
        "--route", type=Path, required=True, help="Candidate with routed.odb and its SPEF"
    )
    replay.add_argument("--output", type=Path, required=True, help="New timing report directory")
    replay.add_argument("--openroad", default="openroad")
    replay.add_argument("--threads", type=positive, default=8)
    view = commands.add_parser("plot", help="Render a macro layout to SVG")
    view.add_argument("--graph", type=Path, required=True)
    view.add_argument("--layout", type=Path, required=True)
    view.add_argument("--output", type=Path, required=True)
    fit = commands.add_parser("train", help="Train a shared denoiser from routing feedback")
    fit.add_argument(
        "--ablation",
        choices=("proxy-only", "no-path", "no-crowding", "no-preference", "no-procedural"),
    )
    fit.add_argument("--data", type=Path, required=True, help="Root of the design directories")
    fit.add_argument(
        "--designs",
        nargs="+",
        default=study.TRAIN,
        help="Use the same designs for geometry and physical feedback",
    )
    fit.add_argument(
        "--pool-size",
        type=positive,
        default=TRAINING["pool_size"],
        help="Distinct model samples per pair pool",
    )
    fit.add_argument(
        "--updates",
        type=positive,
        default=TRAINING["updates"],
        help="Adam updates per round across all designs",
    )
    fit.add_argument(
        "--geometry-starts",
        type=positive,
        default=TRAINING["geometry_starts"],
        help="Legal starts per design",
    )
    fit.add_argument("--geometry-epochs", type=positive, default=TRAINING["geometry_epochs"])
    fit.add_argument("--geometry-workers", type=positive, default=1, help="CPU target generators")
    fit.add_argument("--batch-size", type=int, choices=range(3, 9), default=TRAINING["batch_size"])
    fit.add_argument(
        "--batch-mode", choices=("auto", "packed", "serial"), default="auto",
        help="Pack independent graphs into one forward pass (auto on CUDA)",
    )
    fit.add_argument(
        "--precision", choices=("fp32", "bf16"), default="fp32",
        help="Training forward precision (BF16 requires packed CUDA batches)",
    )
    fit.add_argument(
        "--workers", type=routing_workers, default="auto",
        help="Maximum simultaneous training routes (auto uses available resources)",
    )
    fit.add_argument("--path-dropout", type=float, default=TRAINING["path_dropout"])
    fit.add_argument("--learning-rate", type=float, default=TRAINING["learning_rate"])
    direct = commands.add_parser("place", help="Generate a macro placement")
    refine = commands.add_parser("refine", help="Refine a macro placement")
    test = commands.add_parser(
        "evaluate", help="Select by detailed-route timing, wire length and congestion"
    )
    test.add_argument(
        "--design", type=Path, required=True, help="Directory with graph.npz and setup.tcl"
    )
    test.add_argument("--ablation", choices=(*PROCEDURAL, "no-projection", "no-procedural"))
    test.add_argument(
        "--fixed-layout", type=Path, help="Route one DEF or CSV with the supplied macro positions"
    )
    test.add_argument(
        "--align-macros", action="store_true",
        help="Align final ChiPBench macro positions horizontally by at most half a site",
    )
    test.add_argument(
        "--save-db", action="store_true", help="Keep routed.odb for post-route timing replay"
    )
    test.add_argument(
        "--init-seed",
        type=int,
        default=STUDY["seeds"][0],
        help="Training seed for the random initializer control",
    )
    test.add_argument("--path-weights", type=Path, help="CSV of net,weight for timing-gradient")
    test.add_argument("--candidates", type=positive, default=EVALUATION["candidates"])
    test.add_argument(
        "--benchmark",
        choices=("chipbench", "iccad2015"),
        required=True,
        help="Reporting units for the supplied design and timing libraries",
    )
    for cmd in (direct, refine):
        cmd.add_argument("--graph", type=Path, required=True)
    for cmd in (refine, test):
        cmd.add_argument(
            "--start-level",
            type=float,
            default=EVALUATION["start_level"],
            help="Refinement noise level",
        )
        cmd.add_argument(
            "--initial",
            type=Path,
            required=cmd is refine,
            help="Initial placement in DEF or macro CSV",
        )
    for cmd in (direct, refine, test):
        cmd.add_argument("--weights", type=Path, required=cmd is not test)
    for cmd in (fit, test):
        cmd.add_argument(
            "--budget",
            type=positive,
            default=DEFAULT_TRAIN_BUDGET if cmd is fit else EVALUATION["budget"],
            help=(
                "Routing calls per design, four per feedback round (default: %(default)s)"
                if cmd is fit
                else "Maximum routing calls per design, including failures (default: %(default)s)"
            ),
        )
        cmd.add_argument("--openroad", default="openroad", help="Executable name or absolute path")
        cmd.add_argument("--threads", type=positive, default=8, help="Threads per OpenROAD process")
    test.add_argument("--workers", type=positive, default=2, help="Concurrent routing calls")
    for cmd in (fit, direct, refine, test):
        cmd.add_argument("--halo", type=float, help="Override per-side clearance in micrometers")
        cmd.add_argument("--device", help="PyTorch device (defaults to CUDA when available)")
        cmd.add_argument(
            "--seed", type=int, default=STUDY["seeds"][0] if cmd is fit else EVALUATION["draw_seed"]
        )
        cmd.add_argument(
            "--output",
            type=Path,
            required=True,
            help="New run directory" if cmd in (fit, test) else "Output CSV",
        )
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "study":
        return study.run(args)
    if args.command == "plot":
        from .evaluation.plot import render

        graph = load_graph(args.graph)
        return render(graph, read_layout(args.layout, graph), args.output)
    if args.command == "prepare":
        return benchmarks.prepare(args)
    if args.command == "retime":
        return retime(args.design, args.route, args.output, args.openroad, args.threads)
    if args.command != "train":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(args.command != "train")
    torch.set_num_threads(1)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    def inputs(design):
        graph = load_graph(design / "graph.npz", training=args.command == "train", halo=args.halo)
        if args.command == "train" and args.ablation == "proxy-only":
            return graph, None
        executable = shutil.which(args.openroad)
        if not executable:
            raise SystemExit(f"OpenROAD executable not found: {args.openroad}")
        stage = "post_grt" if args.command == "train" else "post_route"
        return graph, OpenROAD(
            design,
            graph,
            str(Path(executable).resolve()),
            args.threads,
            stage=stage,
            timeout=43200 if stage == "post_route" else 7200,
            save_db=args.command == "evaluate" and args.save_db,
        )

    if args.command == "train":
        if args.budget % 4 or args.pool_size < 2:
            raise SystemExit(
                "Training requires a multiple of four calls per design and a pool of at least two"
            )
        designs = [(args.data / name, inputs(args.data / name)) for name in args.designs]
        args.output.mkdir(parents=True, exist_ok=False)
        circuits = [
            TrainingCircuit(graph, evaluator, args.output / design.name, args.device)
            for design, (graph, evaluator) in designs
        ]
        train(
            circuits,
            args.output,
            seed=args.seed,
            budget=args.budget,
            workers=args.workers,
            pool_size=args.pool_size,
            updates=args.updates,
            learning_rate=args.learning_rate,
            geometry_starts=args.geometry_starts,
            geometry_epochs=args.geometry_epochs,
            geometry_workers=args.geometry_workers,
            batch_size=args.batch_size,
            batch_mode=args.batch_mode,
            precision=args.precision,
            path_dropout=args.path_dropout,
            ablation=args.ablation,
        )
        return

    fixed = args.command == "evaluate" and args.fixed_layout is not None
    if fixed and (args.weights or args.initial or args.ablation):
        raise SystemExit("Use --fixed-layout without --initial, --weights or --ablation")
    control = args.command == "evaluate" and (fixed or args.ablation in PROCEDURAL)
    if control and args.initial:
        raise SystemExit("Procedural controls use direct generation")
    if not control and not args.weights:
        raise SystemExit("Provide --weights for model evaluation")
    model = None if control else load_model(args.weights, args.device)
    if args.command == "evaluate":
        graph, evaluator = inputs(args.design)
        weights = None
        if args.ablation == "timing-gradient":
            weights = path_weights(graph, args.path_weights or args.design / "path-weights.csv")
        c = Circuit(graph, evaluator, args.output, args.device)
        if args.ablation == "no-procedural":
            if args.initial:
                raise SystemExit("The initialization control uses direct generation")
            torch.manual_seed(args.init_seed)
            c.initializer = Denoiser().to(args.device).eval().requires_grad_(False)
        layout = args.fixed_layout or args.initial
        initial = read_layout(layout, c.graph) if layout else None
        summary = evaluate(
            model,
            c,
            initial=initial,
            fixed=fixed,
            align_macros=args.align_macros,
            seed=args.seed,
            candidates=args.candidates,
            benchmark=args.benchmark,
            start_level=args.start_level,
            budget=args.budget,
            workers=args.workers,
            ablation=args.ablation,
            weights=weights,
        )
        print(f"{summary['routed']}/{summary['calls']} routed. Results in {c.output}")
        if not summary["selected"]:
            raise SystemExit("No candidate completed routing and timing analysis")
        return

    graph = load_graph(args.graph, halo=args.halo)
    initial = read_layout(args.initial, graph) if args.command == "refine" else None
    _, xy = sample(
        model,
        Context(graph, args.device),
        args.seed,
        initial=initial,
        start_level=getattr(args, "start_level", 0.35),
    )
    write_layout(args.output, graph, xy)
