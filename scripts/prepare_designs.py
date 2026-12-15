"""Prepare a training, validation or test split with the installed ScorePlace CLI."""

import argparse
from pathlib import Path

from scoreplace import study
from scoreplace.cli import main as scoreplace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation", *study.TEST))
    parser.add_argument("--source", required=True, type=Path, help="Parent of the raw designs")
    parser.add_argument("--output", required=True, type=Path, help="Prepared design root")
    parser.add_argument("--flow", type=Path, help="ChiPBench flow directory")
    parser.add_argument(
        "--partitions", type=Path, help="Reuse <design>/clusters.txt from a prepared split"
    )
    parser.add_argument("--openroad", default="openroad")
    parser.add_argument("--shmetis", default="shmetis")
    args = parser.parse_args(argv)
    designs = {"train": study.TRAIN, "validation": study.VALIDATION, **study.TEST}[args.split]
    benchmark = "iccad2015" if args.split == "iccad2015" else "chipbench"
    options = ["--benchmark", benchmark, "--openroad", args.openroad, "--shmetis", args.shmetis]
    if benchmark == "chipbench":
        if not args.flow:
            parser.error("Supply --flow for ChiPBench designs")
        options.extend(["--flow", str(args.flow)])
    for name in designs:
        src, dst = args.source / name, args.output / name
        command = ["prepare", "--source", str(src), "--output", str(dst), *options]
        if args.partitions:
            command.extend(["--partition", str(args.partitions / name / "clusters.txt")])
        scoreplace(command)


if __name__ == "__main__":
    main()
