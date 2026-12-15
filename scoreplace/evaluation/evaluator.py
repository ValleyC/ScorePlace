"""Budgeted physical evaluations with separate draw and dispatch order."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import EVALUATION
from ..data.context import Context
from ..data.layout import write_layout
from ..diffusion.sampling import sample
from ..training.acquisition import maximin
from ..training.proposals import RoutingFeatures
from .controls import PROCEDURAL, control_sample
from .metrics import Record
from .selection import select_candidate


@dataclass
class Proposal:
    index: int
    seed: int | None
    source: str
    centers: np.ndarray
    features: np.ndarray


class Circuit(Context):
    def __init__(self, graph, evaluator, output, device):
        super().__init__(graph, device)
        self.evaluate = evaluator
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.features = RoutingFeatures(graph)
        self.generated = self.dispatched = self.routed = self.rejected = 0
        self.first_status = None
        self.start_level = 0.35
        self.align_macros = False

    def log(self, **row):
        if row["index"] == 1:
            self.first_status = row["status"]
        with (self.output / "attempts.jsonl").open("a", encoding="utf-8") as out:
            print(json.dumps(row, allow_nan=False), file=out)

    def propose(self, model, seed, source, initial, *, records=(), weights=None):
        self.generated += 1
        try:
            if source == "fixed":
                if initial is None or not np.isfinite(initial).all():
                    raise ValueError("Expected finite macro coordinates")
                legal = centers = initial
            elif source in PROCEDURAL:
                legal, centers = control_sample(self, seed, source, records, weights)
            else:
                legal, centers = sample(model, self, seed, initial, start_level=self.start_level)
            if self.align_macros:
                centers = self.project.align_tracks(centers)
                if source == "fixed":
                    legal = centers
        except ValueError as error:
            self.rejected += 1
            self.log(
                index=self.generated,
                seed=seed,
                source=source,
                status="infeasible",
                error=str(error),
            )
            return None
        return Proposal(self.generated, seed, source, centers, self.features(legal)[:3])

    def route(self, proposals, workers, policy):
        """Route exactly the layouts that passed spacing, in acquisition order."""

        def run(p):
            try:
                return self.evaluate(p.centers, self.output / f"candidate-{p.index:05}")
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                return str(exc)

        records = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for p, result in zip(proposals, pool.map(run, proposals)):
                self.dispatched += 1
                row = {
                    "index": p.index,
                    "seed": p.seed,
                    "source": p.source,
                    "policy": policy,
                    "call": self.dispatched,
                    "features": p.features.tolist(),
                }
                if isinstance(result, str):
                    self.log(**row, status="failed", error=result)
                    continue
                self.routed += 1
                row.update(
                    stage="post_route",
                    demand=result.demand,
                    capacity=result.capacity,
                    congestion=result.congestion,
                )
                self.log(
                    **row,
                    status="routed",
                    wns_ns=result.wns,
                    tns_ns=result.tns,
                    wirelength_um=result.wirelength,
                )
                records.append(Record(p.centers, p.features, result, p.index, self.dispatched))
        return records

    def counts(self):
        return {
            "generated": self.generated,
            "infeasible": self.rejected,
            "calls": self.dispatched,
            "failed_calls": self.dispatched - self.routed,
            "routed": self.routed,
        }


def evaluate(
    model,
    circuit,
    *,
    initial=None,
    fixed=False,
    align_macros=False,
    seed=EVALUATION["draw_seed"],
    candidates=EVALUATION["candidates"],
    budget=EVALUATION["budget"],
    workers=2,
    benchmark="chipbench",
    start_level=EVALUATION["start_level"],
    ablation=None,
    weights=None,
):
    """Rank screened draws, then select a single placement by post-route metrics."""
    if model is not None:
        model.eval()
    circuit.projection = ablation != "no-projection"
    if align_macros and benchmark != "chipbench":
        raise ValueError("Macro track alignment is available only for ChiPBench")
    circuit.align_macros = align_macros
    circuit.start_level = start_level
    mode = "direct" if initial is None else "refine"
    if fixed:
        mode = "fixed"
    source = ablation if ablation in PROCEDURAL else mode
    records = []
    proposals = []
    draws = [None] if fixed else range(seed, seed + candidates)
    for s in draws:
        p = circuit.propose(model, s, source, initial, records=records, weights=weights)
        if p is not None and source == "archive-search":
            records.extend(circuit.route([p], 1, "archive_search"))
            if circuit.dispatched >= budget:
                break
        elif p is not None:
            proposals.append(p)

    indices = []
    if proposals:
        proxy = np.stack([p.features for p in proposals])
        indices = maximin(proxy, min(budget, len(proposals)))
    for i, p in enumerate(proposals):
        if i not in indices:
            circuit.log(index=p.index, seed=p.seed, source=p.source, status="unselected")
    policy = "fixed" if fixed else "pareto_maximin"
    records.extend(circuit.route([proposals[i] for i in indices], workers, policy))
    chosen = select_candidate(records)
    first = next((r for r in records if r.attempt == 1), None)
    if chosen is not None:
        write_layout(circuit.output / "selected.csv", circuit.graph, chosen.centers)

    def describe(record):
        if record is None:
            return None
        return {
            "index": record.attempt,
            "call": record.call,
            "seed": None if fixed else seed + record.attempt - 1,
            **record.measurement.metrics(benchmark),
        }

    iccad = benchmark == "iccad2015"
    summary = dict(
        **circuit.counts(),
        mode=mode,
        align_macros=align_macros,
        ablation=ablation,
        benchmark=benchmark,
        stage="post_route",
        units={
            "wns": "1e3 ps" if iccad else "ns",
            "tns": "1e6 ps" if iccad else "ns",
            "rwl": "1e6 um",
            "congestion": "demand/capacity",
        },
        first_seed=None if fixed else seed,
        first_status=circuit.first_status,
        first=describe(first),
        selected=describe(chosen),
    )
    with (circuit.output / "summary.json").open("w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
    return summary
