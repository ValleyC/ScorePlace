"""Geometry pretraining followed by rounds of routed feedback and score learning."""

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from ..config import STUDY, TRAINING
from ..data.context import Context
from ..diffusion.objectives import archive_loss, geometry_loss
from ..evaluation.metrics import Record
from ..evaluation.scheduler import RoutingPool
from ..evaluation.timing import preference
from ..models.denoiser import Denoiser
from .archive import Archive
from .batching import feedback_batch, geometry_batch, training_mode
from .geometry import Geometry
from .preference import pair_loss
from .proposals import Bank

DEFAULT_TRAIN_BUDGET = 4 * TRAINING["rounds"]


class TrainingCircuit(Context):
    def __init__(self, graph, evaluator, output, device):
        super().__init__(graph, device)
        self.evaluate = evaluator
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.bank = Bank(self)
        self.archive = Archive(len(graph.net_names))
        self.conditioned = self.network
        self.calls = 0
        self.stalled = 0

    def log(self, **row):
        with (self.output / "attempts.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)

    def dispatch(self, pool, round_id, candidates):
        jobs = []
        for label, item in zip(("a", "b"), candidates):
            for suffix, xy in [("", item.centers), ("_shift", self.project.shift(item.centers))]:
                folder = self.output / f"round{round_id:02d}" / (label + suffix)
                self.calls += 1
                jobs.append((self.calls, folder, pool.submit(self.evaluate, xy, folder)))
        return jobs

    def collect(self, round_id, candidates, features, policy, jobs):
        measurements = []
        nominal = []
        for k, (call, folder, future) in enumerate(jobs):
            info = {
                "call": call,
                "round": round_id,
                "layout": str(folder.relative_to(self.output)),
                "start": candidates[0].start,
                "policy": policy,
            }
            try:
                m = future.result()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.log(**info, status="failed", error=str(error))
                measurements.append(None)
                continue
            measurements.append(m)
            self.log(
                **info,
                status="ok",
                wns_ns=m.wns,
                tns_ns=m.tns,
                wirelength_um=m.wirelength,
                overflow=m.overflow,
                endpoints=m.endpoint_count,
                mapped_nets=len(m.paths),
            )
            if k % 2 == 0:
                c = candidates[k // 2]
                nominal.append(Record(c.centers, features[k // 2], m, round_id, call, c.base))
        utility, votes = preference(measurements[:2], measurements[2:])
        self.log(
            round=round_id, status="pair", wns_vote=votes[0], tns_vote=votes[1], utility=utility
        )
        changed = self.archive.add(nominal)
        self.archive.save(self.output)
        if changed:
            self.conditioned = self.conditioned_graph(self.archive.paths)
        return changed, utility

    def graph_for_update(self, rng, dropout):
        return self.network if rng.random() < dropout else self.conditioned


def measure(circuits, reference, round_id, seed, workers, pool_size):
    pending = []
    changed = False
    pairs = []
    threads = max(getattr(c.evaluate, "threads", 1) for c in circuits)
    with RoutingPool(workers, threads) as pool:
        for i, c in enumerate(circuits):
            key = int(np.random.SeedSequence([seed, round_id, i]).generate_state(1)[0])
            try:
                c.bank.propose(reference, key, pool_size, c.conditioned)
            except ValueError as exc:
                c.log(round=round_id, status="start_rejected", error=str(exc))
            try:
                candidates, features, policy = c.bank.choose(c.archive, key)
            except ValueError as exc:
                c.log(round=round_id, status="infeasible", error=str(exc))
                c.stalled += 1
                continue
            c.stalled = 0
            jobs = c.dispatch(pool, round_id, candidates)
            pending.append((c, candidates, features, policy, jobs))
        for c, candidates, features, policy, jobs in pending:
            added, utility = c.collect(round_id, candidates, features, policy, jobs)
            changed |= added
            if utility:
                pairs.append((c, (*candidates, utility)))
    return changed, pairs


def step(optimizer):
    params = optimizer.param_groups[0]["params"]
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()


def target_chunk(graph, seeds):
    """Compute one contiguous range of procedural starts on the CPU."""
    torch.set_num_threads(1)
    geometry = Geometry(Context(graph, "cpu"))
    return [geometry.target(int(seed)) for seed in seeds]


def geometry_data(circuits, rng, starts, workers):
    """Draw seeds in design order and keep that order when collecting targets."""
    workers = min(workers, starts)
    # The random-network control uses the initializer on its original device.
    parallel = workers > 1 and all(c.initializer is None for c in circuits)
    pool = (
        ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        if parallel
        else nullcontext()
    )
    data = []
    with pool as executor:
        for circuit in circuits:
            seeds = [int(rng.integers(2**32)) for _ in range(starts)]
            if executor is None:
                geometry = Geometry(circuit)
                targets = map(geometry.target, seeds)
            else:
                chunks = np.array_split(seeds, workers)
                # PyTorch moves exported tensors into shared memory. Keep the
                # bank's NumPy views on the original training graph valid.
                results = executor.map(target_chunk, repeat(circuit.graph.clone()), chunks)
                targets = (item for chunk in results for item in chunk)
            data.extend((circuit, base, target) for base, target in targets)
    return data


def geometry_step(model, optimizer, records, packed, bf16):
    optimizer.zero_grad(set_to_none=True)
    if packed:
        geometry_batch(model, records, bf16).backward()
    else:
        for record in records:
            (geometry_loss(model, *record) / len(records)).backward()
    step(optimizer)


def pretrain(
    model, circuits, optimizer, rng, starts, epochs, batch_size, workers=1,
    *, packed=False, bf16=False,
):
    """Build the geometric targets once, then draw shuffled minibatches."""
    data = geometry_data(circuits, rng, starts, workers)
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for pos in range(0, len(data), batch_size):
            batch = [data[i] for i in order[pos : pos + batch_size]]
            geometry_step(model, optimizer, batch, packed, bf16)


def optimize(
    model, reference, optimizer, circuits, pairs, rng, updates, batch_size, dropout,
    *, packed=False, bf16=False,
):
    eligible = [c for c in circuits if c.archive.records]
    model.train()
    # Leave two slots for a preference pair when the current round has one.
    n = batch_size - 2 if pairs else batch_size
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        records = []
        for _ in range(n):
            c = eligible[rng.integers(len(eligible))]
            record, weight = c.archive.draw(rng)
            graph = c.graph_for_update(rng, dropout)
            records.append((c, graph, record, weight))
        preference_pair = None
        if pairs:
            c, pair = pairs[rng.integers(len(pairs))]
            graph = c.graph_for_update(rng, dropout)
            preference_pair = (c, graph, pair)
        if packed:
            feedback_batch(model, reference, records, preference_pair, bf16).backward()
        else:
            for item in records:
                (archive_loss(model, *item) / n).backward()
            if preference_pair is not None:
                pair_loss(model, reference, *preference_pair).backward()
        step(optimizer)


def train(
    circuits,
    output,
    *,
    seed=STUDY["seeds"][0],
    budget=DEFAULT_TRAIN_BUDGET,
    workers="auto",
    pool_size=TRAINING["pool_size"],
    updates=TRAINING["updates"],
    learning_rate=TRAINING["learning_rate"],
    geometry_starts=TRAINING["geometry_starts"],
    geometry_epochs=TRAINING["geometry_epochs"],
    geometry_workers=1,
    batch_size=TRAINING["batch_size"],
    batch_mode="auto",
    precision="fp32",
    path_dropout=TRAINING["path_dropout"],
    ablation=None,
):
    """Train one denoiser from random weights, keeping each circuit's own budget."""
    if budget < 4 or budget % 4:
        raise ValueError("Use four physical calls per design per round")
    if not 3 <= batch_size <= 8 or not 0 <= path_dropout <= 1:
        raise ValueError("Use 3 to 8 records per update and a dropout probability in [0,1]")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Denoiser().to(circuits[0].network.x.device)
    packed, bf16 = training_mode(circuits[0].network.x.device, batch_mode, precision)
    if ablation == "no-procedural":
        initial = deepcopy(model).eval().requires_grad_(False)
        for c in circuits:
            c.initializer = initial
    for c in circuits:
        c.archive.crowding_mass = ablation != "no-crowding"
        c.archive.path_feedback = ablation != "no-path"
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    pretrain(
        model, circuits, optimizer, rng, geometry_starts, geometry_epochs, batch_size,
        workers=geometry_workers, packed=packed, bf16=bf16,
    )
    torch.save(model.state_dict(), output / "geometry.pt")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if ablation == "proxy-only":
        for round_id in range(1, budget // 4 + 1):
            reference = deepcopy(model).eval().requires_grad_(False)
            for i, c in enumerate(circuits):
                key = int(np.random.SeedSequence([seed, round_id, i]).generate_state(1)[0])
                c.bank.propose(reference, key, pool_size, c.network)
                candidates, features, _ = c.bank.choose(c.archive, key, proxy_only=True)
                c.archive.add_proxies(candidates, features, round_id)
                c.log(round=round_id, status="proxy", objectives=features[:, 1:3].tolist())
            optimize(
                model, reference, optimizer, circuits, [], rng, updates, batch_size, path_dropout,
                packed=packed, bf16=bf16,
            )
            torch.save(model.state_dict(), output / f"round{round_id:02d}.pt")
        torch.save(model.state_dict(), output / "model.pt")
        return model.eval()
    empty = round_id = 0
    while active := [c for c in circuits if c.calls + 4 <= budget]:
        round_id += 1
        reference = deepcopy(model).eval().requires_grad_(False)
        changed, pairs = measure(active, reference, round_id, seed, workers, pool_size)
        if ablation == "no-preference":
            pairs = []
        empty = 0 if changed else empty + 1
        if empty >= 2 or any(c.stalled >= 2 for c in active):
            raise RuntimeError("Two consecutive rounds without usable feedback or feasible pairs")
        if changed:
            optimize(
                model, reference, optimizer, circuits, pairs, rng, updates, batch_size,
                path_dropout,
                packed=packed, bf16=bf16,
            )
            torch.save(model.state_dict(), output / f"round{round_id:02d}.pt")
        print(
            f"Round {round_id}: {sum(c.calls for c in circuits)} calls, {len(pairs)} ranked pairs",
            flush=True,
        )
    if not any(c.archive.records for c in circuits):
        raise RuntimeError("No routed records with mapped critical nets")
    torch.save(model.state_dict(), output / "model.pt")
    return model.eval()
