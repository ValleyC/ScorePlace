"""Check packed updates against individual forwards and exercise routing limits."""

import shutil
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from scoreplace.diffusion.objectives import archive_loss, geometry_loss
from scoreplace.evaluation import scheduler
from scoreplace.models.denoiser import Denoiser
from scoreplace.training.batching import feedback_batch, geometry_batch, training_mode
from scoreplace.training.preference import pair_loss


def context(n, movable, feedback):
    edges = torch.arange(n)
    graph = Data(
        x=torch.randn(n, 15),
        anchor=torch.rand(n, 2),
        fixed=torch.arange(n) >= movable,
        movable=torch.arange(movable).flip(0),
        edge_index=torch.stack([edges, (edges + 1) % n]),
        edge_attr=torch.rand(n, 4),
    )
    if feedback:
        graph.criticality = torch.rand(n)

    def condition(base):
        return torch.cat([torch.as_tensor(base), torch.zeros(movable, 4)], dim=1)

    return SimpleNamespace(network=graph, condition=condition)


@pytest.mark.parametrize("stage", ["geometry", "archive", "pair"])
def test_mixed_sizes_match_individual_loss_and_gradient(stage):
    torch.manual_seed(104)
    model = Denoiser(width=16)
    reference = Denoiser(width=16).eval().requires_grad_(False)
    small = context(4, 1, False)
    big = context(9, 3, True)
    records = []
    for c, weight in [(small, 0.35), (big, 1.65)]:
        base = np.zeros((len(c.network.movable), 2), dtype=np.float32)
        item = SimpleNamespace(base=base, centers=base + 0.07)
        records.append((c, c.network, item, weight))
    other = SimpleNamespace(base=item.base, centers=item.base - 0.03)
    pair = (big, big.network, (item, other, -0.4)) if stage == "pair" else None
    geo = [(c, r.base, r.centers) for c, _, r, _ in records]

    def run(packed):
        torch.manual_seed(15)
        model.zero_grad(set_to_none=True)
        if stage == "geometry":
            if packed:
                loss = geometry_batch(model, geo)
            else:
                loss = torch.stack([geometry_loss(model, *r) for r in geo]).mean()
        elif packed:
            loss = feedback_batch(model, reference, records, pair)
        else:
            loss = torch.stack([archive_loss(model, *r) for r in records]).mean()
            if pair:
                loss = loss + pair_loss(model, reference, *pair)
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in model.parameters()])
        return loss.detach(), grads, torch.get_rng_state()

    serial, serial_grad, serial_rng = run(False)
    batch, grad, rng = run(True)
    torch.testing.assert_close(batch, serial)
    torch.testing.assert_close(grad, serial_grad, rtol=1e-4, atol=3e-6)
    assert torch.equal(rng, serial_rng)


def test_cuda_defaults_and_explicit_cpu_mode():
    assert training_mode(torch.device("cuda"), "auto", "fp32") == (True, False)
    assert training_mode(torch.device("cpu"), "auto", "fp32") == (False, False)
    with pytest.raises(ValueError, match="packed CUDA"):
        training_mode(torch.device("cpu"), "packed", "bf16")


def test_cgroup_limits(tmp_path, monkeypatch):
    (tmp_path / "cpu.max").write_text("450000 100000")
    (tmp_path / "memory.max").write_text(str(8 * scheduler.GIB))
    (tmp_path / "memory.current").write_text(str(2 * scheduler.GIB))
    monkeypatch.setattr(scheduler, "cgroups", lambda: [tmp_path])
    monkeypatch.setattr(scheduler.os, "sched_getaffinity", lambda pid: range(32), raising=False)
    assert scheduler.cpu_slots(2) == 2
    assert scheduler.memory_room() <= 4.8


def test_router_releases_memory_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "cpu_slots", lambda threads: 4)
    monkeypatch.setattr(scheduler, "memory_room", lambda: 1.5)
    volume = SimpleNamespace(free=40 * scheduler.GIB, total=100 * scheduler.GIB)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: volume)
    design = tmp_path / "ethernet"
    design.mkdir()
    (design / "floorplan.odb").touch()
    started, resume, second = Event(), Event(), Event()

    def route(i, folder):
        if i == 1:
            started.set()
            assert resume.wait(5)
            raise OSError("route failed")
        second.set()
        return i

    route.design = design
    with scheduler.RoutingPool("auto", 1) as pool:
        first = pool.submit(route, 1, tmp_path / "a")
        assert started.wait(5)
        later = pool.submit(route, 2, tmp_path / "b")
        assert not second.wait(0.05)
        resume.set()
        with pytest.raises(OSError, match="route failed"):
            first.result()
        assert later.result(timeout=5) == 2
        assert pool.reserved == 0
