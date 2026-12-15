import gzip
import json
import os
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
import torch

from scoreplace.cli import main, parser
from scoreplace.data.context import Context
from scoreplace.data.graph import load_graph
from scoreplace.data.layout import lower_left, read_layout, write_layout
from scoreplace.diffusion.sampling import project_step, sample
from scoreplace.evaluation.evaluator import Circuit, evaluate
from scoreplace.evaluation.metrics import Measurement, PostRoute
from scoreplace.evaluation.openroad import OpenROAD, compress_report, parse_report, retime
from scoreplace.evaluation.timing import critical_nets, preference
from scoreplace.models.denoiser import Denoiser, load_model
from scoreplace.placement.grid import track_offsets
from scoreplace.placement.legalization import Projector, nearest_site
from scoreplace.placement.spacing import check, finish
from scoreplace.training.archive import Archive
from scoreplace.training.preference import preference_loss
from scoreplace.training.proposals import Bank
from scoreplace.training.trainer import TrainingCircuit, geometry_data, train

torch.set_num_threads(1)


def test_method_defaults():
    cli = parser()
    train_args = cli.parse_args(["train", "--data", "d", "--designs", "a", "b", "--output", "out"])
    assert (train_args.budget, train_args.updates, train_args.pool_size) == (40, 500, 24)
    assert (train_args.batch_size, train_args.path_dropout) == (8, 0.1)
    assert (train_args.learning_rate, train_args.workers, train_args.threads) == (3e-5, "auto", 8)
    assert (train_args.batch_mode, train_args.precision) == ("auto", "fp32")
    args = cli.parse_args(
        [
            "evaluate",
            "--design",
            "a",
            "--weights",
            "m",
            "--benchmark",
            "iccad2015",
            "--output",
            "out",
        ]
    )
    assert args.candidates == args.budget == 16
    model = Denoiser()
    assert model.input.weight.shape == (256, 26)
    assert [len(block.convs) for block in model.blocks] == [2, 2]


@pytest.fixture
def graph(tmp_path):
    path = tmp_path / "graph.npz"
    np.savez(
        path,
        die=[[10.0, 20.0], [110.0, 120.0]],
        core=[[15.0, 25.0], [105.0, 115.0]],
        pitch=[1.0, 1.0],
        halo_um=1.0,
        obstacles=[[49.0, 59.0, 71.0, 81.0]],
        sizes=[[0.0, 0.0], [0.2, 0.2], [0.125, 0.125], [0.25, 0.25]],
        anchor=[[-1.0, 0.0], [0.7, 0.8], [0.2, 0.3], [0.5, 0.1]],
        macros=[3, 1],
        ports=[True, False, False, False],
        names=["B", "A"],
        edges=[[0, 1, 1, 3], [1, 0, 3, 1]],
        pins=np.zeros((4, 4)),
        nets=[0, 0, 2, 2],
        net_names=["in", "unused", "out"],
    )
    return load_graph(path)


def test_graph_context_is_independent_of_initial_placement(graph):
    assert graph.net_names == ["in", "out"]
    assert not graph.anchor[1:].any()

    graph.net_names[0] = "clk"
    context = Context(graph, "cpu")
    assert context.network.edge_index.shape == (2, 2)
    assert set(context.network.edge_index.flatten().tolist()) == {1, 3}
    assert torch.equal(context.network.anchor, graph.anchor)


def test_inspect_graph(graph, tmp_path):
    from pathlib import Path
    from runpy import run_path

    tool = Path(__file__).resolve().parents[1] / "tools/inspect_graph.py"
    row = run_path(str(tool))["describe"](tmp_path / "graph.npz")
    assert (row["macros"], row["clusters"], row["ports"], row["nets"]) == (2, 1, 1, 2)
    assert row["macro_area_pct"] == pytest.approx(100 * (10**2 + 12.5**2) / 90**2, abs=0.001)


def test_net_mapping_is_only_required_in_training(graph, tmp_path):
    path = tmp_path / "graph.npz"
    assert load_graph(path, training=True).net_names == graph.net_names
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files if key != "net_names"}
    np.savez(path, **arrays)
    assert load_graph(path).net_names == ["0", "2"]
    with pytest.raises(ValueError, match="net_names"):
        load_graph(path, training=True)


def test_overlap_projection_across_blocks():
    xy = torch.zeros((258, 2))
    xy[:256, 0] = -0.8
    sizes = torch.full_like(xy, 0.05)
    projected = project_step(xy, sizes)
    assert (projected[-2] - projected[-1]).abs().max() >= 0.05


def test_projection_and_csv_roundtrip(graph, tmp_path):
    project = Projector(graph)
    xy = project(np.zeros((2, 2)))
    pos = lower_left(graph, xy)
    np.testing.assert_allclose(pos, np.round(pos), atol=1e-7)
    assert (pos >= graph.core[0] - 1e-7).all()
    assert (pos + project.sizes <= graph.core[1] + 1e-7).all()
    assert (
        (
            (pos + project.sizes <= graph.obstacles[0, :2] + 1e-7)
            | (pos >= graph.obstacles[0, 2:] - 1e-7)
        )
        .any(axis=1)
        .all()
    )
    np.testing.assert_allclose(xy, project(xy))
    write_layout(tmp_path / "x.csv", graph, xy)
    np.testing.assert_allclose(read_layout(tmp_path / "x.csv", graph), xy)


def test_infeasible_layout(graph):
    graph.obstacles = np.array([[10.0, 20.0, 110.0, 120.0]])
    with pytest.raises(ValueError):
        Projector(graph)(np.zeros((2, 2)))


@pytest.mark.parametrize("obstruction", [False, True])
def test_macro_track_alignment(graph, tmp_path, obstruction):
    path = tmp_path / "graph.npz"
    with np.load(path) as data:
        arrays = dict(data)
    arrays["pitch"] = [0.19, 1.4]
    if not obstruction:
        arrays["obstacles"] = np.empty((0, 4))
    np.savez(path, **arrays)
    (tmp_path / "design.def").write_text(
        "UNITS DISTANCE MICRONS 2000 ;\n"
        "TRACKS X 190 DO 580 STEP 380 LAYER metal2 ;\nCOMPONENTS 2 ;\n"
    )
    graph = load_graph(path)
    p = Projector(graph)
    start = p.start(2001, np.zeros((2, 2)))
    result = finish(p, p(start))
    for xy in (start, result, p.shift(result)):
        check(p, xy)
        pos = lower_left(graph, xy)
        tracks = (pos - p.grid.low - p.grid.phase) / graph.pitch
        np.testing.assert_allclose(tracks, np.rint(tracks), atol=1e-7, rtol=0)
    assert (graph.core[0, 0] + graph.macro_offset_x) % 0.19 == pytest.approx(0.095)
    arrays["macro_offset_x"] = graph.macro_offset_x
    np.savez(path, **arrays)
    (tmp_path / "design.def").unlink()
    assert load_graph(path).macro_offset_x == graph.macro_offset_x


@pytest.mark.parametrize("blocked", [False, True])
def test_half_site_alignment_handles_touching_macros(graph, blocked):
    graph.pitch = np.array([0.19, 1.4])
    graph.macro_offset_x = 0.095
    graph.macro_sizes[:, 0] = np.array([19.0, 9.5]) / 50.0
    if blocked:
        graph.obstacles = np.array([[62.5, 25.0, 65.0, 50.0]])
    p = Projector(graph)
    left = np.array([[34.0, 30.0], [53.0, 30.0]])
    raw = 2 * (left + p.sizes / 2 - p.origin) / p.span - 1
    aligned = p.align_tracks(raw)
    offset = -0.095 if blocked else 0.095
    np.testing.assert_allclose(lower_left(graph, aligned), left + [offset, 0])
    np.testing.assert_array_equal(raw[:, 1], aligned[:, 1])
    np.testing.assert_array_equal(p.align_tracks(aligned), aligned)


def test_infeasible_track_alignment_is_counted(graph, tmp_path):
    graph.pitch = np.array([0.19, 1.4])
    graph.macro_offset_x = 0.095
    graph.macro_sizes[:, 0] = np.array([19.0, 9.5]) / 50.0
    graph.obstacles = np.array([[34.0, 25.0, 35.0, 50.0]])
    c = Circuit(graph, lambda *_: pytest.fail("Unusable placement dispatched"), tmp_path / "run", "cpu")
    left = np.array([[15.0, 30.0], [53.0, 30.0]])
    raw = 2 * (left + c.project.sizes / 2 - c.project.origin) / c.project.span - 1
    result = evaluate(None, c, fixed=True, initial=raw, align_macros=True)
    assert result["infeasible"] == 1 and result["calls"] == 0
    assert result["first_status"] == "infeasible" and result["selected"] is None
    assert "half-site" in (c.output / "attempts.jsonl").read_text()


def test_fractional_macro_widths_clear_both_exterior_tracks():
    widths = np.array([152.57, 91.86, 81.285, 43.935, 46.73])
    offsets = track_offsets(widths, 0.19, 0.095)
    np.testing.assert_allclose(offsets, [0.095, 0.05, 0.02, 0.075, 0.095])
    # Use integer DBU to distinguish a track on an edge from an exterior one.
    left = np.rint(offsets[:-1] * 2000).astype(int)
    right = left + np.rint(widths[:-1] * 2000).astype(int)
    assert np.all((left - 190 - 1) % 380 + 1 >= 210)
    assert np.all((190 - right - 1) % 380 + 1 >= 210)


def test_refine_imports_only_macro_positions_from_def(graph, tmp_path):
    path = tmp_path / "dp4.def"
    path.write_text("""UNITS DISTANCE MICRONS 2000 ;
COMPONENTS 3 ;
- A RAM + PLACED ( 70000 80000 ) N ;
- c BUF + PLACED ( 1000 4000 ) N ;
- B RAM
  + FIXED ( 145000 180000 ) FS ;
END COMPONENTS
""")
    xy = read_layout(path, graph)
    np.testing.assert_allclose(lower_left(graph, xy), [[72.5, 90], [35, 40]])
    path.write_text(path.read_text().replace("- B RAM", "- unknown RAM"))
    with pytest.raises(ValueError, match="macro list"):
        read_layout(path, graph)


def test_projection_finds_a_single_site_between_long_blockages():
    boxes = np.array([[0, 0, 321, 500], [322, 0, 1000, 500]])
    pos = nearest_site(np.array([125, 50]), np.array([999, 499]), np.ones(2), boxes, np.ones(2))
    assert pos == (321, 50)


def test_global_route_report():
    log = """worst slack max -100
Total wirelength: 2.5e3 um
Total  123  50  40.65%  2 / 1 / 3
SCOREPLACE_GRT
SCOREPLACE_ENDPOINTS 7
SCOREPLACE_SETUP post_grt
 time 1ns
worst slack max -0.5
tns max -4.0
SCOREPLACE_DONE"""
    measured = parse_report(log, stage="post_grt")
    assert measured == Measurement(-0.5, -4.0, 2500.0, 3.0, 7, 1.0)
    for item in ["tns max", "Total wirelength", "SCOREPLACE_DONE"]:
        with pytest.raises(ValueError):
            parse_report(log.replace(item, ""), stage="post_grt")


@pytest.mark.parametrize("align", [False, True])
def test_fixed_layout_routes_supplied_positions_once(graph, tmp_path, monkeypatch, align):
    xy = np.array([[-0.5832, -0.3574], [0.6481, 0.719]])
    if align:
        path = tmp_path / "graph.npz"
        with np.load(path) as data:
            arrays = dict(data)
        arrays.update(pitch=[0.19, 1.4], macro_offset_x=0.095)
        np.savez(path, **arrays)
        graph = load_graph(path)
    write_layout(tmp_path / "input.csv", graph, xy)
    (tmp_path / "setup.tcl").touch()
    observed = []

    def measure(self, centers, folder):
        assert self.save_db and self.stage == "post_route"
        observed.append(centers)
        return PostRoute(-1.0, -2.0, 10.0, 3, 10)

    monkeypatch.setattr(OpenROAD, "__call__", measure)
    monkeypatch.setattr("shutil.which", lambda cmd: str(tmp_path / "openroad"))
    main([
        "evaluate", "--design", str(tmp_path), "--benchmark", "chipbench",
        "--fixed-layout", str(tmp_path / "input.csv"), "--save-db", "--device", "cpu",
        "--output", str(tmp_path / "out"),
        *(["--align-macros"] if align else []),
    ])
    expected = Projector(graph).align_tracks(xy) if align else xy
    np.testing.assert_allclose(observed, [expected], atol=1e-12, rtol=0)
    result = json.loads((tmp_path / "out/summary.json").read_text())
    assert result["mode"] == "fixed" and result["calls"] == 1
    assert result["align_macros"] is align
    np.testing.assert_allclose(read_layout(tmp_path / "out/selected.csv", graph), expected)
    assert result["selected"]["seed"] is None


def test_report_compression_preserves_path_names(tmp_path):
    report = tmp_path / "paths.rpt"
    data = b"Startpoint: top/u\\[0\\]/Q\r\n  top/clk (net)\n"
    report.write_bytes(data)
    compress_report(report)
    assert not report.exists()
    assert gzip.decompress((tmp_path / "paths.rpt.gz").read_bytes()) == data


@pytest.mark.skipif(os.name == "nt", reason="OpenROAD replay uses Linux symlinks")
@pytest.mark.parametrize("compressed", [True, False])
def test_retime_reuses_routed_db_and_keeps_original_spef(tmp_path, monkeypatch, compressed):
    (tmp_path / "routed.odb").write_text("routed")
    (tmp_path / "floorplan.odb").write_text("floorplan")
    (tmp_path / "routed.spef").write_text("*DIVIDER /")
    if compressed:
        compress_report(tmp_path / "routed.spef")
    (tmp_path / "setup.tcl").touch()

    def command(args, *, env, stdout, **kwargs):
        root = Path(env["SCOREPLACE_DESIGN"])
        assert (root / "floorplan.odb").read_text() == "routed"
        assert (root / "routed.spef").read_text() == "*DIVIDER /"
        (root / "routed.spef").write_text("*DIVIDER |")
        stdout.write(
            b"SCOREPLACE_SETUP post_route\ntime 1ps\nworst slack max -25\ntns max -1000\n"
            b"SCOREPLACE_ENDPOINTS 40\nSCOREPLACE_DONE\n"
        )

    monkeypatch.setattr(subprocess, "run", command)
    output = tmp_path / "check"
    retime(tmp_path, tmp_path, output)
    if compressed:
        assert gzip.decompress((tmp_path / "routed.spef.gz").read_bytes()) == b"*DIVIDER /"
    else:
        assert (tmp_path / "routed.spef").read_text() == "*DIVIDER /"
    assert (tmp_path / "floorplan.odb").read_text() == "floorplan"
    result = json.loads((output / "timing.json").read_text())
    assert result == {"wns_ns": -0.025, "tns_ns": -1.0, "violating_endpoints": 40}


def test_first_failure_counts_and_does_not_change_seed(graph, tmp_path):
    def measure(xy, folder):
        if folder.name.endswith("1"):
            raise subprocess.TimeoutExpired("openroad", 120)
        return PostRoute(-1.0, -2.0, 10.0, 3, 10)

    circuit = Circuit(graph, measure, tmp_path / "test", "cpu")
    result = evaluate(Denoiser(width=16), circuit, candidates=3, budget=3, seed=77)
    assert result["calls"] == 3 and result["failed_calls"] == 1
    assert result["first_status"] == "failed"
    assert result["first"] is None and result["first_seed"] == 77
    assert result["selected"]["seed"] != 77
    rows = [
        json.loads(line) for line in (circuit.output / "attempts.jsonl").read_text().splitlines()
    ]
    assert sorted(r["status"] for r in rows) == ["failed", "routed", "routed"]


def test_all_failed_has_no_selected_layout(graph, tmp_path):
    def fail(xy, folder):
        raise ValueError("No timing report")

    circuit = Circuit(graph, fail, tmp_path / "test", "cpu")
    result = evaluate(Denoiser(width=16), circuit, candidates=2, workers=1)
    assert result["calls"] == result["failed_calls"] == 2
    assert result["selected"] is None
    assert not (circuit.output / "selected.csv").exists()


def test_detailed_route_units_and_metrics():
    log = """Total wirelength: 42 um
Total  500  300  60.00%  2 / 1 / 3
SCOREPLACE_GRT
Total wire length = 999990 um.
SCOREPLACE_WIRES
metal2  300000.25um  30%
metal3  699999.75um  70%
SCOREPLACE_EXTRACTION
SCOREPLACE_SETUP post_route
 time 1ps
worst slack max -1000
tns max -100000
SCOREPLACE_DONE"""
    m = parse_report(log, stage="post_route")
    assert m == PostRoute(-1, -100, 1e6, 300, 500)
    assert m.metrics("iccad2015") == {"wns": -1, "tns": -0.1, "rwl": 1, "congestion": 0.6}
    assert m.metrics("chipbench")["tns"] == -100
    for warning in (
        "[WARNING STA-1648] routed.spef line 9, instance u/a not found.",
        "[WARNING STA-1650] routed.spef line 10, net u/b not found.",
    ):
        with pytest.raises(ValueError, match="SPEF"):
            parse_report(
                log.replace("SCOREPLACE_EXTRACTION", f"SCOREPLACE_EXTRACTION\n{warning}"),
                stage="post_route",
            )
    for key in ("SCOREPLACE_WIRES", "time 1ps", "SCOREPLACE_DONE"):
        with pytest.raises(ValueError):
            parse_report(log.replace(key, ""), stage="post_route")
    with pytest.raises(ValueError):
        parse_report(log, stage="post_grt")


def test_mapped_data_nets_only():
    report = """Startpoint: in
    data0 (net)
    data1 (net)
    data arrival time
    clk (net)
    -0.1 slack (VIOLATED)
    Startpoint: other
    data2 (net)
    0.0 slack (MET)
    Startpoint: last
    data3 (net)
    -0.2 slack (VIOLATED)
    """
    names = {"data0": 0, "data1": 1, "data2": 2, "data3": 3, "clk": 4}
    assert critical_nets(StringIO(report), names) == (0, 1, 3)


def test_separate_interval_votes_and_abstention():
    def metrics(w, t):
        return Measurement(-w, -t, 10.0, 1.0, 1, 1.0)

    a = [metrics(1, 10), metrics(2, 13)]
    b = [metrics(3, 12), metrics(4, 15)]
    utility, votes = preference(a, b)
    assert utility == pytest.approx(1 / 9)
    assert votes[1] == 0
    b = [metrics(3, 7), metrics(4, 8)]
    assert preference(a, b)[0] == 0
    assert preference(a, [metrics(1, 7), metrics(3, 8)])[0] < 0
    assert preference(a, a)[0] == 0
    assert preference(a, [b[0], None])[0] == 0


def test_preference_gradient_and_reference():
    current = torch.tensor([2.0, 3.0], requires_grad=True)
    ref = torch.tensor([1.0, 2.0])
    penalty = preference_loss(current, ref, 0.6)
    assert penalty.item() == pytest.approx(0.6 * np.log(2))
    penalty.backward()
    assert current.grad[0] > 0 and current.grad[1] < 0
    assert preference_loss(current, ref, 0) == 0
    assert torch.isclose(penalty, preference_loss(current.flip(0), ref.flip(0), -0.6))


def test_legal_anchor_shift_spacing_and_model_pair(graph):
    graph.obstacles = np.empty((0, 4))
    ctx = Context(graph, "cpu")
    p = ctx.project
    base = p.start(789, ctx.links)
    np.testing.assert_array_equal(base, p.start(789, ctx.links))
    delta = lower_left(graph, p.shift(base)) - lower_left(graph, base)
    np.testing.assert_allclose(delta, [[1, 0], [1, 0]], atol=1e-7)
    bank = Bank(ctx)
    bank.propose(Denoiser(width=16).eval(), 789, 3, ctx.network)
    items, features, policy = bank.choose(Archive(2), 1)
    assert items[0].start == items[1].start == 789
    np.testing.assert_array_equal(items[0].base, items[1].base)
    assert features.shape == (2, 5) and policy == "pareto_maximin"
    assert len(bank.attempted) == 2 and len(bank.pool) == 1
    a, b = [s.centers for s in items]
    assert not np.array_equal(a, b)
    for centers in (a, b, finish(p, p(np.zeros_like(a)))):
        check(p, centers)


def test_frozen_direct_and_refinement(graph, tmp_path):
    m = Denoiser(width=16).eval()
    path = tmp_path / "model.pt"
    torch.save(m.state_dict(), path)
    args = ["--weights", str(path), "--graph", str(tmp_path / "graph.npz"), "--device", "cpu"]
    direct = tmp_path / "direct.csv"
    refined = tmp_path / "refined.csv"
    main(["place", *args, "--output", str(direct)])
    main(["refine", *args, "--output", str(refined), "--initial", str(direct)])
    ctx = Context(graph, "cpu")
    np.testing.assert_allclose(read_layout(direct, graph), sample(m, ctx, 2001)[1])
    check(ctx.project, read_layout(refined, graph))


def feedback_runner(xy, folder):
    folder.mkdir(parents=True)
    slack = -1.0 if folder.name.startswith("a") else -3.0
    return Measurement(slack, slack, 100.0, 0.0, 1, 1.0, (1,))


def test_two_round_training_and_weight_loading(graph, tmp_path):
    out = tmp_path / "training"
    c = TrainingCircuit(graph, feedback_runner, out / "design", "cpu")
    model = train(
        [c],
        out,
        seed=21,
        budget=8,
        workers=2,
        updates=2,
        pool_size=3,
        geometry_starts=2,
        geometry_workers=2,
        geometry_epochs=1,
        batch_mode="packed",
    )
    assert len(c.archive.history) == len(c.archive.records) == 4
    assert c.calls == 8 and (out / "geometry.pt").is_file()
    assert c.conditioned.criticality.tolist() == [0, 1, 0, 1]
    assert all(p.requires_grad for p in model.parameters())
    first = load_model(out / "round01.pt")
    final = load_model(out / "model.pt")
    for key in [
        "input.weight",
        "blocks.0.modulation.weight",
        "blocks.1.attention.in_proj_weight",
        "output.1.weight",
    ]:
        assert not torch.equal(first.state_dict()[key], final.state_dict()[key])
    rows = [json.loads(x) for x in (c.output / "attempts.jsonl").read_text().splitlines()]
    assert sum(r["status"] == "ok" for r in rows) == 8
    assert [r["utility"] for r in rows if r["status"] == "pair"] == [1.0, 1.0]


def test_failed_twin_spends_budget_without_replacement(graph, tmp_path):
    def fail_one(xy, folder):
        if folder.name == "a_shift":
            raise subprocess.CalledProcessError(1, "openroad")
        return feedback_runner(xy, folder)

    out = tmp_path / "training"
    c = TrainingCircuit(graph, fail_one, out / "design", "cpu")
    train(
        [c], out, budget=4, workers=1, updates=1, geometry_starts=1, geometry_epochs=1, pool_size=3
    )
    rows = [json.loads(x) for x in (c.output / "attempts.jsonl").read_text().splitlines()]
    assert [x["status"] for x in rows] == ["ok", "failed", "ok", "ok", "pair"]
    assert rows[-1]["utility"] == 0 and len(c.archive.records) == 2
    assert (out / "model.pt").exists()


def test_infeasible_draw_is_not_replaced(graph, tmp_path, monkeypatch):
    def draw(model, context, seed, initial, **kwargs):
        if seed == 100:
            raise ValueError("No feasible placement")
        xy = context.project.start(seed, context.links)
        return xy, xy

    monkeypatch.setattr("scoreplace.evaluation.evaluator.sample", draw)

    def measure(xy, folder):
        return PostRoute(-2, -4, 10, 1, 4)

    circuit = Circuit(graph, measure, tmp_path / "test", "cpu")
    result = evaluate(Denoiser(width=16), circuit, seed=100, candidates=2, budget=2)
    assert result["generated"] == 2 and result["calls"] == 1
    assert result["first_status"] == "infeasible" and result["first"] is None
    assert result["selected"]["seed"] == 101


def test_fallback_spacing_preserves_sites_and_channels(graph, monkeypatch):
    graph.obstacles = np.empty((0, 4))
    graph.halo = 4.0
    p = Projector(graph)
    monkeypatch.setattr("scoreplace.placement.spacing.push", lambda *args: None)
    xy = finish(p, p(np.zeros((2, 2))))
    check(p, xy)
    check(p, p.shift(xy))
    grid = (lower_left(graph, xy) - p.low) / p.pitch
    np.testing.assert_allclose(grid, np.rint(grid), atol=1e-7)


def test_unmapped_measurements_only_guide_acquisition(graph, tmp_path):
    def unmapped(centers, folder):
        return Measurement(-1.0, -1.0, 10.0, 2.0, 1, 1.0)

    out = tmp_path / "train"
    circuit = TrainingCircuit(graph, unmapped, out / "example", "cpu")
    with pytest.raises(RuntimeError, match="without usable feedback"):
        train(
            [circuit], out, budget=12, geometry_starts=1, geometry_epochs=1, pool_size=3, updates=1
        )
    assert circuit.calls == 8
    assert len(circuit.archive.history) == 4
    assert not circuit.archive.records
    assert not (out / "model.pt").exists()


def test_path_condition_and_dropout_leave_unseen_context_clean(graph, tmp_path):
    c = TrainingCircuit(graph, feedback_runner, tmp_path / "train", "cpu")
    c.conditioned = c.conditioned_graph(np.array([0.25, 0.75]))
    rng = np.random.default_rng(0)
    dropped = c.graph_for_update(rng, 1.0)
    kept = c.graph_for_update(rng, 0.0)
    assert kept.criticality.tolist() == [0.25, 0.75, 0.0, 0.75]
    torch.testing.assert_close(kept.x[0, 11:13], torch.tensor([0.5, 0.25]))
    assert not dropped.x[:, 11:13].any()
    assert not hasattr(dropped, "criticality")
    assert c.network is dropped


def test_parallel_geometry_preserves_order_and_rng(graph):
    circuits = [Context(graph, "cpu")]
    a, b = np.random.default_rng(81), np.random.default_rng(81)
    serial = geometry_data(circuits, a, starts=3, workers=1)
    parallel = geometry_data(circuits, b, starts=3, workers=2)
    assert not graph.movable.is_shared()
    assert a.random() == b.random()
    assert len(serial) == len(parallel) == 3
    for (_, base, target), (circuit, other_base, other_target) in zip(serial, parallel):
        assert circuit is circuits[0]
        np.testing.assert_array_equal(base, other_base)
        np.testing.assert_array_equal(target, other_target)


def test_geometry_uses_two_waves_and_keeps_start_on_ties(graph, monkeypatch):
    from scoreplace.training.geometry import Geometry

    c = Context(graph, "cpu")
    geom = Geometry(c)
    calls = []

    def metric(x):
        calls.append(x.copy())
        return np.ones(3), np.zeros_like(geom.P)

    monkeypatch.setattr(geom, "cost", metric)
    base, target = geom.target(17)
    np.testing.assert_allclose(base, target)
    assert len(calls) == 17
    assert not c.network.anchor[1:].any()


def test_archive_loss_is_noise_error_with_record_correction(graph, monkeypatch):
    from scoreplace.diffusion import objectives as objective
    from scoreplace.evaluation.metrics import Record

    c = Context(graph, "cpu")
    start = c.project.start(52, c.links)
    r = Record(start, np.zeros(5), None, 1, base=start)

    def fixed(condition, clean):
        return torch.tensor(0.5), torch.zeros_like(clean), torch.ones_like(clean), None

    monkeypatch.setattr(objective, "diffuse", fixed)

    def zero(g, condition, noisy, t):
        return torch.zeros_like(noisy)

    loss = objective.archive_loss(zero, c, c.network, r, 1.5)
    assert loss.item() == pytest.approx(1.5 * start.size / (2 * len(graph.x)))


@pytest.mark.parametrize(
    "variant", ["no-path", "no-crowding", "no-preference", "proxy-only", "no-procedural"]
)
def test_training_controls(graph, tmp_path, variant):
    out = tmp_path / "fit"
    c = TrainingCircuit(
        graph, None if variant == "proxy-only" else feedback_runner, out / "design", "cpu"
    )
    train(
        [c],
        out,
        seed=21,
        budget=4,
        workers=1,
        updates=1,
        geometry_starts=1,
        geometry_epochs=1,
        pool_size=3,
        ablation=variant,
    )
    assert c.calls == (0 if variant == "proxy-only" else 4)
    assert len(c.archive.records) > 0
    if variant in ("proxy-only", "no-path"):
        assert not c.archive.paths.any()
    if variant == "no-crowding":
        assert not c.archive.crowding_mass
    if variant == "no-procedural":
        assert c.initializer is not None
    assert (out / "model.pt").exists()


@pytest.mark.parametrize(
    "variant", ["procedural", "archive-search", "hpwl-gradient", "timing-gradient", "no-projection"]
)
def test_control_budget(graph, tmp_path, variant):
    c = Circuit(graph, lambda x, f: PostRoute(-2.0, -4.0, 20.0, 1, 3), tmp_path / "route", "cpu")
    model = Denoiser(width=16) if variant == "no-projection" else None
    weights = np.ones(len(graph.net_names)) if variant == "timing-gradient" else None
    stats = evaluate(
        model, c, seed=44, candidates=3, budget=2, workers=1, ablation=variant, weights=weights
    )
    assert stats["calls"] == stats["routed"] == 2 and stats["generated"] <= 3
    assert stats["selected"] and stats["ablation"] == variant
    if variant == "no-projection":
        assert not c.projection


def test_geometry_and_feedback_share_all_twelve_designs(graph, tmp_path, monkeypatch):
    from scoreplace import study
    from scoreplace.training import trainer as training

    out = tmp_path / "train"
    circuits = [TrainingCircuit(graph, feedback_runner, out / name, "cpu") for name in study.TRAIN]
    seen = []
    original = training.geometry_loss

    def record(model, ctx, base, target):
        seen.append(ctx)
        return original(model, ctx, base, target)

    monkeypatch.setattr(training, "geometry_loss", record)
    train(
        circuits,
        out,
        seed=21,
        budget=4,
        workers=2,
        updates=1,
        geometry_starts=1,
        geometry_epochs=1,
        pool_size=3,
    )
    assert set(seen) == set(circuits)
    assert all(c.calls == 4 and len(c.archive.records) == 2 for c in circuits)


def test_ten_feedback_rounds_per_circuit_after_a_skipped_pair(graph, tmp_path, monkeypatch):
    out = tmp_path / "train"
    full, skipped = [
        TrainingCircuit(graph, feedback_runner, out / name, "cpu") for name in ("a", "b")
    ]
    choose = skipped.bank.choose

    def skip_once(*args, **kwargs):
        monkeypatch.setattr(skipped.bank, "choose", choose)
        raise ValueError("No feasible pair")

    monkeypatch.setattr(skipped.bank, "choose", skip_once)
    train(
        [full, skipped], out, seed=21, updates=1, geometry_starts=1, geometry_epochs=1, pool_size=3
    )
    for circuit in (full, skipped):
        rows = (circuit.output / "attempts.jsonl").read_text().splitlines()
        assert sum(json.loads(row)["status"] == "pair" for row in rows) == 10
        assert circuit.calls == 40
        assert len(circuit.archive.records) == 20
