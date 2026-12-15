"""Raw floorplans, pin geometry and experimental summaries."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scoreplace import study
from scoreplace.cli import main, parser
from scoreplace.data.chipbench import remove_soft_blockages, replace_ports
from scoreplace.data.graph import build_graph
from scoreplace.data.iccad2015 import connect, constraints
from scoreplace.data.layout import instance_resolver
from scoreplace.data.lefdef import floorplan
from scoreplace.data.technology import routing_lef

LEF = """MACRO RAM
 CLASS BLOCK ;
 SIZE 4 BY 2 ;
 PIN Q
    DIRECTION OUTPUT ;
    PORT
       RECT 3 0 4 1 ;
    END
 END Q
END RAM
MACRO BUF
 CLASS CORE ;
 SIZE 1 BY 1 ;
 PIN Y
    DIRECTION OUTPUT ;
 END Y
END BUF
"""
DEF = """VERSION 5.8 ;
UNITS DISTANCE MICRONS 2000 ;
DIEAREA ( 0 0 ) ( 40000 40000 ) ;
ROW A core 0 0 N DO 20 BY 1 STEP 2000 0 ;
ROW B core 0 2000 N DO 19 BY 1 STEP 2000 0 ;
TRACKS X 750 DO 68 STEP 560 LAYER metal5 ;
TRACKS Y 760 DO 68 STEP 570 LAYER metal5 ;
COMPONENTS 3 ;
- u RAM + FIXED ( 12000 0 ) N ;
- c BUF + FIXED ( 2000 0 ) N ;
- x BUF ;
END COMPONENTS
PINS 1 ;
- y + NET out + DIRECTION OUTPUT + FIXED ( 31000 24000 ) N + LAYER metal3 ( -10 0 ) ( 10 20 ) ;
END PINS
END DESIGN
"""


def test_streamed_graph_and_port_anchors(tmp_path):
    source = tmp_path / "raw.def"
    source.write_text(DEF)
    v = tmp_path / "raw.v"
    v.write_text(
        "module demo (y);\noutput y;\nRAM u (.Q(w));\nBUF c (.A(w), .Y(out));\nBUF x (.A(out));\nendmodule\n"
    )
    path = tmp_path / "design.def"
    connect(source, v, path)
    lef = tmp_path / "cells.lef"
    lef.write_text(LEF)
    groups = tmp_path / "partition.txt"
    groups.write_text("0 0 1 1")
    data = build_graph(path, [lef], 2, None, contest=True, partition_file=groups)
    assert data["names"].tolist() == ["u"]
    assert data["net_names"].tolist() == ["w", "out"]
    np.testing.assert_allclose(data["pins"][0], [0.15, -0.05, 0, 0])
    np.testing.assert_allclose(data["pins"][3], [0, 0, 0.15, -0.05])
    np.testing.assert_allclose(data["obstacles"], [[19, 1, 20, 2], [1, 0, 2, 1]])
    np.testing.assert_allclose(data["anchor"][:3], 0)
    assert data["anchor"][3].any()
    np.testing.assert_allclose(data["sizes"][:2], 0.1)
    assert (tmp_path / "clusters.txt").exists()
    np.savez(tmp_path / "graph.npz", **data)
    target = tmp_path / "view.svg"
    main(
        [
            "plot",
            "--graph",
            str(tmp_path / "graph.npz"),
            "--layout",
            str(path),
            "--output",
            str(target),
        ]
    )
    assert ET.parse(target).find(".//{*}rect/{*}title[.='u']") is not None


def test_ports_only_from_donor_and_missing_rows(tmp_path):
    pin = "- y + NET out + DIRECTION OUTPUT"
    text = DEF.replace("ROW B core 0 2000", "ROW B core 0 4000")
    text = text.replace(
        "COMPONENTS 3 ;", "ROW C core 0 6000 N DO 20 BY 1 STEP 2000 0 ;\nCOMPONENTS 3 ;"
    )
    path = tmp_path / "donor.def"
    donor = text.replace("12000 0", "35000 0").replace(
        pin + " + FIXED ( 31000 24000 ) N + LAYER metal3 ( -10 0 ) ( 10 20 )",
        pin + " + LAYER metal4 ( -20 0 ) ( 20 40 ) + FIXED ( 7200 8900 ) N",
    )
    path.write_text(donor)
    base = text.replace(pin + " + FIXED ( 31000 24000 ) N + LAYER metal3 ( -10 0 ) ( 10 20 )", pin)
    result = replace_ports(base, path)
    assert "7200 8900" in result and "12000 0" in result and "35000 0" not in result
    assert [0, 1, 20, 2] in floorplan(path)[-1].tolist()


def test_clock_constraints_and_technology():
    sdc = "set_input_transition 2 -rise [get_ports a] -clock clk\nset_input_delay 0 [get_ports iccad_clk]\nset_input_delay 4 [get_ports data]\n"
    assert (
        constraints(sdc)
        == "set_input_transition 2 -rise [get_ports a]\nset_input_delay 4 [get_ports data]\n"
    )
    tech = routing_lef()
    assert tech.count("TYPE ROUTING") == 9 and tech.count(" DEFAULT") == 8


def test_unique_hierarchy_names():
    resolve = instance_resolver({"a.b", "a/b", "c.d[0]"})
    assert resolve("a/b") == "a/b"
    assert resolve(r"c/d\[0\]") == "c.d[0]"
    assert resolve(r"a\.b") is None


def test_study_schedule(tmp_path):
    args = parser().parse_args(["study", "train", "--data", "d", "--root", str(tmp_path)])
    plan = list(study.jobs(args))
    assert len(plan) == 3
    assert all(
        set(study.TRAIN).issubset(cmd) and not set(study.VALIDATION).intersection(cmd)
        for _, cmd in plan
    )
    args.stage = "evaluate"
    args.benchmark = "iccad2015"
    plan = list(study.jobs(args))
    assert len(plan) == 24 and len({p for p, _ in plan}) == 24
    assert sum("--initial" in cmd for _, cmd in plan) == 12


def test_first_and_selected_have_distinct_denominators(tmp_path):
    args = parser().parse_args(
        [
            "study",
            "report",
            "--root",
            str(tmp_path),
            "--designs",
            "example",
            "--modes",
            "direct",
            "--seeds",
            "1",
            "2",
            "3",
            "4",
        ]
    )
    for seed in (1, 2, 3):
        folder = study.destination(args, "example", "direct", seed)
        folder.mkdir(parents=True)
        scores = dict.fromkeys(study.METRICS, seed)
        row = {
            "benchmark": "chipbench",
            "mode": "direct",
            "first": scores if seed == 1 else None,
            "selected": scores if seed <= 2 else None,
            "calls": 2,
            "failed_calls": min(seed - 1, 2),
        }
        (folder / "summary.json").write_text(json.dumps(row))
    first, selected = study.report(args)
    assert first["successful"] == 1 and first["failed"] == 2 and first["missing"] == 1
    assert first["wns_sd"] is None
    assert selected["successful"] == 2 and selected["failed"] == 1 and selected["missing"] == 1
    assert selected["tns_mean"] == 1.5 and selected["tns_sd"] == pytest.approx(0.5**0.5)
    assert (tmp_path / "chipbench/per_seed.csv").is_file()


def test_public_floorplan_preserves_hard_constraints():
    raw = """BLOCKAGES 3 ;
- PLACEMENT + SOFT RECT ( 0 0 ) ( 20 20 ) ;
- PLACEMENT RECT ( 40 0 ) ( 45 15 ) ;
- LAYER metal2 RECT ( 40 0 ) ( 45 15 ) ;
END BLOCKAGES
"""
    cleaned = remove_soft_blockages(raw)
    assert "BLOCKAGES 2" in cleaned and "SOFT" not in cleaned
    assert "metal2" in cleaned and "PLACEMENT RECT" in cleaned


def test_all_training_designs_receive_the_full_budget(tmp_path):
    command = parser()
    args = command.parse_args(["study", "train", "--root", str(tmp_path), "--data", "d"])
    default = command.parse_args(["train", "--data", "d", "--output", "out"])
    total = 0
    for _, call in study.jobs(args):
        fit = command.parse_args(list(map(str, call[3:])))
        assert tuple(fit.designs) == tuple(default.designs) == study.TRAIN
        assert set(fit.designs).isdisjoint(
            study.TEST["chipbench"] + study.TEST["iccad2015"] + study.VALIDATION
        )
        assert len(set(fit.designs)) == 12
        assert fit.budget == default.budget == 40
        assert len(fit.designs) * fit.budget == 480
        total += len(fit.designs) * fit.budget
    assert total == 1440


def test_budget_preserves_failed_and_shifted_call_positions(tmp_path):
    from scoreplace.evaluation.budget import saturation, volume

    z = np.array([[0.0, 0.5], [0.5, 0.0], [0.7, 0.8]])
    assert volume(z, 1) == pytest.approx(0.75)
    folder = tmp_path / "train-1" / "ethernet"
    folder.mkdir(parents=True)
    attempts = [{"call": i, "status": "failed" if i == 3 else "ok"} for i in range(1, 9)]
    (folder / "attempts.jsonl").write_text("\n".join(map(json.dumps, attempts)))
    archive = {
        "history": [
            {"call": 1, "objectives": [2, 2, 2, 0]},
            {"call": 5, "objectives": [1, 1, 1, 0]},
        ],
        "replay": [{"call": 1}, {"call": 5}],
    }
    (folder / "archive.json").write_text(json.dumps(archive))
    rows, curve = saturation(tmp_path, ["ethernet"], [1], limits=(4, 8))
    assert [r["archive_size"] for r in rows] == [1, 2]
    assert 0 < curve[0]["mean_relative_hv"] < 0.9 and curve[1]["mean_relative_hv"] == 1


def test_procedural_runs_use_independent_draws(tmp_path):
    args = parser().parse_args(
        [
            "study",
            "evaluate",
            "--root",
            str(tmp_path),
            "--designs",
            "one",
            "--modes",
            "direct",
            "--seeds",
            "2001",
            "2101",
            "--data",
            "d",
            "--options",
            "--ablation",
            "procedural",
        ]
    )
    assert [cmd[cmd.index("--seed") + 1] for _, cmd in study.jobs(args)] == [2001, 2101]
