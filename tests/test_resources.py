import shutil
import subprocess
from pathlib import Path
from runpy import run_path

import pytest

from scoreplace import cli, study
from scoreplace.config import FLOWS
from scoreplace.data import chipbench

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("design,density", [("ethernet", "0.600"), ("isa_npu", "0.800")])
def test_chipbench_templates(tmp_path, design, density):
    source = tmp_path / design
    tech = tmp_path / "platforms/nangate45"
    output = tmp_path / "prepared"
    output.mkdir()
    for path in (
        source / "def/floorplan_unplaced.def",
        source / "constraint.sdc",
        source / "lef/tech.lef",
        source / "lef/cells.lef",
        tech / "lib/NangateOpenCellLibrary_typical.lib",
        tech / "setRC.tcl",
        tech / "rcx_patterns.rules",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    scripts = {}
    chipbench.prepare(source, tmp_path, output, scripts.__setitem__, None)
    assert "write_db floorplan.odb" in scripts["floorplan"]
    setup = (output / "setup.tcl").read_text()
    assert str(source / "constraint.sdc") in setup and str(tech) in setup
    route = (output / "route.tcl").read_text()
    assert f"global_placement -density {density}" in route
    assert "@" not in setup + route


def test_openroad_resources():
    assert "report_tns" in (FLOWS / "openroad.tcl").read_text()
    assert "global_route" in (FLOWS / "iccad2015/route.tcl").read_text()
    assert "scoreplace_clock" in (FLOWS / "iccad2015/contest.tcl").read_text()


@pytest.mark.skipif(not shutil.which("tclsh"), reason="Requires Tcl")
@pytest.mark.parametrize("unmatched", [False, True])
def test_flat_spef_readback(tmp_path, unmatched):
    path = tmp_path / "routed.spef"
    raw = (
        b"*DIVIDER /\r\n*NAME_MAP\r\n*1 cpu/u[0]/ram\r\n"
        b"*2 a\\[1\\]\r\n*3 b\\[1\\]\r\n*D_NET *2 0.02\r\n*CAP\r\n1 *1:A 0.02\r\n"
    )
    path.write_bytes(raw)
    script = tmp_path / "test.tcl"
    script.write_text(
        r"""
source [lindex $argv 0]
namespace eval ord {proc get_db_block {} {return block}}
proc block {method args} {
    if {$method eq "getModInsts"} {return {}}
    if {$method eq "findNet" && [lindex $args 0] in {{a[1]} {b\[1\]}}} {return net}
    return NULL
}
proc tee {flag name cmd} {
    upvar 1 $name messages
    set messages [uplevel 1 $cmd]
}
proc set_hierarchy_separator {value} {set ::hierarchy_separator $value}
proc read_spef {path} {
    puts $::hierarchy_separator
    if {[lindex $::argv 1]} {return "instance unknown not found"}
}
set_hierarchy_separator /
puts [catch {scoreplace_read_spef routed.spef}]
puts $::hierarchy_separator
"""
    )
    result = subprocess.run(
        ["tclsh", script, FLOWS / "spef.tcl", str(int(unmatched))],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert result.stdout.splitlines() == ["|", str(int(unmatched)), "/"]
    expected = raw.replace(b"*DIVIDER /", b"*DIVIDER |").replace(b"a\\[1\\]", b"a[1]  ")
    assert path.read_bytes() == expected


@pytest.mark.skipif(not shutil.which("tclsh"), reason="Requires Tcl")
def test_annotation_distinguishes_unloaded_and_connected_outputs(tmp_path):
    script = tmp_path / "annotation.tcl"
    script.write_text(
        r"""
source [lindex $argv 0]
proc block {method name} {
    if {$method eq "findInst" && $name eq "top/cpu"} {return cell}
    return NULL
}
proc cell {method pin} {if {$pin eq "Q"} {return term}; return NULL}
proc term {method} {return wire}
proc wire {method} {
    if {$method eq "getSigType"} {return SIGNAL}
    if {$method eq "getITerms"} {return $::pins}
    return {}
}
foreach {pins partial} {{q} 0 {q load} 0 {q} 1} {
    set fp [open annotation.rpt w]
    puts $fp "Found 1 unannotated drivers."
    puts $fp " top/cpu/Q"
    puts $fp "Found $partial partially unannotated drivers."
    close $fp
    puts "status [catch {scoreplace_check_annotation annotation.rpt block}]"
}
"""
    )
    result = subprocess.run(
        ["tclsh", script, FLOWS / "spef.tcl"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    status = [s for s in result.stdout.splitlines() if s.startswith("status")]
    assert status == ["status 0", "status 1", "status 1"]


@pytest.mark.parametrize("split", ["train", "validation", "chipbench", "iccad2015"])
def test_prepare_split(monkeypatch, split):
    calls = []
    parser = cli.parser()
    monkeypatch.setattr(cli, "main", lambda command: calls.append(parser.parse_args(command)))
    prepare = run_path(str(ROOT / "scripts/prepare_designs.py"))["main"]
    prepare([
        split, "--source", "raw", "--output", "out", "--flow", "flow", "--partitions", "previous"
    ])
    expected = {"train": study.TRAIN, "validation": study.VALIDATION, **study.TEST}[split]
    assert [c.output.name for c in calls] == list(expected)
    for c in calls:
        assert c.source.name == c.output.name
        assert c.partition == Path("previous") / c.source.name / "clusters.txt"
        assert c.benchmark == ("iccad2015" if split == "iccad2015" else "chipbench")
