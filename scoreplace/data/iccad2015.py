"""Convert ICCAD2015 flat Verilog and placement DEF into one connected floorplan."""

import re
from collections import defaultdict
from shutil import copyfile

from ..config import FLOWS
from .lefdef import location, records


def connectivity(verilog):
    nets = defaultdict(list)
    # Contest netlists contain one flat module and scalar named pin connections.
    connection = re.compile(r"\.(\w+)\s*\(\s*(\w+)\s*\)")
    with verilog.open() as f:
        fields = []
        for line in f:
            line = line.partition("//")[0].strip()
            if not line:
                continue
            fields.append(line)
            if ";" not in line:
                continue
            statement = " ".join(fields)
            fields = []
            if statement.split()[0] in ("module", "wire", "input", "output", "inout"):
                continue
            inst = re.fullmatch(r"\w+\s+(\w+)\s*\((.*)\)\s*;", statement)
            if not inst or connection.sub("", inst[2]).replace(",", "").strip():
                raise ValueError(f"Expected flat named connections: {statement[:80]}")
            for pin, net in connection.findall(inst[2]):
                nets[net].append(f"( {inst[1]} {pin} )")
    if not nets:
        raise ValueError("No Verilog connectivity")
    return nets


def align_ports(path):
    """Map point terminals to distinct metal5 tracks on the same die."""
    tracks = {}
    with path.open() as f:
        for line in f:
            if line.startswith("DIEAREA"):
                x0, y0, x1, y1 = map(int, re.findall(r"-?\d+", line))
            if line.startswith("TRACKS ") and "LAYER metal5 " in line:
                fields = line.split()
                tracks[fields[1]] = tuple(int(fields[j]) for j in (2, 4, 6))
            if line.startswith("COMPONENTS "):
                break
    ox, nx, sx = tracks["X"]
    oy, ny, sy = tracks["Y"]
    used = set()
    positions = {}
    for pin in sorted(records(path, "PINS")):
        name = pin.split()[1]
        x, y = location(pin)
        ix, iy = round((x - ox) / sx), round((y - oy) / sy)
        for r in (2, 5, 12, 25, 50):
            choices = []
            for i in range(max(ix - r, 0), min(ix + r + 1, nx)):
                px = ox + i * sx
                if not x0 + 400 <= px <= x1 - 400:
                    continue
                for j in range(max(iy - r, 0), min(iy + r + 1, ny)):
                    py = oy + j * sy
                    if y0 + 400 <= py <= y1 - 400 and (i, j) not in used:
                        choices.append(((px - x) ** 2 + (py - y) ** 2, i, j, px, py))
            if choices:
                break
        if not choices:
            raise ValueError(f"No metal5 track near port {name}")
        _, i, j, px, py = min(choices)
        used.update((a, b) for a in range(i - 1, i + 2) for b in range(j - 1, j + 2))
        positions[name] = (px, py)
    return positions


def connect(source, verilog, destination):
    ports = align_ports(source)
    nets = connectivity(verilog)
    with source.open() as src, destination.open("w") as dst:
        for line in src:
            dst.write(line)
            if line.startswith("PINS "):
                break
        for pin in records(source, "PINS"):
            name = pin.split()[1]
            net = re.search(r"\+\s*NET\s+(\S+)", pin)[1]
            if net not in nets:
                raise ValueError(f"Disconnected port {name}")
            nets[net].append(f"( PIN {name} )")
            px, py = ports[name]
            dst.write(
                pin.split("+ FIXED")[0].rstrip() + f" + FIXED ( {px} {py} ) N "
                "+ LAYER metal5 ( -200 -200 ) ( 200 200 ) ;\n"
            )
        dst.write(f"END PINS\nNETS {len(nets)} ;\n")
        for name, pins in nets.items():
            dst.write(f"- {name} {' '.join(pins)} ;\n")
        dst.write("END NETS\nEND DESIGN\n")


def constraints(text):
    lines = []
    for line in text.splitlines():
        if line.startswith("set_input_transition"):
            line = re.sub(r"\s+-clock\s+\S+\s*$", "", line)
        if (
            line.startswith("set_input_delay")
            and "[get_ports iccad_clk]" in line
            and float(line.split()[1]) == 0
        ):
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def prepare(src, out, run):
    from .technology import routing_lef

    name = src.name
    cells = out / "cells.lef"
    lef = (src / f"{name}.lef").read_text()
    (out / "routing.lef").write_text(routing_lef())
    body = lef[lef.index("MACRO ") :]
    if "END LIBRARY" not in body:
        body += "\nEND LIBRARY\n"
    cells.write_text(routing_lef().split("MANUFACTURINGGRID")[0] + body)
    early = (
        (src / f"{name}_Early.lib")
        .read_text()
        .replace('library ("contest")', 'library ("contest_early")')
    )
    (out / "early.lib").write_text(early)
    late = src / f"{name}_Late.lib"
    (out / "design.sdc").write_text(constraints((src / f"{name}.sdc").read_text()))
    connect(src / f"{name}.def", src / f"{name}.v", out / "design.def")
    run(
        "floorplan",
        f"""read_lef -tech -library routing.lef
read_lef -library cells.lef
read_liberty {{{late}}}
read_def design.def
read_sdc design.sdc
write_db floorplan.odb
""",
    )
    (out / "setup.tcl").write_text(f"""set root $::env(SCOREPLACE_DESIGN)
read_liberty -max {{{late}}}
read_liberty -min $root/early.lib
read_db $root/floorplan.odb
read_sdc $root/design.sdc
source $root/contest.tcl
""")

    for script in ("contest.tcl", "route.tcl"):
        copyfile(FLOWS / "iccad2015" / script, out / script)
    return [cells]
