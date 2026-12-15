"""ChiPBench DEFs paired with the Nangate45 platform and design libraries."""

import re

from ..config import FLOWS
from .lefdef import records

FLOW = FLOWS / "chipbench"


def replace_ports(source, donor):
    """Use the donor only for port shapes and positions. Keep the source net names."""
    shapes = {}
    shape = re.compile(
        r"\+\s*(?:PORT\b|LAYER\b).*?\+\s*(?:FIXED|PLACED)\s*\([^)]*\)\s*\w+", re.DOTALL
    )
    for pin in records(donor, "PINS"):
        match = shape.search(pin)
        if match:
            shapes[pin.split()[1].replace("\\", "")] = match[0]

    def move(match):
        name = match[1].replace("\\", "")
        geom = shapes.get(name) or shapes.get(name.removesuffix("[0]"))
        if not geom:
            raise ValueError(f"No pin geometry for {name} in {donor}")
        return f"- {match[1]} {shape.sub('', match[2]).strip()} {geom} ;"

    section = re.search(r"^PINS\s+\d+\s*;.*?^END PINS", source, re.MULTILINE | re.DOTALL)
    pins = re.sub(r"-\s+(\S+)\s+(.*?);", move, section[0], flags=re.DOTALL)
    return source[: section.start()] + pins + source[section.end() :]


def remove_soft_blockages(text):
    """Discard only soft placement hints from pre_place.def. Keep physical constraints."""

    def clean(section):
        entries = re.findall(r"^\s*-\s+.*?;", section[0], re.MULTILINE | re.DOTALL)
        keep = [
            entry.strip()
            for entry in entries
            if not re.match(r"-\s+PLACEMENT\s+\+\s+SOFT\b", entry.strip())
        ]
        if not keep:
            return ""
        return f"BLOCKAGES {len(keep)} ;\n" + "\n".join(keep) + "\nEND BLOCKAGES"

    return re.sub(
        r"^BLOCKAGES\s+\d+\s*;.*?^END BLOCKAGES", clean, text, flags=re.MULTILINE | re.DOTALL
    )


def prepare(src, flow, out, run, io_def):
    design = src.name
    tech = flow / "platforms/nangate45"
    alias = {"bp_be": "bp_be_top", "bp_fe": "bp_fe_top", "bp": "black_parrot"}
    folder = flow / "designs/nangate45" / alias.get(design, design)
    sdc = folder / ("ariane.sdc" if design == "ariane133" else "constraint.sdc")
    lef = src / "lef"
    technology = lef / "tech.lef"
    standard = lef / "cells.lef"
    if not technology.exists():
        technology = lef / "NangateOpenCellLibrary.tech.lef"
        standard = lef / "NangateOpenCellLibrary.macro.mod.lef"
    macros = sorted(f for f in lef.glob("*.lef") if f not in (technology, standard))
    cells = [standard, *macros]
    if (src / "constraint.sdc").exists():
        sdc = src / "constraint.sdc"

    def liberty(name, default):
        local = src / "lib" / name
        return local if local.exists() else default / "lib" / name

    libs = [liberty("NangateOpenCellLibrary_typical.lib", tech)]
    for macro in macros:
        root = tech if macro.stem.startswith("fakeram") else folder
        libs.append(liberty(macro.with_suffix(".lib").name, root))
    for file in [technology, *cells, *libs, sdc, tech / "setRC.tcl", tech / "rcx_patterns.rules"]:
        if not file.is_file():
            raise FileNotFoundError(file)
    load = "".join(f"read_lef {{{file}}}\n" for file in [technology, *cells])
    timing = "".join(f"read_liberty {{{file}}}\n" for file in libs)
    floorplan = src / "def/floorplan_unplaced.def"
    if not floorplan.is_file():
        floorplan = src / "def/pre_place.def"
    donor = io_def or src / "def/macro_placed.def"
    if design == "bp_fe" and not donor.exists():
        run(
            "ports",
            load
            + f"read_def {{{floorplan}}}\n"
            + """
place_pins -hor_layers metal5 -ver_layers metal6 -exclude left:400-700 -exclude right:400-700 -exclude top:*
write_def io.def
""",
        )
        donor = out / "io.def"
    text = floorplan.read_text()
    if floorplan.name == "pre_place.def":
        text = remove_soft_blockages(text)
    if donor.exists() or io_def:
        text = replace_ports(text, donor)
    (out / "design.def").write_text(text)
    if design == "bp_multi":
        ports = {pin.split()[1] for pin in records(out / "design.def", "PINS")}

        def scalar(match):
            name = match[1]
            if name in ports and f"{name}[0]" not in ports:
                return "{" + name + "}"
            return match[0]

        adapted = re.sub(r"\{([^{}\s]+)\[0\]\}", scalar, sdc.read_text())
        sdc = out / "ports.sdc"
        sdc.write_text(adapted)
    run(
        "floorplan",
        load + timing + (FLOW / "floorplan.tcl").read_text(),
    )
    (out / "setup.tcl").write_text(
        timing
        + (FLOW / "setup.tcl").read_text().replace("@SDC@", str(sdc)).replace("@TECH@", str(tech))
    )
    density = 0.8 if design == "isa_npu" else 0.6
    (out / "route.tcl").write_text(
        (FLOW / "route.tcl").read_text().replace("@DENSITY@", f"{density:.3f}")
    )
    return cells
