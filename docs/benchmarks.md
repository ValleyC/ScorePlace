# Preparing benchmark designs

Run preparation once for each circuit on Linux. Use a directory named after
the circuit for both the input and output. Choose a new output directory.
OpenROAD needs OpenRCX and the Tcl interface. Graph construction uses the
`shmetis` binary from hMETIS 1.5. Pass `--openroad` or `--shmetis` to select
an executable outside PATH.

The Linux ChiPBench setup was tested with OpenROAD 26Q1-1931, Python 3.10.12,
NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, PyTorch 2.11.0 and PyG 2.8.1.

## Preparing a split

The [preparation script](../scripts/prepare_designs.py) reads design names from
the [study configuration](../configs/study.json). Run it from the repository
root after installation. Set the dataset paths as described below. Choose either
this script or the individual preparation commands for each design.

```sh
for split in train validation chipbench
do
    python scripts/prepare_designs.py "$split" --source "$CHIPBENCH_D/data" \
      --flow "$FLOW" --output "$DATA" || exit 1
done
python scripts/prepare_designs.py iccad2015 --source "$ICCAD" --output "$DATA"
python tools/inspect_graph.py "$DATA"/*/graph.npz
```

The [inspection tool](../tools/inspect_graph.py) writes a CSV summary of graph
sizes, core dimensions and macro area as a percentage of the core.
For a repeat run, add `--partitions "$PREVIOUS_DATA"` to reuse
`$PREVIOUS_DATA/<design>/clusters.txt` for every design in the split.

## ChiPBench

Use the [ChiPBench-D release](https://huggingface.co/datasets/MIRA-Lab/ChiPBench-D)
and the Nangate45 platform in [ChiPBench](https://github.com/MIRALab-USTC/ChiPBench).
Set `CHIPBENCH_D` to the dataset root, `FLOW` to the flow directory containing
`platforms/nangate45`, and `DATA` to the destination for the prepared designs.
The platform provides `setRC.tcl` and `rcx_patterns.rules`.

```sh
for d in ethernet VeriGPU isa_npu mor1kx vga_lcd ariane81 bp_fe38 bp_be12 \
         bp68 bp_multi bp_multi57 swerv_wrapper43 dft68 or1200 \
         ariane133 ariane136 bp bp_be bp_fe swerv_wrapper
do
    scoreplace prepare --benchmark chipbench \
      --source "$CHIPBENCH_D/data/$d" --flow "$FLOW" --output "$DATA/$d" || exit 1
done
```

The [reader](../scoreplace/data/chipbench.py) accepts two source layouts.

| Input | ChiPBench-D | Split floorplan and flow |
| --- | --- | --- |
| Floorplan | `def/pre_place.def` | `def/floorplan_unplaced.def` |
| Technology | `lef/NangateOpenCellLibrary.tech.lef` | `lef/tech.lef` |
| Standard cells | `lef/NangateOpenCellLibrary.macro.mod.lef` | `lef/cells.lef` |
| Macros | Additional LEFs under `lef/` | Additional LEFs under `lef/` |
| Timing | `constraint.sdc` and `lib/*.lib` | SDC and Liberty files in the flow tree |

If both floorplans exist, the unplaced floorplan takes precedence. Preparation
removes soft placement hints from `pre_place.def`. Each macro library shares
its stem with the corresponding LEF. Local libraries and constraints take
precedence over flow defaults.

Only port geometry comes from `def/macro_placed.def` or a specified
`--io-def`. If no donor is available, the floorplan needs placed ports.
For `bp_fe` the adapter can place missing ports on metal5 and metal6.
Movable instances start unplaced in orientation N.

Use the same input release across comparisons. Different synthesis runs can
change cell counts, connectivity and even the die dimensions for a design
with the same name.

### Nangate45 flow

| Setting | Value |
| --- | --- |
| Global placement density | 0.80 on isa_npu, 0.60 otherwise |
| Signal layers | metal2–metal10 |
| Clock layers | metal4–metal10 |
| Global routing layer adjustment | 0.50 on metal2–metal3, 0.25 on metal4–metal10 |
| Timing corner | Typical |
| Detailed extraction | OpenRCX with Nangate45 rules |

On Nangate45, the DEF metal2 tracks and each macro's width determine its horizontal
grid. Whole-site widths align both edges to tracks. For fractional widths, the grid
balances the clearances to the two exterior tracks when both fit. The 0.19 µm pitch
preserves this alignment during spacing and the one-site shift.
Standard cells stay on their row sites. The flow legalizes them before and after clock tree synthesis.
Global routing uses propagated clocks. [OpenROAD evaluation](../flows/openroad.tcl)
keeps the placed macros fixed. For flat DEFs, [SPEF readback](../flows/spef.tcl)
uses a separate hierarchy delimiter so that slashes in instance and net names stay literal.
The reader sets the SPEF divider and OpenSTA hierarchy separator together.
It resolves escaped bus brackets against the database before reading the RC values.

### Checking a routing installation

Use the prepared `or1200` and `bp_fe` designs to exercise both fractional and
whole-site macro widths. The following commands route one procedural placement
per design. To rebuild either design from the same partition, add
`--partition "$PREVIOUS_DATA/$d/clusters.txt"` to the preparation command.

```sh
for d in or1200 bp_fe
do
    scoreplace evaluate --design "$DATA/$d" --benchmark chipbench \
      --device cpu --ablation procedural --seed 2001 --candidates 1 \
      --budget 1 --workers 1 --threads 8 --save-db --output "$OUT/check/$d" || exit 1
    scoreplace retime --design "$DATA/$d" --route "$OUT/check/$d/candidate-00001" \
      --output "$OUT/replay/$d" || exit 1
done
```

In each `summary.json`, expect one routed candidate and zero failed calls.
Compare the selected WNS and TNS with `timing.json` in the replay directory.
Both reports use ns for ChiPBench. The candidate's `openroad.log` contains
`SCOREPLACE_ANNOTATION` with the counts of connected and partially unannotated
drivers. Both must be zero. Unconnected outputs can appear in `annotation.rpt`.
Unresolved SPEF names, incomplete annotation or a routing violation fail the call.

## ICCAD2015

Set `ICCAD` to the directory of contest designs. For a design named `superblue7`,
the source directory contains `superblue7.def`, `superblue7.lef`, `superblue7.v`,
`superblue7.sdc`, `superblue7_Early.lib` and `superblue7_Late.lib`.

```sh
for d in superblue7 superblue10 superblue16 superblue18
do
    scoreplace prepare --benchmark iccad2015 \
      --source "$ICCAD/$d" --output "$DATA/$d" || exit 1
done
```

The [contest adapter](../scoreplace/data/iccad2015.py) joins the placement
DEF to the flat Verilog netlist by instance and pin name. It places I/O shapes
on separate metal5 tracks. Connected BLOCKs are movable. Physical filler masters
ending in `_0`, fixed standard cells and row gaps occupy blocked sites.

The [routing model](../scoreplace/data/technology.py) uses nine metal
layers at 2,000 database units per micrometer. Global placement uses density
0.79. The [clock and RC setup](../flows/iccad2015/contest.tcl) loads
the early and late libraries, propagates the supplied local clock network and
sets zero delay and transition only at the common clock root. The SDC adapter
drops the unsupported clock qualifier on input transitions and the zero input
delay on the clock port. Detailed extraction uses LEF RC values. Use the same
routing model and clock convention for every placer in a comparison.

## Graph and placement files

The [graph builder](../scoreplace/data/graph.py) partitions the hypergraph
with one vertex per DEF instance or terminal and one hyperedge per connected net.
It assigns a separate node to each macro and port. The default 256 cell clusters
use area-equivalent square sizes. Each connection crossing node boundaries
contributes directed edges in both directions. Macro pin offsets use the area
centroid of the LEF rectangles. Training maps routed data nets by name.

The partitioner can give different results across invocations. Reuse the same
prepared design for every seed. To build the same graph again, supply the saved
`clusters.txt` with `--partition` and use the same DEF component order, port order
and cluster count. The partition lists one zero-based ID per vertex, components
first. This option also works without a local partitioner.

| Output | Use |
| --- | --- |
| `graph.npz` | Model input in the [graph format](../README.md#design-inputs) |
| `clusters.txt` | Reusable partition |
| `design.def`, `floorplan.odb` | Connected floorplan and OpenROAD database |
| `setup.tcl`, `route.tcl` | Technology inputs and the shared placement and routing steps |
| `floorplan.log` | OpenROAD import diagnostics |

Keep the input libraries and technology files at the paths used during preparation.
Add the external placement as `dreamplace.def` or supply a macro CSV for refinement.
Only the lower-left coordinates are imported. Use matching macro sizes and orientations.
