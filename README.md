# ScorePlace

**Physical-Feedback Score-Based Diffusion for Timing-Aware Chip Placement**<br>
[Ruogu Chen](https://orcid.org/0009-0009-1114-824X) and [Jie Han](https://orcid.org/0000-0002-8849-4994) · University of Alberta<br>
**Accepted to [DATE 2027](https://www.date-conference.com/)** · Dresden, Germany

ScorePlace generates macro placements and refines layouts from other placers.
It learns from placements it creates on the training circuits. At inference, the
same frozen model handles both tasks without timing feedback from the new design.

## Method

1. **Geometry pretraining.** [Build legal starts](scoreplace/placement/initialization.py) with
   large macros placed first and a preference for boundary sites. For each start,
   [estimate standard-cell cluster locations](scoreplace/training/geometry.py), try eight
   moves or swaps, and repeat from the best feasible layout. Relative reductions
   in HPWL, mean demand in the busiest 10% of bins and density overflow receive
   weights of 0.5, 0.3 and 0.2. Keep the start when no variant improves the score.
2. **Physical-feedback archive.** Sample multiple layouts per start. Select a pair
   from the same start and [measure](flows/openroad.tcl) each at its nominal
   location and after a one-site shift to the right. Global routing and setup
   analysis provide WNS, TNS, wirelength, overflow and critical data nets.
3. **Preference-enhanced score learning.** The [archive](scoreplace/training/archive.py)
   weights nominal layouts by Pareto rank and crowding. A [paired loss](scoreplace/training/preference.py)
   rewards improvements in the velocity-error margin over the model frozen at
   the beginning of the round. All layers of the online model are updated.
4. **Frozen inference.** [Generate or refine](scoreplace/diffusion/sampling.py) macro
   coordinates with the path features set to zero. Apply row alignment and
   [channel spacing](scoreplace/placement/spacing.py) before physical evaluation.

## Getting started

Install with Python 3.10 or newer. Use [OpenROAD](https://github.com/The-OpenROAD-Project/OpenROAD)
with OpenRCX for physical feedback and evaluation, and put the hMETIS
`shmetis` executable on your PATH for graph construction. The
[ChiPBench flow check](docs/benchmarks.md#checking-a-routing-installation)
uses OpenROAD 26Q1-1931 and runs without trained weights.

```sh
python -m pip install .
scoreplace --help
```

Start with the `data/ethernet` directory from [ChiPBench-D](https://huggingface.co/datasets/MIRA-Lab/ChiPBench-D)
and the `flow` directory from [ChiPBench](https://github.com/MIRALab-USTC/ChiPBench).
Set `CHIPBENCH_D` and `FLOW` to your local paths. Keep prepared designs and run
directories outside the source tree.

```sh
DATA="$HOME/scoreplace-data"
OUT="$HOME/scoreplace-runs"
scoreplace prepare --benchmark chipbench --source "$CHIPBENCH_D/data/ethernet" \
  --flow "$FLOW" --output "$DATA/ethernet"

scoreplace train --data "$DATA" --designs ethernet --output "$OUT/example" \
  --geometry-starts 8 --geometry-epochs 1 --pool-size 6 --updates 5 --budget 8

scoreplace place --graph "$DATA/ethernet/graph.npz" \
  --weights "$OUT/example/model.pt" --output "$OUT/ethernet.csv"
scoreplace plot --graph "$DATA/ethernet/graph.npz" \
  --layout "$OUT/ethernet.csv" --output "$OUT/ethernet.svg"
```

This short run exercises two physical feedback rounds on one design.
The SVG shows movable macros in gold and fixed obstacles in gray.

[Prepare ChiPBench and ICCAD2015 designs](docs/benchmarks.md) ·
[Run the multi-seed study and ablations](docs/experiments.md)

## Source guide

| Component | Entry points |
| --- | --- |
| Circuit graphs | [Graph construction](scoreplace/data/graph.py) and [clustering](scoreplace/data/clustering.py) |
| Placement | [Initialization](scoreplace/placement/initialization.py), [legalization](scoreplace/placement/legalization.py) and [spacing](scoreplace/placement/spacing.py) |
| Network | [Denoiser](scoreplace/models/denoiser.py) and [graph attention](scoreplace/models/graph_attention.py) |
| Diffusion | [Noise schedule](scoreplace/diffusion/schedule.py), [objectives](scoreplace/diffusion/objectives.py) and [sampling](scoreplace/diffusion/sampling.py) |
| Training | [Training loop](scoreplace/training/trainer.py), [archive](scoreplace/training/archive.py) and [preference loss](scoreplace/training/preference.py) |
| Evaluation | [OpenROAD interface](scoreplace/evaluation/openroad.py), [timing](scoreplace/evaluation/timing.py) and [selection](scoreplace/evaluation/selection.py) |
| Physical flows | [ChiPBench](flows/chipbench) and [ICCAD2015](flows/iccad2015) |
| Experiments | [Study settings](configs/study.json), [split preparation](scripts/prepare_designs.py) and [graph inspection](tools/inspect_graph.py) |

## Training

Prepare the [12 training circuits](docs/experiments.md#main-study) once and share their
graphs across model seeds. Geometry pretraining and physical feedback use the same set.

```sh
scoreplace train --data "$DATA" --seed 1001 --budget 40 --output "$OUT/train-1001"
```

Training starts from random weights. The denoiser has two graph blocks of two
layers each, with width 256 and four attention heads. The geometric stage fits
velocity targets on displacements from the legal start, scaled by dividing by
0.2. The defaults for this stage are 4,096 starts per circuit and eight passes
over the targets. Set `--geometry-starts` and `--geometry-epochs` to change them.
Use `--geometry-workers` to build the targets in parallel on CPUs. This stage
does not call OpenROAD.

CUDA training packs the graphs of a minibatch into one forward pass in both
training stages. Each layout keeps its own attention context and loss weight.
The default precision is FP32. On a BF16-capable GPU, `--precision bf16` uses
mixed precision for global attention and feed-forward layers. Use
`--batch-mode serial` to process one layout at a time.

### Selecting measurements

Each round adds model samples from a fresh start to a per-design candidate bank.
[Acquisition](scoreplace/training/acquisition.py) starts near the ideal point and uses
Pareto-maximin in path-weighted HPWL, macro HPWL and density variance. Unused
draws remain available for subsequent rounds. The second draw must share the
first draw's start.

Two more features, boundary fraction and peak bin utilization, enter a Gaussian
process for each routed objective. With enough measurements, leave-one-out
validation compares the refitted models against the training-fold mean. A
one-sided test at 5% enables expected hypervolume improvement with a deterministic
Sobol sequence when the models reduce normalized prediction error. Otherwise
selection continues with Pareto-maximin.

Each pair uses four calls per circuit, including failures. The default budget
of 40 calls per circuit gives ten feedback rounds and up to 480 calls per model
across the 12 training circuits. Only the two nominal layouts in each pair can
enter the archive. Training uses `--workers auto` to schedule up to ten
concurrent OpenROAD calls subject to CPU and memory availability. Set
`--workers N` to lower this limit and `--threads` to set threads per process.

### Learning from the archive

Valid nominal measurements enter the acquisition history. Those with mapped data
nets also enter the training archive. The first Pareto front supplies crowding-
weighted net criticality. Each node receives its maximum incident pin weight, and
the design token receives the mean and standard deviation of the net weights.
Path conditioning is dropped with probability 0.1 during training.

Each round uses 500 Adam updates across the training circuits at a learning rate
of 3 × 10⁻⁵ with up to eight records per batch. Sample a circuit and a record
uniformly, then multiply the noise prediction loss by the archive size times
the record's normalized weight. The noise estimate is recovered from velocity
as $\hat{\epsilon}=\sigma_t x_t+\alpha_t v_\theta$.

For each timing metric, compare the two nominal-to-shifted ranges. Disjoint
ranges give a signed gap divided by their combined span. Overlapping ranges
give zero. Combine WNS and TNS votes with weights 1 and 2. Conflicting votes
or an incomplete pair give no preference. Both layouts use the same diffusion
time and noise for the online and frozen networks. When no pair in the current
round has a preference, training uses the archive loss alone.

The run directory holds `geometry.pt`, round weights, final weights in
`model.pt`, and each circuit's measurements and archive.

## Generation and refinement

Both modes use the same frozen weights with no timing inputs on unseen circuits.
[Direct generation](scoreplace/diffusion/sampling.py) uses 20 ancestral steps. Refinement projects the
supplied layout to a legal start and adds noise to its scaled displacement at
$t_s=0.35$ (`--start-level`). It takes eight posterior-mean steps. Both apply
geometry correction before the first network call and after every reverse step,
then legalize the positions and enforce channel spacing.

```sh
DESIGN="$DATA/ariane133"
WEIGHTS="$OUT/train-1001/model.pt"
DP4="$DESIGN/dreamplace.def"

scoreplace place --graph "$DESIGN/graph.npz" --weights "$WEIGHTS" \
  --output "$OUT/direct.csv"

scoreplace refine --graph "$DESIGN/graph.npz" --weights "$WEIGHTS" \
  --initial "$DP4" --output "$OUT/refined.csv"
```

For the DREAMPlace 4.0 → ScorePlace mode, supply the native DREAMPlace placement.
The [reader](scoreplace/data/layout.py) matches macro instance names and converts DEF database
units to micrometers. A macro CSV with `instance,x_um,y_um` is also accepted. Coordinates
are lower-left positions. Use the same origin, dimensions and orientations as the design.

## Post-route selection

```sh
scoreplace evaluate --design "$DESIGN" --weights "$WEIGHTS" --benchmark chipbench \
  --candidates 16 --budget 16 --seed 2001 --output "$OUT/eval-direct"

scoreplace evaluate --design "$DESIGN" --weights "$WEIGHTS" --benchmark chipbench \
  --initial "$DP4" --candidates 16 --budget 16 --seed 2001 --output "$OUT/eval-refine"
```

The default caps are 16 draws and 16 physical calls per design, model and mode.
Draws use consecutive seeds starting at `--seed`. Pareto-maximin orders feasible draws by macro net
half-perimeter wire length and bin utilization variance, measured before spacing.
OpenROAD evaluates the final spaced coordinates. Rejections before dispatch consume only a draw. Every
dispatched call consumes physical budget, including failures.

[OpenROAD](flows/openroad.tcl) places and legalizes cells, synthesizes the ChiPBench clock tree
and runs global routing. ICCAD2015 uses the supplied local clock buffers.
Evaluation continues through detailed routing, parasitic
extraction, SPEF readback and setup timing analysis. Congestion uses total routing demand
divided by total capacity from the global routing resource report.

| `--benchmark` | Timing libraries | WNS | TNS | rWL |
| --- | --- | --- | --- | --- |
| `chipbench` | Nangate45 typical | ns | ns | 10⁶ µm |
| `iccad2015` | ICCAD2015 early and late | 10³ ps | 10⁶ ps | 10⁶ µm |

The benchmark flag selects reporting units. The design setup loads the corresponding
libraries and SDC. The [selector](scoreplace/evaluation/selection.py) min-max normalizes −WNS, −TNS,
rWL and congestion over successful calls, mapping constant objectives to zero.
On the nondominated front, it minimizes the largest normalized objective, breaking
ties by the sum and then dispatch order. All four metrics come from the same placement.

`attempts.jsonl` records each outcome. `summary.json` reports the first preregistered
draw and the selected candidate separately. A failed first draw stays failed.
With no successful evaluation the run fails. Otherwise `selected.csv` contains the
chosen macro locations.

Use [fixed-layout evaluation](docs/experiments.md#fixed-macro-placements) to
score external macro coordinates directly. Add `--save-db` to retain the routed
database for [timing replay](docs/experiments.md#timing-replay) with `scoreplace retime`.

### Evaluation protocol

Train independent models with seeds 1001, 1002 and 1003. Reserve dft68 and
or1200 for validation. The ChiPBench tests use held-out designs from the Ariane,
BlackParrot and SweRV families. ICCAD2015 tests cross-family transfer on
Superblue7, Superblue10, Superblue16 and Superblue18.
For each held-out design, evaluate each model in both modes using draw seeds
2001 through 2016. Report first draws, failures and selected placements separately.
Compute means and sample standard deviations across models for each design and mode.

## Design inputs

[Preparation](scoreplace/data) produces `graph.npz`, `floorplan.odb`, `setup.tcl`
and `route.tcl`. To supply a custom graph, use macros, fixed ports and 256 standard-cell
connectivity clusters. Omit movable reference coordinates. Cluster centers stay at normalized zero.
Normalize each die axis to [−1, 1] and scale sizes and pin offsets by two divided by
the corresponding die span.

| Array | Shape | Contents |
| --- | --- | --- |
| `die`, `core` | 2 × 2 each | Lower and upper corners in µm |
| `pitch` | 2 | Site width and row height in µm, anchored at the core origin |
| `macro_offset_x` | scalar | Horizontal reference for the macro grid in µm from the core origin. ChiPBench uses the metal2 track offset. |
| `obstacles` | B × 4 | Optional obstructions and row gaps in µm, ordered xMin, yMin, xMax, yMax |
| `sizes` | N × 2 | Normalized node widths and heights |
| `ports`, `anchor` | N, N × 2 | Boolean port mask and normalized port centers |
| `macros`, `names` | M, M | Movable node indices and instance names in matching order |
| `edges`, `pins` | 2 × E, E × 4 | Directed endpoints and both pin offsets per edge |
| `nets` | E | Original net ID for each directed edge |
| `net_names` | K | Net names indexed by integer ID for mapping data paths and filtering clock and reset nets |
| `halo_um` | scalar | Optional per-side macro clearance in µm |

For training, preserve OpenROAD net names in `net_names` or use string IDs
in `nets`. The timing reader takes one worst setup path per violating endpoint
and maps data nets on the path to the compact graph. Temporary cluster positions
used to score geometric targets never replace the denoiser's fixed cluster anchors.

Use `--halo` to override the design clearance. Without an explicit value, the
defaults are 2.5 µm for isa_npu, ethernet and mor1kx, 5 µm for VeriGPU, two row
heights for Superblue designs and 10 µm otherwise. The minimum macro-to-macro
channel is twice the per-side clearance.

For a custom technology, use `setup.tcl` to load a floorplan with placed ports,
timing libraries, SDC and RC parameters. Set routing layers and supply either
`rcx_rules` or OpenRCX `extraction_options`. The optional `route.tcl` defines
placement, clock handling and verbose global routing for both feedback and evaluation.
See the [benchmark recipes](docs/benchmarks.md) for the technology settings.

## Tests

```sh
python -m pip install '.[test]'
python -m pytest -q
```

## Citation

```bibtex
@inproceedings{chen2027scoreplace,
  author    = {Ruogu Chen and Jie Han},
  title     = {{ScorePlace}: Physical-Feedback Score-Based Diffusion for Timing-Aware Chip Placement},
  booktitle = {Design, Automation and Test in Europe Conference (DATE)},
  year      = {2027},
  note      = {Accepted}
}
```
