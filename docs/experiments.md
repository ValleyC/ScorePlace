# Training and evaluation

Prepare designs with the [benchmark recipes](benchmarks.md). Set `DATA` to the
prepared design root and `OUT` to a fresh experiment root. Keep each experiment
in its own directory. Use the same prepared graphs and constraints for every seed.

The CLI reads the design splits, seeds, training schedule and sampling settings
from [study.json](../configs/study.json). To run a different configuration,
copy that file, edit the copy and set `SCOREPLACE_CONFIG` to its absolute path.
Command-line options override the corresponding settings. Each training round
allocates four calls per circuit, so `--budget` overrides the round count in
units of calls.

## Main study

All 12 training designs contribute to geometry pretraining, routing feedback,
archive learning and timing preferences. ChiPBench tests held-out designs in
families also seen during training. ICCAD2015 tests transfer across families.

| Stage | Designs |
| --- | --- |
| Geometry and physical feedback | ethernet, VeriGPU, isa_npu, mor1kx, vga_lcd, ariane81, bp_fe38, bp_be12, bp68, bp_multi, bp_multi57, swerv_wrapper43 |
| Validation | dft68, or1200 |
| ChiPBench test | ariane133, ariane136, bp, bp_be, bp_fe, swerv_wrapper |
| ICCAD2015 test | superblue7, superblue10, superblue16, superblue18 |

```sh
scoreplace study train --data "$DATA" --root "$OUT"
scoreplace study evaluate --data "$DATA" --root "$OUT" --benchmark chipbench
scoreplace study evaluate --data "$DATA" --root "$OUT" --benchmark iccad2015
```

To parallelize the geometric search, append `--options --geometry-workers 4`
to `study train`. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` in the
environment for single-threaded CPU workers. Seeds are drawn in circuit order,
and targets are collected in that order before shuffling. The random-network
initialization control runs on its original model device. The spacing solver
uses a 512-node search limit per separation band and a relative gap of 0.001.
Training uses `--batch-mode auto`, which packs graphs on CUDA and processes
individual examples on CPU. `--batch-mode packed` and `--batch-mode serial`
select either path explicitly. The sample order, per-layout reduction,
shared noise within pairs and optimizer step count are the same. The default
is `--precision fp32`. With `--precision bf16` on CUDA, global attention and
the feed-forward layers use mixed precision. Graph convolutions, losses,
parameters and Adam states stay in FP32. Sampling uses FP32 in both modes.

The training scheduler uses up to ten OpenROAD processes, each with
`--threads 8` by default. On Linux it reads CPU affinity, available memory
and cgroup v2 limits, reserves estimated peak memory per design and checks
free disk space before launch. `--workers N` caps the concurrent calls.
The trainer collects results in proposal order. A failed route still uses
one call. Detailed-route evaluation defaults to two workers.

After a successful call the training flow stores the endpoint report as
`paths.rpt.gz`. The evaluation flow stores the extracted wires as `routed.spef.gz`.

Training uses independent seeds 1001, 1002 and 1003. Each run starts from random
weights and writes `train-<seed>/model.pt`. Each of ten feedback rounds allocates
four post-GRT calls per circuit. The budget is 40 calls per circuit, 480 per model
and 1,440 across three seeds. Each round adds model samples to the candidate bank
and compares two layouts from a shared start. Their one-site shifts test whether
the timing order persists. All valid nominal records with mapped paths remain
in the archive. Failed routing calls consume their slots. If no pair is feasible,
the circuit keeps its unused calls for the next iteration.

Use the two validation designs for configuration choices before running the test
sets. To evaluate on validation alone, add `--designs dft68 or1200` and use the
ChiPBench benchmark. For the two evaluation modes, place a native DREAMPlace 4.0
DEF in each design directory as `dreamplace.def` or use `--initial-name dp4.csv`.
Use `--modes direct` to run the generator alone.

The launcher runs independent jobs sequentially. Pass extra options for the
individual command last. For example, this runs a single model in direct mode
on Ariane-133, with two OpenROAD workers.

```sh
scoreplace study evaluate --root "$OUT" --data "$DATA" --benchmark chipbench \
  --seeds 1001 --designs ariane133 --modes direct --options --workers 2 --threads 4
```

## Reading the results

Each result under `<benchmark>/<design>/<mode>/<seed>/` has an attempt log and a
summary. Evaluation uses draw seeds 2001 through 2016 by default. It records
infeasible draws and failed physical calls separately and never replaces them.
A failed first draw stays in the first-draw results even if another draw succeeds.

The study writes `per_seed.csv` and `summary.csv` under the benchmark directory.
To regenerate both tables without launching physical jobs, use the same design,
seed and mode lists as the evaluation.

```sh
scoreplace study report --root "$OUT" --benchmark chipbench
scoreplace study report --root "$OUT" --benchmark iccad2015
```

Each row identifies either the first draw or the selected placement. Report
planned, successful, unselected, failed and missing runs with each mean. Missing means no
completed summary was found. A run with no successful routing has no selected
placement. Means use available measurements and sample standard deviations
require two measurements. Empty cells indicate unavailable statistics.
Use the [benchmark units](../README.md#post-route-selection). Each metric in a
selected row comes from the same layout.

## Fixed macro placements

Evaluate the same macro coordinates used to initialize refinement. Supply a
DEF or a CSV with `instance,x_um,y_um` columns, using the prepared design's
macro sizes and orientations.

```sh
scoreplace evaluate --design "$DATA/bp_fe" --benchmark chipbench \
  --fixed-layout "$DATA/bp_fe/dreamplace.def" --save-db --output "$OUT/baseline"
```

This mode submits a single layout. It bypasses sampling, legalization and spacing.
OpenROAD rounds the supplied positions to database units, fixes the macros and
runs the same standard-cell placement, routing and timing flow as for model outputs.
The attempt is recorded even if routing fails.

### Comparing methods on the Nangate45 grid

For ChiPBench comparisons, pass `--align-macros` to every evaluation, including
the external baseline, direct generation and refinement. In `study evaluate`,
pass it after `--options`. The option applies the same width-dependent metal2
grid to each final layout. Already aligned macros stay in place. Only the
horizontal coordinate can change, by at most 0.095 µm. Equal-distance ties
favor the right site when it is free. If no such alignment fits, the draw is
recorded as infeasible. Keep the original inputs and use separate run
directories for raw and aligned comparisons.

```sh
scoreplace evaluate --design "$DATA/bp_fe" --benchmark chipbench \
  --fixed-layout "$DATA/bp_fe/dreamplace.def" --align-macros --output "$OUT/aligned-base"
scoreplace evaluate --design "$DATA/bp_fe" --benchmark chipbench \
  --weights "$WEIGHTS" --align-macros --output "$OUT/aligned-direct"
scoreplace evaluate --design "$DATA/bp_fe" --benchmark chipbench \
  --weights "$WEIGHTS" --initial "$DATA/bp_fe/dreamplace.def" \
  --align-macros --output "$OUT/aligned-refine"
```

## Timing replay

Use `--save-db` during evaluation to keep `routed.odb` alongside `routed.spef.gz` in
each completed route directory. This stores the placed cells, clock buffers and
wires needed to repeat setup timing. Use the original prepared design, libraries,
constraints and OpenROAD build.

```sh
scoreplace retime --design "$DATA/bp_fe" --route "$OUT/baseline/candidate-00001" \
  --output "$OUT/baseline-timing"
```

The command accepts compressed or plain `routed.spef`. It reads a private copy
and writes `openroad.log`,
`annotation.rpt` and `timing.json` in a new directory. The JSON reports WNS and
TNS in ns and the number of violating setup endpoints. With only macro coordinates
available, use `--fixed-layout` to run placement and routing again.

## Budget saturation

The single-call pilot measured coverage at eight-call intervals. The paired
study below uses the same intervals and counts both nominal and shifted calls.
Train two independent models on ethernet and mor1kx under the larger cap.
The analysis reads their call logs and archives, including the original
dispatch indices of retained records.

```sh
scoreplace study train --root "$OUT-budget" --data "$DATA" \
  --designs ethernet mor1kx --seeds 1001 1002 --options --budget 48
scoreplace study budget --root "$OUT-budget" --seeds 1001 1002
```

For each circuit the analysis fixes the objective ranges across all terminal
archives, maps each objective to [0, 1] and uses 1.1 in each reference
dimension. It integrates the dominated volume at eight-call intervals.
The analysis reports the first prefix reaching 90% of terminal hypervolume
on average. Failed calls and shifted repeats consume positions in the prefix.
Only retained nominal measurements contribute volume.

## Ablations

Use `--ablation` with the individual command or pass it after `--options`
in a study. Choose a separate output root for each training variant.

| Training option | Change |
| --- | --- |
| `no-preference` | Train with the archive loss alone after geometry pretraining. |
| `no-path` | Remove path conditioning from acquisition and denoising while retaining measured objectives. |
| `no-crowding` | Use only Pareto rank in the archive training mass. |
| `proxy-only` | Retain the geometric Pareto front and weight it by macro HPWL and density variance. Use two nominal proposals per round with no physical calls or timing labels. |
| `no-procedural` | Use a frozen copy of the initial random model to generate legal starts from zero anchors. |

```sh
scoreplace study train --root "$OUT-no-preference" --data "$DATA" \
  --options --ablation no-preference
scoreplace study evaluate --root "$OUT-no-preference" --data "$DATA" \
  --benchmark iccad2015 --designs superblue16 --modes direct
```

The following evaluation options operate on direct placements. The first two
use a trained model. The remaining controls run without model weights.

| Evaluation option | Proposal |
| --- | --- |
| `no-projection` | Omit geometry correction inside reverse diffusion. Keep final legalization and spacing. |
| `no-procedural` | Pair with the matching training variant. Set `--init-seed` to the training seed when using the individual command. |
| `procedural` | Evaluate independent legal starts. |
| `archive-search` | Start with an empty history. Update a quarter of the current best layout's macros in expectation from each fresh start. Evaluate sequentially. |
| `hpwl-gradient` | Take 20 projected Adam steps on HPWL before legalization. |
| `timing-gradient` | Apply the same steps to path-weighted HPWL. Supply a static CSV with columns `net,weight` using `--path-weights`. |

For procedural controls the batch launcher uses each value of `--seeds` as the
first draw seed. Use disjoint sequences such as `--seeds 2001 2101 2201`.
For the timing-gradient control record the source of the weights and count
any physical calls used to collect them in the comparison budget.

```sh
scoreplace evaluate --design "$DATA/superblue16" --benchmark iccad2015 \
  --ablation procedural --seed 2001 --output "$OUT-controls/procedural-2001"
```
