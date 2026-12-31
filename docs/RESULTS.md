# Front-page results

| Evidence | What was measured | What it can establish |
|---|---|---|
| Recording · [V2 replay](../VERIFICATION.md#replay-and-synthetic-checks) | On 19 November, three stationary blocks retained IDs B01–B03 across 60 replay updates using wrist and tripod. | The animation illustrates a split and continuity in that interval. |
| Recording · [height-map prototype](ITERATIONS.md#L8) | H2 gave 135 correct counts, six withheld splits and zero wrong counts in 141 frames of three touching blocks. On each withheld frame it flagged one group and gave no individual poses. Depth alone saw one region throughout. | A tuning recording, separate from the animation. The published summary gives counts, with no independent position or identity checks. |
| Synthetic test · [V3 outputs](evidence/synthetic.csv) | Six methods across nine rendered scenes. A painted stripe can trigger a false split. | Reproducible differences in how methods use the available views. |
| Synthetic integration test · [8 December ROS 2 handoff](WP3_TWIN_CONTRACT_AND_QUICKSTART.md#L96-L101) | The twin received 25 of 25 active observations in the WSL test on an Intel i7-1185G7. | Software delivery to a receiver. The test record does not pin the installed binaries or establish grasp performance. |
| Live lab · [11 December run](#camera-timing-and-scene-timing) | About 18 pose updates per second over 30 minutes, four track IDs, stationary blocks, simulated arm. | Track-set stability and camera-to-publish age on that setup. Views disagreed. |
| Recording · [Free Play choices](evidence/pulls.csv) | First choice agreed with the separate video labels on six of six pulls. Image change alone agreed on three at the same decision times. | Development agreement on one game. [How the ranking and inventory can fail](TOWER.md). |
| Recording · [still-image test](evidence/hole-totals.csv) | Zero of 17 visually labelled gap observations found. | A previously unseen row can defeat an apparently conservative reader. |
| Synthetic test and simulation · [hidden transfers](evidence/before-transfer.csv) | Earlier offline memories kept 10 positions after moving one of nine blocks. | A failure of inventory accounting during cover. |
| Simulation · [frozen source tracker](evidence/transfer-scores.csv) | Of 240 single pulls, 106 right, two wrong and 132 unanswered, including provisional answers. | New simulated scenes. The [landing check](TOWER.md#how-often-did-it-answer-on-new-simulated-moves) used separate development cases. |
| Recording · [Composite comparison](evidence/depth.csv) | Three depth builds each fitted no positions on the same 16 selected stable groups. | Part of a larger recording with some fitted positions. [What failed](FAILURES.md). |

## Stationary blocks and known gaps

V3 tracked two stationary wooden blocks in each of three clips recorded on 19 November. Both target IDs persisted within each clip, covering **171 of 171 paired wrist frames**. Across the six tracks, median XY distance from each track’s own median centre ranged from **0.22 to 0.49 mm**. The 95th percentiles ranged from **0.75 to 1.26 mm**. This measures repeatability in table coordinates.

| Reference gap | Paired frames | Median fitted gap | Difference |
|---|---:|---:|---:|
| 75 mm, clear gap | 66 | 77.25 mm | +2.25 mm |
| 100 mm, spacer in place | 46 | 96.74 mm | −3.26 mm |
| 100 mm, spacer removed | 59 | 104.71 mm | +4.71 mm |

I replayed the [wooden-block profile](../versions/v3/ros2_ws/src/wp3_live_perception/config/wooden_cubes_live.json) with `merged_corroborated` and frame skipping off. I estimated each gap by projecting the centre separation onto the mean face normal and subtracting half of each block’s mean fitted side. Square orientation is [ambiguous](../versions/v3/wp3_live/contract.py#L44-L48). Each clip repeats one setup. Absolute position in the robot base frame remains unmeasured.

## Three touching blocks

![Wrist and tripod views of three touching blocks, with a separate outline and track number for each](../media/wp3-three-touching-blocks.gif)

*Recorded lab footage. The [V2 replay](../VERIFICATION.md#replay-and-synthetic-checks) shows where the detector split the surface. This is a separate clip from the tuning result above.*

## Reproduce the synthetic table

Use [the README commands](../README.md#run-the-synthetic-demo). The [generator](../versions/v3/scripts/run_printed_jenga_suite.py#L163-L264) makes wrist and side views. The [checker](evidence/check.py) compares each output with the [case-by-case reference](evidence/synthetic.csv), ignoring timings.

| Method | Scored correct | Flagged split or heading | Scenes with an unresolved group |
|---|---:|---:|---:|
| `depth_only` | 4/9 | 0/9 | 6 |
| `astra_permissive` | 8/9 | 1/9 | 0 |
| `merged_corroborated` | 7/9 | 0/9 | 3 |
| `merged_wrist_rgb` | 8/9 | 1/9 | 0 |
| `whole_partition_mv` | 8/9 | 0/9 | 2 |
| `generic_watershed` | 4/9 | 0/9 | 6 |

These columns overlap. [Scoring](../versions/v3/scripts/run_printed_jenga_suite.py#L287-L305) checks the number of positions and, on matching positive cases, flags heading errors above 10° modulo 180°. It does not score the centre of every block.

- **Painted stripes.** The [solid square slab](../versions/v3/scripts/run_printed_jenga_suite.py#L190-L200) has two painted lines. The wrist colour method outputs three blocks. The side check outputs no positions and one unresolved group. It scores as both correct and unresolved.
- **Genuine joins.** With the ends visible, the side check finds both blocks in the touching pair and all three in both square layouts. It withholds the pair with no side contrast and the square with obscured ends. [See each method and scene](evidence/synthetic.csv).
- **An important scoring gap.** The [obscured-ends definition](../versions/v3/scripts/run_printed_jenga_suite.py#L229-L244) asks for abstention. The scorer rewards the expected count and heading anyway. A higher total can therefore hide a guess. [Reading the fields](evidence/README.md#how-to-read-the-synthetic-scores).

The timing column printed on your machine starts at [the perception call](../versions/v3/wp3_live/policies.py#L619-L645) and ends [after verification](../versions/v3/wp3_live/policies.py#L1119-L1141). Rendering, drawing, capture, twin and controller time are outside that clock.

## Camera timing and scene timing

These are **live lab** measurements with real cameras on the [lab Ryzen 5 5600](../versions/v3/docs/SPEEDUP_LEVERS_11DEC.md#L10-L14). The 95th percentile (p95) is the age at or below which about 95% of samples fell. Rate counts outputs during the sampling window. Different outputs and clocks answer different questions.

| Run and source | Rate | p95 | Timing boundary and conditions |
|---|---:|---:|---|
| 10 Dec · [B2 health stream](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/RESULTS_THU_10DEC.md#L16-L24) with [configuration correction](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/PC_STREAM_RESULTS.md#L24-L25) | 29.3 Hz | 89 ms | Newest camera capture to health publication. Real arm held still, 60 seconds, native build `429a704`, **point cloud and block detector off**. |
| 10 Dec · [BASE1 pose stream](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/PC_STREAM_RESULTS.md#L1-L25) | 11.9 Hz | 184 ms | Same evening and revision, **cloud and advisory processing on**, stride one. Simulated wrist transform, GUI and browser open, 60 seconds. The report specifies the cloud clock but leaves the exact pose endpoints unspecified. |
| 11 Dec · [full serial](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/OVERNIGHT_11DEC_EXECUTIVE_REPORT.md#L3-L18) | 19.7 Hz | 118 ms | Camera timestamp to pose publication. Simulated stationary arm, 60 seconds. |
| 11 Dec · [full overlapping](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/OVERNIGHT_11DEC_EXECUTIVE_REPORT.md#L12-L18) | 21.6 Hz | 131 ms | Same pose clock and duration. Overlapping work increased rate and age. |
| 11 Dec · [full serial soak](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/OVERNIGHT_11DEC_EXECUTIVE_REPORT.md#L12-L18) | 18.0 Hz | 129 ms | Same pose clock, 30 minutes. A separate build ran alongside it. |

The [soak record](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/OVERNIGHT_11DEC_EXECUTIVE_REPORT.md#L30-L36) reports 32,226 pose frames and no change in the set of four track IDs. Horizontal jitter was 0.20 mm for B01 and 0.37 mm for B03. At the same time, wrist and fixed-camera views disagreed by about 27 mm. A simulated wrist transform is a possible explanation. Constant bias can coexist with small jitter.

A [separate instrumented bridge run](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/recovery/lab_pc_11dec/project_files/OVERNIGHT_11DEC_EXECUTIVE_REPORT.md#L20-L28) measured 32.2 ms median and 64.5 ms p95 from publication until the planning-scene update returned. Adding percentiles from separate runs would not measure camera-to-control age. None of these trials establishes the timing of the exact [11 December source checkpoint](../versions/README.md).

## Offline checks

On Apple silicon with Python 3.12, the [offline commands](../README.md#run-the-synthetic-demo) exercise the Python implementation. Check the summary and the reasons printed by `-rs`. Missing ROS, Linux shared memory, optional tensor support, native code or a private recording can skip checks. [Build the extension](CPP.md) to include native comparisons. The [Ubuntu workflow](../.github/workflows/offline.yml) describes the intended Linux test. A workflow file alone gives no run result.

Two [strict expected failures](../versions/v3/tests/test_v31_solver.py#L82-L101) document a half-hidden slab and a floating block-sized object that can be mistaken for blocks. The [test fixture requirement](../versions/v3/tests/test_golden_parity.py#L217-L224) makes missing recording coverage explicit.

## How an extra prediction affects the score

The [calibration simulator](../versions/v3/bench/error_budget.py) changes the camera transform and depth readings in rendered scenes. The [notebook](../versions/v3/colab/wp3_error_budget.ipynb) requires a full commit ID. It keeps results local unless you opt into Drive.

Give the detector one block and let it publish the right pose twice. One pose matches the block. The other is a false positive. The [regression test](../versions/v3/tests/test_error_budget.py) checks that the rate per published pose is one out of two, even though the rate per matched pose is one out of one.

From `versions/v3` after [setting up the demo](../README.md#run-the-synthetic-demo), try a small run.

```bash
python3 -m pytest -q -rs tests/test_error_budget.py
python3 bench/error_budget.py --trials 2 --workers 1 --out results/example/error_budget.jsonl
```

A repeat with the same settings skips successful trials and retries failures. The [summary](../versions/v3/bench/error_budget.py#L290-L327) separates failed attempts from trials still missing a result. A blank tolerance means the simulated cases did not support a limit. This small run only checks that the code works.

## Earlier evidence

| Type | Source | Use |
|---|---|---|
| Recording and synthetic tests | [November verification](../VERIFICATION.md) and [iteration tables](ITERATIONS.md) | Compare the detector snapshots, including failed display loopbacks. |
| Synthetic test and live lab | [November predictions and outcomes](../versions/v3/docs/THURSDAY_PREDICTIONS.md#L17-L56) | Separate forecasts from measured processing and track churn. |
| Recording and simulation | [December discrepancy](portfolio_pack/DISCREPANCY_CASE_STUDY_2DEC.md), [calibration audit](../versions/v3/docs/ASTRA_AUDIT_REPORT.md), [simulated risks](../audit/mc_results/MONTE_CARLO_RESULTS.md) | Diagnose frame offsets and model uncertainty. |
| Recording, simulation and synthetic tests | [Requirements checks](WP3_REQUIREMENTS_VERIFICATION_8DEC.md#L26-L108), [research comparisons](verification_8dec/v34_ab_ablation.json), [integration report](WP3_TWIN_CONTRACT_AND_QUICKSTART.md#L96-L102) | See the exact replay and software checks for the documented rebuild pair. |
| Recording and synthetic tests | [Native runbook](TIER_C_CPP_30HZ_RUNBOOK.md#L23-L39) and [component benchmarks](../versions/v3/docs/SPEEDUP_LEVERS_11DEC.md#L10-L36) | Keep component speed, replay throughput and live publication separate. |

[Engineering decisions](portfolio_pack/DECISION_LOG_25NOV_3DEC.md) · [Fault checks](../versions/v3/docs/FAULT_MATRIX.md) · [Proposed reference jig](../versions/v3/tools/ground_truth_jig/outputs/JIG_UNCERTAINTY.md) · [Team handoff](TEAMMATES.md)
