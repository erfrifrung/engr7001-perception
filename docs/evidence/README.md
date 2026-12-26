# What the data files contain

The [results guide](../RESULTS.md) links to lab reports and the original replay notes. These small tables let readers recount the claims that rely on offline development. The raw recordings stay private. The [tower replay](../TOWER.md) and [stationary clip](../RESULTS.md#three-touching-blocks) show selected views.

| File | Kind and source | Selection and limits |
|---|---|---|
| [Synthetic suite](synthetic.csv) | Synthetic test · [V3 generator and scorer](../../versions/v3/scripts/run_printed_jenga_suite.py#L274-L309) | All methods and scenes, timing omitted. Counts, unresolved groups and the scorer’s flags come from the generated report. |
| [Pulls](pulls.csv) | Recording · Free Play, 17 December. A separate automated reading of the video supplied the reference slots. The table matches those labels to the tracker’s choices in order. | All withdrawals in the full-start replay. Each pair of visual times bounds a withdrawal. Decision time is the first ranking. A ranking can remain unsettled. |
| [Inventory](inventory.csv) | Recording · Free Play, chronological balance log from that replay | Selected moments showing the start, a tie and the final move. The opening hand count of zero is an assumption. An interruption warning means the record needs checking. |
| [Hole observations](holes.csv) and [totals](hole-totals.csv) | Recording · Free Play and Composite, 17 December. Relative-colour reader combining camera views. | Each test withheld an entire row number from training across both films. The first table shows all visually labelled gaps. Totals include occupied examples too. The sensitivity run excluded the provisional label from both fitting and testing. |
| [Depth coverage](depth.csv) | Recording · Composite, fault-repair scorecard, coverage table and stable-group comparison | Selected stable groups and whole recording. A group combines the corresponding camera inputs. A fit can be wrong. |
| [Hidden transfer](before-transfer.csv) | Synthetic test and simulation · earlier offline memory, before the change | Each row is a completed small tower with one transfer. Indexing starts at the first lower block. Synthetic tests supplied fits. Simulations rendered views with the listed angle and noise seed. |

## Follow-up checks on 26 December

- **Simulation.** [Transfers with a fixed total](after-transfer.csv) cover every tower in a separate height-map run. There was one hidden move per tower after the nine placements. [During the lift](during-lift.csv) compares two input settings on one synthetic sequence of six moves. Both memories used the same inputs. Only the second setting supplied the hand count.
- **Recording.** [Hand and inventory checks](carry.csv) and [release times](settling.csv) use the same Free Play game. Times are camera seconds. The later visual check requires clear, stable views and a consistent inventory. A missing decision stays missing.
- **Simulation.** In [transfer scores](transfer-scores.csv), Last is the single frozen v34 source test. The 366 sites include the 240 singles. The control count is shared. Blank cells mean the summary omitted that measure. [Inventory](inventory-scores.csv) counts episodes, including controls. Practice is a separate development test of the final destination. Its four rules all use the same cases. A false call that clears before the end still matters.
- **Synthetic tracker inputs.** The [five examples](target-changes.csv) use two blocks at a simulated 15 Hz. The [layout summary](layout-check.csv) gives the subset with one loss of side evidence from a wider set of synthetic variations. Each variation used 90 updates after warm-up. No controller was running.

Run [the demo](../../README.md#run-the-synthetic-demo) to check a fresh synthetic report. From this directory, `python3 check.py` alone recounts the stored tables. It cannot rerun the separate tower tracker or verify a physical placement.

## How to read the synthetic scores

`n_out` counts published block positions. `n_amb` counts unresolved groups. An unresolved group can accompany valid positions. The [scoring rule](../../versions/v3/scripts/run_printed_jenga_suite.py#L287-L305) checks count and, in some cases, direction. A score of one means the row passed that rule.

There are two important exceptions. On the striped square slab, withholding a split scores as correct and unresolved. On the [obscured-ends case](../../versions/v3/scripts/run_printed_jenga_suite.py#L229-L244), the scene definition asks the detector to abstain. The scorer still rewards the expected count and heading. Do not read the table as a test of compliance with every instruction in a scene.

The legacy stripe case name includes `75x25`. Its [actual rendered shape](../../versions/v3/scripts/run_printed_jenga_suite.py#L190-L200) is a solid 75 × 75 mm square. The same distinction applies to the [step case](../../versions/v3/scripts/run_printed_jenga_suite.py#L255-L262). Its name says 3 mm while the generator adds 3.5 mm.
