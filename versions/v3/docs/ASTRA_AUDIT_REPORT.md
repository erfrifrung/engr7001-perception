# Astra red-team audit: calibration, 180° yaw symmetry and envelope geometry

**Scope.** `engr7001-digital-twin` `main` at `2e774b4` (v8.3 plus the wrist-mount port) and `engr7001-perception`
`v4-gpu-twin-v6` at `308f663`. Audited 2 Dec 2026 in a cloud container with no ROS 2, no GPU and no cameras. Every
number below comes from a script in this PR. The arm, the cameras and real bags were not involved.

**Raw Monte Carlo output:** `docs/astra_results/*.json`.

**What was attacked.** Three things the twin's safety and its poses depend on:

1. **Calibration maths.** The board fit (`register_board.py`), the table-plane drift check (`calib_check.py`), the
   touch-off fit (`fit_table_tf.py` / `wp3_link.fit_table_transform`), the fiducial hand-eye solve
   (`self_calib_core.py`), the calibration store (`calib_store.py`) and the new wrist mount (`wrist_mount_tf.py`).
2. **180° yaw symmetry.** The board's 180° symmetry, the yaw folding helpers, `fit_cuboid_top`, the GPU detector's
   `minAreaRect` yaw, and the bridge's bookkeeping.
3. **Envelope geometry.** `evaluate_envelope`, `lowest_tool_z`, the motion gate's waypoint checks, and how
   `etee_hold` feeds planning-scene boxes into the envelope.

**Files other work owns were not edited.** Those are `depth_objects.py`, `gpu_object_detector.py`,
`envelope_protection.py`, the F/T code and the GUI. Findings about them are reported here only, and the ones that
can be tested are pinned by strict `xfail` tests.

## How to reproduce

```bash
# twin (ROS imports are stubbed by ros/redteam/ros_stubs.py; real ROS 2 is used when installed)
cd ros && python3 -m pytest -q redteam/                        # 18 passed, 1 xfailed (19 passed once twin PR #1 is in)
cd ros && python3 redteam/astra_monte_carlo.py [--quick] [--json out.json]   # E1..E11

# perception
cd versions/v3 && python3 -m pytest -q tests/test_astra_redteam.py     # 6 passed, 1 xfailed
cd versions/v3 && python3 scripts/astra_monte_carlo.py [--quick]        # P1..P6
cd versions/v3 && python3 scripts/verify_zero_moveit.py                 # still 0 violations
```

## Summary

| # | Finding | Severity | Status |
|---|---|---|---|
| F1 | A touch-off with the corner labels reversed (0↔47, 7↔40) fits **exactly as well** as the right one and turns `jenga_table` 180° (E1). | High | **Fixed, partly**: `fit_table_tf.py` refuses a fit more than 90° from the active epoch. A first touch-off has nothing to compare with. |
| F2 | `calib_store.validate` **accepts NaN** residuals, crashes on `None`, and accepts a **2-point** touch-off (E11). | High | **Fixed** |
| F3 | The envelope drops WP3 block **yaw**: `etee_hold._refresh_box_cache` discards the quaternion, so a block at 90° is checked lying along x (E4). | Medium | **Fixed** (world AABB of the turned box) |
| F4 | Inside an obstacle, the envelope never stops, and **past the shallowest side it gives full speed** (E5). | Medium | **Fixed in twin PR #1** (`envelope_protection.py`); the test here xfails until #1 merges, then passes |
| F5 | `fit_cuboid_top` **snaps yaw to the row axis** for blocks up to ~8° off-row, and its dims read ~69×23 mm for a 75×25 block on ideal clouds (P2). | Medium | Open (core fitter; needs printed-block ground truth), strict xfail |
| F6 | `register_board` picks the corner order from its seed. A camera that turned more than 90° about the board normal since the reference was saved gets a 180°-flipped frame **silently** (P5). | Medium | **Fixed**: `seed_rotation_deg` is reported, and the smoke gate fails above 45° |
| F7 | `wrist_mount_tf.py` assumes Stage A ran at exactly `HOME_Q`. The board JSON does not record the joints. 0.5° of joint error gives ~6 mm (p95 ~13 mm) at a point 0.35 m in front of the wrist camera (E9). | Medium | Open (record `q` in `register_board`) |
| F8 | With the wrist on the arm, a world→table error **cancels at Home but not away from it**. Wrist and fixed cameras then disagree by ~3 mm (p95 ~6 mm) on the same block (E10). | Low–Med | Open (by design; document) |
| F9 | Hand-eye tag-mount choice ranked inlier count first. In one seed the 90° start won and `tag_mount_deg` was wrong. `T_world_cam` was still right (E8). | Low | **Fixed** |
| F10 | `TablePlaneCheck` passes many bumps that matter. Of random 1.5°/10 mm bumps it did not reject, almost all still move table points >10 mm (P4). Pans and slides are documented blind spots, but the size of the gap was not. | Medium | Open (the session-start board check is the real guard) |
| F11 | `lowest_tool_z` models the fingertips as two points plus the D435i box. With finger width and the gripper body (estimated) it is 4 mm low at p50, 9 mm at p95, and up to ~30 mm at large tilt (E6). | Low–Med | Open (measure the gripper) |
| F12 | `test_self_calib.py` passes with OpenCV 4.10. With OpenCV 5.1 pose 6 is not detected (the tag sits near the image corner). | Low | Note (lab uses Ubuntu's 4.6) |
| F13 | The bridge uses WP3's measured `dims_mm` for the MoveIt box and always folds yaw at 180°. It ignores `yaw_symmetry_deg` and `validity_mask.yaw` (square props). | Low | Open (`wp3_scene_bridge.py`) |

Claims that held up under attack are listed at the end.

---

## 1. Calibration maths

### F1. A 180° corner-label flip in the touch-off is invisible (E1, fixed partly)

The 8×6 inner-corner board is symmetric under a 180° turn: corner *i* sits where corner 47−*i* would be. The touch-off
uses corners {0, 7, 40, 47}, a set that maps onto itself. When the operator reads the overlay the other way round,
the residuals do not change at all:

| 2000 trials, 0.7 mm fingertip noise | correct labels | reversed labels |
|---|---|---|
| RMS (p50 / p95) | 0.94 / 1.36 mm | 0.94 / 1.36 mm |
| yaw error | ~0° | **179.85° (p50)** |
| passes fit_table_tf's RMS < 3 mm / max < 5 mm gate | 2000 / 2000 | **2000 / 2000** |

The memory note on this rig says `jenga_table` already sits ~180° from `world`, so a flipped frame looks almost
"normal" (yaw ≈ 0° instead of ≈ 180°).

**Fix.** `fit_table_tf.py` now compares the new yaw with the active epoch's yaw. A difference over 90° is refused with
a message naming the likely cause. `--accept-yaw-flip` overrides it, for a table that really was turned. Tested in
`test_fit_table_tf_refuses_a_180_deg_flip_against_the_active_epoch`.

**Still open.** The first touch-off on a clean store has nothing to compare against. Recommended: compare with the
camera chain (`chain_world_to_table` from the third camera) whenever that exists, or touch one asymmetric extra point,
for example a corner of the board's white margin.

### F2. The calibration store accepts NaN and 2-point fits (E11, fixed)

* `float('nan') > MAX` is False, so a NaN `fit_rms_mm`, `heldout_rms_mm` or `z_floor_residual_mm` **passed** every
  threshold. Before the fix, E11 shows `nan_quality_accepted: True`.
* `float(None)` raised `TypeError`, so a candidate with a null quality field crashed `activate` instead of being
  refused.
* `touch_off` had no minimum point count. A planar fit through 2 points always has residuals that only check their
  spacing, so there is no redundancy to catch a bad touch or a wrong label.

**Fix.** `validate` now reads every quality value through a NaN- and None-safe parser, and a missing value fails.
`touch_off` needs ≥ 3 points (planar) or ≥ 4 (3-D). Good candidates still pass. Covered by 4 tests.

### F6. `register_board`'s seed decides the corner order (P5, fixed)

The fit chooses the corner order nearest to the seed's projection. Monte Carlo over random camera views (P5) shows a
sharp switch at 90°:

| seed is this far (about the board normal) from where the camera now is | correct order | 180° flipped |
|---|---|---|
| 0°, 30°, 60°, 85° | 100 % | 0 % |
| 95°, 120° | 0 % | **100 %** |

Single-frame pose accuracy with the right order (640×480, σ = 2 grey levels): camera position p50 ≈ 0.5 mm, p95
≈ 1.6 mm; rotation p95 ≈ 0.2°. The 26 Nov moves (3–38°) were well inside the safe range.

**Fix.** `fit()` now reports `seed_rotation_deg`, the angle between the fit and its seed. `main()`'s
`passed_stationary_smoke_gate` fails above `SEED_MAX_ROTATION_DEG = 45°`. Downstream `wrist_mount_tf.load_fit` and
`publish_board_tf.py` already refuse non-passed fits. Tests:
`test_register_board_recovers_order_from_a_seed_within_90_deg` and
`test_register_board_reports_a_seed_that_flipped_the_board`.

### F9. Hand-eye tag-mount selection (E8, fixed)

`solve_with_validation` tries the tag stuck on at 0/90/180/270° and ranked the results by
**(−inliers, RMS, how far the refinement turned)**. Two things go wrong:

* The refinement can converge from the 90° start onto the true mount (it turned 89–100°). When the correct 0° start
  happened to reject one good sample, 7 inliers lost to 8, and `tag_mount_deg` was reported as 90.
* A wrong start can keep **every** sample "inlier" at metres of RMS, because the MAD cap scales with its own residuals.

`T_world_cam` was correct in every case, so the table frame was never wrong; only the recorded mount label was.

**Fix.** The new ranking is (turned > 45° from its own start, RMS > 1.5 mm, −inliers, RMS, turn). Test:
`test_tag_mount_selection_prefers_the_hypothesis_that_did_not_turn`, which replays the failing seed.

**Hand-eye accuracy (E8, 15 trials per noise level, the 8 reviewed poses, lab third-camera geometry, 0.01° encoder
noise):**

| corner noise | T_world_cam position p50 / p95 | rotation p50 / p95 | point 0.6 m ahead p95 | mount 0° chosen | calib_store accepts |
|---|---|---|---|---|---|
| 0.1 px | 0.42 / 0.60 mm | 0.033 / 0.062° | 0.52 mm | 15/15 | 15/15 |
| 0.3 px | 0.38 / 0.58 mm | 0.044 / 0.055° | 0.42 mm | 15/15 | 15/15 |
| 0.6 px | 0.57 / 0.83 mm | 0.063 / 0.093° | 0.68 mm | 15/15 | 15/15 |
| 1.0 px | 0.93 / 1.58 mm | 0.084 / 0.161° | 1.52 mm | 15/15 | 15/15 |

(Before the ranking fix, the quick run picked the 90° label in 1 of 5 trials at 0.1 px.)

The solve is accurate and well conditioned at these poses. This matches the "0.614 mm / 0.053°" claim in
`motion_gate.py`.

### F7, F8. Wrist mount (`wrist_mount_tf.py`, new on `main`)

`link_eef → wrist_link = FK(HOME_Q)⁻¹ · T_world_table · T_table_wrist`. The maths is right, and the quaternion
helpers are exact at 180° (E3). Two assumptions are not checked:

* **F7: the arm was exactly at `HOME_Q` during Stage A.** Nothing records it. Error at a point 0.35 m in front of
  the wrist camera with the arm at calibration pose 3 (E9):

  | joint error σ at "Home" | point error p50 | p95 |
|---|---|---|
| 0.05° | 0.65 mm | 1.3 mm |
| 0.2° | 2.6 mm | 5.1 mm |
| 0.5° | 6.5 mm | 12.9 mm |
| 1.0° | 13.0 mm | 25.7 mm |

  Recommendation: `register_board.py` should store the `/joint_states` it saw (median over the capture), and
  `wrist_mount_tf.py` should use that instead of `HOME_Q`, refusing when it is absent and the arm is not within
  0.05° of `HOME_Q`.
* **F8: a world→table error is cancelled at Home and only there.** At Home the wrist and the fixed cameras agree by
  construction. Away from Home, a 2 mm / 0.3° σ table-calibration error makes them disagree by 2.9 mm (p50) / 5.6 mm (p95) on the same
  block. That can show up as doubled or ghost obstacles. This is worth one line in the README next to the wrist
  feature; it is not a bug.

### F10. Table-plane check coverage (P4)

The camera physically moves by a random bump (rotation σ 1.5° and translation σ 10 mm per axis) while the
calibration stays put:

| 1000 bumps | count | largest table-point error (p50 / p95) |
|---|---|---|
| rejected (`mismatch`) | 301 | 41 / 66 mm |
| `suspect` (still fused) | 439 | (combined below) |
| `ok` (fused) | 260 | |
| **fused, all** | **699** | **27 / 50 mm (worst 87 mm); 686 of 699 over 10 mm** |

The plane check was designed for tilt and height (the 26 Nov 11°+ moves), and it catches those. Pans, slides, and
small rotations whose plane change stays under the 6° / 15 mm thresholds pass, even though the block error is tens
of millimetres. **`check_calibration_drift.py` (board re-fit, 5 mm / 1°) is the real guard.** It should be mandatory
at session start, not optional. A wrist-camera move cannot happen at all now that the wrist rides on the arm.

### Other calibration checks that held

* **Two FK models agree.** `xarm_kin` (DH: gate, envelope, wrist mount) and `self_calib_core` (URDF chain: hand-eye)
  differ by ≤ 5.6 µm over 2000 random configurations (`test_two_fk_models_agree`).
* **Quaternion helpers** in `wp3_link`, `wrist_mount_tf` and `twin_grasp` are exact (≤ 1.1e-15) over 5006 matrices,
  including exact half-turns about x, y, z and diagonals (E3).
* **Touch-off accuracy (E2).** With 4 corners and σ = 1 mm, the planar fit gives origin p95 1.35 mm, rotation p95
  0.71°, and a point 150 mm off centre p95 2.8 mm. The 3-D fit is ~1.5× worse in rotation for the same points, so
  keep planar as the default. 16 corners halve the error.

| fingertip σ | corners, model | origin p95 | rotation p95 | point 150 mm off centre p95 |
|---|---|---|---|---|
| 0.5 mm | 4, planar | 0.68 mm | 0.43° | 1.5 mm |
| 1.0 mm | 2, planar | 2.0 mm | 0.94° | 4.0 mm |
| 1.0 mm | 4, planar | 1.35 mm | 0.71° | 2.8 mm |
| 1.0 mm | 4, 3-D | 1.36 mm | 1.33° | 4.1 mm |
| 1.0 mm | 16, planar | 0.72 mm | 0.57° | 2.1 mm |
| 2.0 mm | 4, planar | 2.8 mm | 1.28° | 5.3 mm |

## 2. 180° yaw symmetry

* **Helpers are consistent (P1, 200 000 trials, 0 violations).** `fold_yaw_rad` stays in [ref−90°, ref+90°) and on
  the same line; `symmetry_yaw_diff_rad` equals `bench.score.yaw_err` and is invariant to +180°; square blocks fold
  at 90°. On the twin side, `BlockTracker` treats yaw+180° as the same block (`test_block_yaw_symmetry_in_scene_bookkeeping`).
* **`fit_cuboid_top` is 180°-invariant in yaw (P3: exactly 0° difference).** The centre moves by 0.73 mm p50 / 1.8 mm p95 when the
  same cloud is turned 180°. That is a small asymmetry in the percentile and fill estimate.
* **GPU geometry yaw is the long axis (P6).** `minAreaRect` with the w/h swap gives yaw error p50 0.29°, p95 0.85° (500 trials, 0 missed) against truth.
  The OpenCV 4.5 angle-convention change is handled.

### F5. `fit_cuboid_top` snaps to the row axis (P2, open)

Synthetic 1500-point block tops, 0.5 mm noise, `row_yaw_rad = 0`:

| true offset from row | 0° | 1° | 2° | 3° | 4–6° | 7° | 8° | 9° | ≥ 10° |
|---|---|---|---|---|---|---|---|---|---|
| reported exactly on the row | 46 % | 63 % | 81 % | 99 % | **100 %** | 97 % | 58 % | 9 % | ≤ 1 % |
| yaw error p50 | 0.02° | 1.0° | 2.0° | 3.0° | 4–6° | 7.0° | 8.0° | 0.37° | ~0.35° |
| dims median (75 × 25) | 69.2 × 23.2 | | | | 69 × 24–25 | | 68.8 × 25.9 | | 69.2 × 23.2 |

300 trials per offset.

**Cause.** The fitter's spans are 4–96th percentiles plus a 3 mm `edge_loss`. On a uniform top that is ~92 % of the
true extent, so even the **correct** yaw reads small (≈ 69 × 23 mm). A candidate turned a few degrees inflates the
minor span through the corners, lands closer to 25 mm, and wins on `size_err`. Up to ~8° off-row, the row candidate
always wins, and the reported yaw is off by the full offset. This is the same order as the "8.2° on one epoch"
difference the V3.1 README attributes to `edge_first_directions`.

**Caveat.** On real data, edge pixels bleed *outwards* (V3.1 measured 30.5 mm widths for 25 mm blocks), which
pushes the bias the other way. So the right correction must be measured on the printed-block ground truth the README
already asks for. Pinned by the strict xfail `test_off_row_block_keeps_its_yaw`. When it is fixed, consider:

* comparing spans against the expected trimmed extent (≈ 0.92 × (nominal − edge loss) for a uniform top) instead of
  nominal; or
* breaking `size_err` near-ties in favour of the principal axis.

### F13. Bridge-side yaw and dims (open, `wp3_scene_bridge.py`)

* The bridge places the MoveIt box with WP3's **measured** `dims_mm`. With the bias above, that is ~6 mm short and
  ~2 mm narrow on clean clouds, so the collision object is smaller than the block. Clamping to the declared block size
  (`max(measured, nominal)`) is the safe choice.
* It always folds at 180° (`BlockTracker`). Square props, where WP3 sends `yaw_symmetry_deg: 90` and
  `validity_mask.yaw = false`, then cause needless `move` updates when their yaw flips by 90°. That is harmless for
  collisions.

## 3. Envelope geometry

### F3. Yaw is dropped before `evaluate_envelope` (E4, fixed)

`etee_hold.world_boxes()` returns `(id, dims, xyz, quat)`, but `_refresh_box_cache` kept `(id, dims, xyz)`.
`evaluate_envelope` then treats every box as axis-aligned. TCP points physically **inside** a 75×25×15 mm block that
get no slow-down at all (positive clearance even with the 15 mm shell), 5000 samples per yaw:

| block yaw | 0° | 30° | 45° | 60° | 90° | 180° |
|---|---|---|---|---|---|---|
| inside but unprotected | 0/1381 | 3/1354 | 90/1339 | 184/1382 | **353/1343** | 0/1358 |

**Fix.** `twin_grasp.world_aabb_dims(dims, quat)` gives the enclosing world box, which is conservative and never
smaller. `_refresh_box_cache` uses it, and the misses drop to 0. `find_graspable` already used the quaternion
correctly. MoveIt's own collision checking always had the right orientation, so this only affected the advisory
slow-down.

### F4. Inside an obstacle the envelope slows, and sometimes not at all (E5, fixed in twin PR #1)

`evaluate_envelope` scales speed down to `min_scale = 0.15` and **never to 0**, even with negative clearance. That is
by design ("before hard stop"), but the hard stop exists only for the floor (`max_length()` in `etee_hold`) and
through MoveIt for planned moves. Worse, `_box_signed_dist_and_grad` pushes along the shallowest axis. Moving
straight down into a block, once the TCP is deeper than the block's half-width plus shell (23–36 mm here), the push
normal turns sideways. The downward move is then not "inward", and the scale goes back to **1.0 inside the
obstacle**:

| moved down into the block (mm past the shell) | 0–22 | 23–36 | 37–40 |
|---|---|---|---|
| clearance | 0 to −22 mm | −22 to −9 mm | −10 to −12 mm |
| speed scale | 0.15 | **1.0** | 0.15 |

The numbers above were measured on `main` at `2e774b4`. **Fixed in twin PR #1** (commit `ae9121b`, the envelope
thread). `test_envelope_never_full_speed_inside_an_obstacle` passes against it. Here it xfails only while the old
behaviour is present, so PR #1 and this PR can merge in either order.

### F11. `lowest_tool_z` is a point model (E6, open)

It uses the two fingertip centre points plus the 8 D435i box corners. Adding the finger-pad width (±10.5 mm) and the
gripper body box (±43 × ±30 mm, 66–150 mm below the flange) gives, over 10 000 random tilts within ±60°:
underestimate p50 3.9 mm, p95 8.7 mm, p99 15.5 mm, max 29.6 mm. **The finger and body dimensions are estimates.**
Measure the gripper and add its hull corners to `D435I_CORNERS_EEF` (or a sibling array). The gate's 30 mm goal
margin covers it; the 10 mm trajectory margin and the −5.5 mm envelope floor may not at large tilts.

### Motion gate between waypoints (E7, no finding)

Across 2000 random 2-waypoint joint-space segments within ±0.45 rad of Home, where both ends pass, none dipped below
the 10 mm margin in between. MoveIt's dense waypoints make this a non-issue near Home. It was not sampled for widely
spaced waypoints far from Home.

## 4. Test-suite health (as found)

* Perception: 91 passed, 3 skipped, 2 xfailed (pre-existing) without ROS. With this PR: 97 passed, 3 skipped, 3
  xfailed. `test_v4_gpu_and_stitcher.py` (6 tests) also passes when `register_board` is imported under the new
  `tests/ros_stubs.stubbed()`; it cannot be collected without ROS 2.
* Twin: `test_wrist_mount.py` 7 passed. Under the ROS stub, `test_v6_gate_calib`, `test_merged_v8_v6` and
  `test_v6_features` pass except 3 tests that need a live ROS graph (gate client spin, a mocked `Node` subclass).
  These failures are the same before and after this PR.
* **F12.** `test_self_calib.py` passes with OpenCV 4.10 and fails with 5.1 (pose 6: the tag at px ≈ (1156, 99) of
  1280×720 is not detected). The lab's Ubuntu 24.04 `python3-opencv` is 4.6, so this is not urgent. Pin `opencv<5`,
  or move pose 6 inward, before upgrading.

## 5. Changes in this PR

| Repo | File | Change |
|---|---|---|
| twin | `ros/calib_store.py` | NaN/None-safe acceptance; `touch_off` needs ≥ 3 (planar) / 4 (3-D) points |
| twin | `ros/fit_table_tf.py` | refuses a fit > 90° from the active epoch unless `--accept-yaw-flip` |
| twin | `ros/twin_grasp.py`, `ros/etee_hold.py` | `world_aabb_dims`; envelope boxes keep the block's yaw (enclosing AABB) |
| twin | `ros/self_calib_core.py` | tag-mount hypothesis ranking |
| twin | `ros/redteam/` | `ros_stubs.py`, `test_astra_redteam.py` (19 tests), `astra_monte_carlo.py` (E1–E11) |
| perception | `versions/v3/scripts/register_board.py` | `seed_rotation_deg` + smoke-gate limit 45° |
| perception | `versions/v3/tests/` | `ros_stubs.py` (scoped `stubbed()`), `test_astra_redteam.py` (7 tests) |
| perception | `versions/v3/scripts/astra_monte_carlo.py` | P1–P6 |

Not touched (owned by other work, findings above): `depth_objects.py`, `gpu_object_detector.py`,
`envelope_protection.py`, F/T gravity, the GUI.
