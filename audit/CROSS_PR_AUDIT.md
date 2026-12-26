# Cross-PR conflict and interaction audit (3 Dec 2026)

Scope: `engr7001-perception` base `v4-gpu-twin-v6` @ `308f663` with open PRs #3 (`998ac80`), #4 (`8c9d4d0`),
#5 (`5045772`), and `engr7001-digital-twin` base `main` @ `739d23a` with open PRs #1 (`ae9121b`), #2 (`daf7d51`),
#3 (`b9395a4`), #4 (`3c1fdf8`), #5 (`57ba78e`), #6 (`9112847`). Below, P#n means a perception PR and T#n a twin PR.
Every `file:line` is pinned to the SHA shown next to it. Nothing here changes runtime code. This branch only adds
`audit/`.

Reproduce:

```bash
bash audit/trial_merge_prs.sh <perception-checkout> <twin-checkout>      # merge-tree, read-only
python3 audit/monte_carlo_lab_risks.py                                    # -> audit/mc_results/
TWIN_ROOT=<twin checkout with T#3 merged> python3 -m pytest -q audit/     # 12 tests
python3 audit/probe_wizard_cancel.py                                      # run once on the lab PC
```

## 1. Merge conflicts (git merge-tree, every pair and the full stacks)

| Repo | Result |
|---|---|
| Perception #3, #4, #5 | All 3 pairs and the full stack merge cleanly. |
| Twin #1 to #6 | 14 of 15 pairs are clean. **T#2 + T#4 conflict in `CHANGES.md` only.** Both add a section at the top (v8.4 at `daf7d51:CHANGES.md:3`, v8.3.1 at `3c1fdf8:CHANGES.md:3`). Resolve by keeping both, with v8.4 above v8.3.1. The other 5 PRs stack cleanly in any order. |

Tests on the merged stacks (Python 3.13, NumPy 2.5.3, OpenCV 5.1.0, no ROS 2 in the container):

- **Perception, P#3+#4+#5 merged:** `versions/v3/tests` gives 114 passed, 3 skipped, 3 xfailed. The base gives
  91 passed. The only 2 errors are collection errors that need `rclpy`, and they occur on the base too.
- **Twin, all 6 merged (`CHANGES.md` taken as the union):** every pure-Python suite passes:
  - semantic_overlay 8
  - astra_redteam 17 (+2 skipped)
  - depth_tier1 13
  - hand_clearance_cbf 32
  - recalibrate 15 (+3 skipped)
  - tier2_safety 35
  - wrist_mount 7 (+1 skipped)
  - report_benchmarks 2
  - The scripts twin_grasp, offline and wp3_offline also pass.
- **Twin failures and gaps:** `test_self_calib.py::test_stage_b_fiducial_sweep_and_bundle_calibration` fails on
  `main` and on every stack with OpenCV 5.1. This was already known (finding F12, the lab uses OpenCV 4.6). 3 files need
  `rclpy` and could not run here.
- **T#5 re-run:** after T#1 merges, re-running T#5's envelope benchmark (`--suites envelope --seed 7001`) gives a
  `envelope_summary.csv` and `envelope_braking_curves.csv` that are byte-identical to the committed ones. T#1's E5
  change does not make T#5's figures stale.

## 2. Findings, most severe first

| # | Severity | Finding | Evidence |
|---|---|---|---|
| A1 | **High** (pre-lab check) | **If the board thickness is passed only to `twin.sh`, no stage compensates for it.** `register_board.py` defaults to 0 mm and always writes the key `board_thickness_m`. The twin's `fiducial_self_calib` treats a present key as "WP3 already compensated" and drops its own `--board-thickness-mm`. So `jenga_table` z=0 stays on the board top, `dz` above the real table. | `308f663:versions/v3/scripts/register_board.py:144` (default 0.0), `:204` (key always written). `739d23a:ros/fiducial_self_calib.py:257` (`z_board = 0.0 if 'board_thickness_m' in board`). `739d23a:twin.sh:30` (default `BOARD_THICK="0.0"`). Monte Carlo (a): `TablePlaneCheck` never rejects `dz` ≤ 6 mm and reports 100 % "ok" for `dz` ≤ 5 mm with ideal geometry. At `dz` = 2 mm, 50 % of blocks break `Z ≤ 2 mm`, and 84 % of place-on-block moves press in. |
| A2 | **Medium** (default ON) | **T#3's health caution caps every arm motion at 0.40x.** It is idle only when `fallback_mode == 'dual_view'`. WP3 reports `side_only` whenever the wrist dwell is not stationary, which means during any arm motion, and `wrist_only` while the arm hides the side view. With T#3 merged and default flags, the real arm runs at 0.40x of the commanded speed while moving, plus a 1 s hold after it stops. This only ever slows the arm, so it fails safe. But it changes lab timing and the RC build's behaviour. | `b9395a4:ros/wp3_health_caution.py:20,22,24`. `b9395a4:ros/etee_hold.py:381,2200` (on unless `--no-health-caution`). `308f663:versions/v3/wp3_live/policies.py:130,141,145`. `308f663:.../live_node.py:754` (the health topic carries `fallback_mode`). Tests: `test_twin_health_caution_engages_whenever_wp3_reports_side_only` and `test_wp3_reports_side_only_while_the_wrist_moves`. |
| A3 | Medium | **180° yaw fold on the boundary.** A Jenga layer laid across the row axis sits exactly on WP3's ±90° fold (`fold_yaw_rad`, ref = row yaw). About 50 % of successive reads flip the sign of the published yaw. The twin's pick fold maps [-90, 90) to itself, so it commands a wrist turn of up to 180° between two reads. WP3's own tracker is unaffected: `symmetry_yaw_diff_rad` gives 0 % association rejects. | `308f663:versions/v3/wp3_live/proposals.py:143`. `739d23a:ros/pick_place_sim.py:325`. `308f663:versions/v3/wp3_live/fusion_tracker.py:68`. Monte Carlo (c): σ=1° gives 50.7 % flips at 0° from the fold, 26.5 % at 1°, 4.6 % at 2° and 0 % at ≥5°. |
| A4 | Medium | **With only the wrist view, `merged_corroborated` cannot split a flush same-height pair.** The policy needs a validated depth step (≥2.5 mm and a face step ≥2.0 mm), or strong RGB plus side corroboration. The wrist view cannot supply side corroboration without a depth step. The pair becomes an `AmbiguousCluster`, and its tracks go OCCLUDED, then STALE after 1.8 s. They retire only after 60 s, or when the footprint is seen free. The bridge keeps STALE boxes at their last pose, so collision safety holds. But the WP5 snapshot is not commit-eligible while STALE. The "STALE ≥ 10 s" requirement is met (retirement at 60 s). | `308f663:versions/v3/wp3_live/policies.py:272`, `proposals.py:390,597`, `config.py:66,67,95,169,170`, `fusion_tracker.py:347`. `739d23a:ros/wp3_scene_bridge.py:206` (STALE keeps the last pose). Monte Carlo (b): P(split) is 0 % for a step ≤2 mm, 50 % at 2.5 mm, 100 % at ≥3 mm. Under the assumed occlusion durations: P(track STALE) 65 %, STALE ≥10 s 12 %, retired 0.1 %. |
| A5 | Low | **Wizard cancel and shutdown.** `calib_launcher` starts the wizard in a new session, so the wizard sits outside every process group that `twin.sh` records. `twin.sh stop_all` sends TERM, waits 1 s, then KILLs those groups. That cuts short the launcher's 8 s grace period for the wizard. The wizard's exit then depends on its own SIGTERM handler plus `PR_SET_PDEATHSIG`, which is best-effort (`except: pass`). The probe found no orphaned `register_board.py`, because bash 5.2 exec()s the last command of the `&&` list. If bash forks it instead, the probe shows the grandchild is orphaned and keeps subscribing to the cameras. `xdg-open`/`eog` viewers are never reaped (cosmetic). | `739d23a:ros/calib_launcher.py:83,143,172,195`. `739d23a:twin.sh:272-277`. `739d23a:ros/calib_wizard.py:135`. `audit/probe_wizard_cancel.py` (`as_in_calib_wizard`: survived=false; `forced_fork`: survived=true). |
| A6 | Low | **T#4 loads its environment late.** It sources `perception_env.sh` after the arm/MoveIt, `etee_hold` and `camera_tf` have started. Only processes started after that point get the Fast DDS profile and `RMW_IMPLEMENTATION`. This does no harm with the shipped profile, which keeps UDPv4. If the shell exports a non-Fast-DDS RMW, the script only warns. | `3c1fdf8:twin.sh:287,289,312,342` (spawns) vs `3c1fdf8:twin.sh:350` (source). `fastdds_shm_profile.xml` (UDPv4 kept). |
| A7 | Low (pre-existing) | `depth_objects.on_table_cal` checks for `T_flange_wrist_link` on `/twin/table_calibration`, but `wp3_table_tf` never publishes that key, so this path is dead. T#4's TF-tree check (`wrist_tf_is_dynamic`) covers the case. | `739d23a:ros/depth_objects.py:529`. `739d23a:ros/wp3_table_tf.py:56`. |
| A8 | Info | **P#4 changes live defaults.** The Z-buffer test is ON (12 mm) and batched inference is ON. YOLOE runs only on tripod and third when either is present, so T#2's wrist camera tile shows no mask outlines, and wrist-only hand masks are ignored while a side view exists. | `8c9d4d0:.../live_node.py:119`. `8c9d4d0:versions/v3/wp3_live/gpu_object_detector.py:184,491`. `308f663:versions/v3/wp3_live/gpu_object_detector.py:340-342`. |
| A9 | Info | **The hand-caution flags are safe in any merge order.** T#1 defaults to `HandClearanceConfig.mode='flat'`. T#3's `--hand-clearance-mode` defaults to `flat` and imports T#1's class inside `try/except`. So T#3 can merge before T#1 without changing behaviour. The single-frame hand caution has no hold: at `min_conf 0.40` / `max_age 0.60 s`, the 2 Dec `0.47` flicker passes. Thread 5's hysteresis PR covers this. | `ae9121b:ros/envelope_protection.py:514,797,799`. `b9395a4:ros/etee_hold.py:83,2197`. |
| A10 | Info | **T#6 and P#5 carry the same calibration report and JSON (`diff` is empty).** The guards are complementary: `register_board` refuses a seed rotation >45° (P#5), and `fit_table_tf` refuses a yaw jump >90° from the active epoch (T#6). A first touch-off still has no reference to compare against. | `5045772:versions/v3/scripts/register_board.py:25`. `9112847:ros/fit_table_tf.py:108`. |

## 3. Paired-PR schema and epoch checks

| Pair | Contract | Verdict |
|---|---|---|
| T#2 ↔ P#3 | `/wp3_live/gpu_detections.semantic_masks[]`: `camera_role`, `class_name`, `confidence`, `bbox_xyxy`, `image_wh`, `contour` (16 points) | Keys match (`998ac80:versions/v3/wp3_live/semantic_contours.py:84,85` vs `daf7d51:gui/semantic_overlay.py:44`). The roles match (`daf7d51:gui/semantic_overlay.py:19`). T#2 draws nothing if P#3 is absent. Only the wrist tile is affected by A8. |
| T#4 ↔ P#4 | `detections[].class_name/confidence/xyz_m`, `frame_id='jenga_table'` | The schema is unchanged by P#4. The Z-buffer reduces gripper labels bleeding onto blocks under the gripper, which is the input to T#4's gripper-leak filter. No conflict. |
| T#6 ↔ P#5 | `current_board_tf.json.diagnostics[role].seed_rotation_deg` (new), `calibration_epoch` yaw comparison | `calib_launcher.usable_reference` only needs `diagnostics` to be a non-empty dict, so the new key is compatible. The epoch comparison uses `calib_store.ACTIVE`. Both guards fail closed. |
| T#3 ↔ WP3 base | `/wp3_live/health.fallback_mode` | **Mismatch in intent.** See A2. |
| T#3 ↔ T#1 | `HandClearanceConfig`, `evaluate_semantic_caution(clearance=...)` | Compatible in either merge order (A9). The merged tests pass. |
