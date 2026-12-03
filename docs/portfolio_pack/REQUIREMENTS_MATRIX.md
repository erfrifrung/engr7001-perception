# Requirements matrix: WP3 perception ↔ WP2 digital twin

Author: Shadi (WP3). Written 3 Dec 2026 from the git and pull-request history of both repositories.

**Citation format.** `P@<sha>:<path>:<line>` is a line in `erfrifrung/engr7001-perception`; `T@<sha>:<path>:<line>` is a line in `erfrifrung/engr7001-digital-twin`. Bases: perception `v4-gpu-twin-v6` @ `308f663`, twin `main` @ `739d23a`. Open pull requests are cited as "P PR #n" or "T PR #n" with their head SHA. Every citation can be re-checked with `python3 docs/portfolio_pack/check_citations.py` (see [README](README.md)).

**Status words.** **Verified** = a test or measurement in the history shows it. **Partial** = shown in replay, simulation or unit tests, not yet on the rig with ground truth. **Not met** = measured and missed. **Open** = no evidence yet. **Planned** = test written down, not run.

---

## 1. Stakeholder requirements (SR)

| ID | Stakeholder need | Owner / consumer | Source |
|---|---|---|---|
| SR-1 | The arm must never be planned into a block that is physically there, even when perception cannot see it. | WP2 twin (collision world), lab supervisor | `P@308f663:versions/v3/docs/FAULT_MATRIX.md:6` (collision vs target rule) |
| SR-2 | A block pose handed to WP5 as a grasp or place target must be accurate enough to pick and stack a printed Jenga block. | WP5 controller | `P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:68` |
| SR-3 | Targets must be fresh: an old pose must not be used as if it were current. | WP5 | `P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:82` |
| SR-4 | Perception must say when it is unsure instead of guessing ("honest uncertainty"). | WP5, examiners | `P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:49-50` |
| SR-5 | A camera that has moved since calibration must not silently corrupt the shared scene. | WP2, WP3 | `P@308f663:versions/v3/README.md:13` |
| SR-6 | Perception must never command the robot. Only the twin's motion authority moves the arm. | Lab supervisor, WP2 | `P@308f663:README.md:39`, `T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:33-38` |
| SR-7 | The cell must run on the lab's own hardware at a defensible cost per cell. | Module budget, WP1 | hardware list: `T@739d23a:docs/YOLOE_ROCM_INTEGRATION_PLAN.md:60` |
| SR-8 | The system must be safe to run beside people, and lab data must be handled lawfully. | Supervisor, university, participants | see [ETHICS_PRIVACY_SECURITY_SAFETY.md](ETHICS_PRIVACY_SECURITY_SAFETY.md) |

## 2. Technical requirements (TR) and verification

Thresholds marked *provisional* were proposed by WP3 in the interface spec and are still waiting for WP2/WP5 signatures (`P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:88`).

### 2.1 Accuracy

| ID | Requirement | Traces to | Verification method | Current evidence | Status |
|---|---|---|---|---|---|
| TR-1 | Target XY error **≤ 3 mm** (extract lateral and place XY) | SR-2 | Printed-block ground truth: jig or 1:1 template, caliper-checked, ≥ 30 placements; report p50/p95 | Synthetic held-out set: 0 wrong poses at the 5 mm / 5° / 3 mm-Z gate across all methods (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:54`). Stationary cube on the rig: σ_xy = 0.09 / 0.12 mm over 2068 frames, but that is repeatability, not accuracy (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:42`). Wrist camera on the moving arm after the `2e774b4` fix: cubes within **~7 mm** of their at-Home positions (commit `2e774b4` message). | **Partial / not met on the moving wrist** (see [case study](DISCREPANCY_CASE_STUDY_2DEC.md)) |
| TR-2 | Target **\|Δz\| ≤ 2 mm** (extract) | SR-2 | Same trials; z of the top face against a caliper-measured stack height | Oblique-camera board-normal depth bias: tripod +4.77 mm, third +6.76 mm at 720p15 (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:21-22`); listed as open (`P@308f663:versions/v3/README.md:20`). | **Not met for oblique views** |
| TR-3 | Target **yaw ≤ 2°** (mod 180°) | SR-2 | Ground-truth trials at 0/30/45/60/90° pockets | Stationary cube σ_yaw = 0.02° (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:42`). Open audit finding F5: `fit_cuboid_top` snaps yaw to the row axis up to ~8° off-row (P PR #5, `versions/v3/docs/ASTRA_AUDIT_REPORT.md`, head `5045772`). | **Partial** |
| TR-4 | Calibration acceptance: hand-eye fit RMS ≤ 1.5 mm and ≤ 0.5°, held-out ≤ 2.5 mm, \|z residual\| ≤ 4 mm; touch-off RMS ≤ 3 mm, max ≤ 5 mm | SR-2, SR-5 | Unit tests on `calib_store.validate`; touch-off cross-check on the rig | Thresholds in code: `T@739d23a:ros/calib_store.py:35-38`, `T@739d23a:ros/calib_store.py:78-79`. NaN residuals used to pass every gate; fixed in T PR #6 (head `9112847`). Board reprojection 0.166–0.200 px for all three cameras (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:20`). | **Partial** (synthetic passed; touch-off on the lab arm blocked on 26 Nov: `P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:29`) |

### 2.2 Timing and state

| ID | Requirement | Traces to | Verification method | Current evidence | Status |
|---|---|---|---|---|---|
| TR-5 | Capture → consumer **age ≤ 150 ms** at p95 for WP5 targets (decision D2) | SR-3 | `observation_stamp_ns` vs receive time on the same host, 180 s soak | p50 121.6–128.3 ms, **p95 232.7–241.6 ms**, 307.2 ms in a 180 s soak; ~85 ms is camera/driver receive lag at 15 Hz (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:40-41`). | **Not met at p95**: bound to be renegotiated or receive lag fixed (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:61`) |
| TR-6 | Scene rate ≥ 12 Hz with three cameras; heartbeat at least every 0.25 s | SR-3 | `ros2 topic hz`, soak | 13.78 Hz (overlay off), 11.63 Hz (180 s soak) (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:37`); heartbeat rule `P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:12` | **Partial** (soak slightly below 12 Hz) |
| TR-7 | A block hidden by the arm or a hand stays an obstacle (`STALE`) for **≥ 10 s** and is only retired when its footprint is seen empty or after 60 s | SR-1 | Unit: hide a block 20 s + 5 s without depth; live: occlude with the arm ≥ 10 s | `OCCLUDED` hold 1.8 s (`P@308f663:versions/v3/wp3_live/config.py:95`); V3.2 retire rule `P@308f663:versions/v3/wp3_live/fusion_tracker.py:141-142` and `P@308f663:versions/v3/wp3_live/fusion_tracker.py:204`; "seen empty" means more than half a block height below the top (7.5 mm for a 15 mm block) on ≥ 90 % of observed cells (`P@308f663:versions/v3/wp3_live/free_space.py:24-25`, `P@308f663:versions/v3/wp3_live/free_space.py:50-51`). Test evidence: `P@308f663:versions/v3/docs/FAULT_MATRIX.md:21`. | **Verified (unit)**; live occlusion test **Planned**. Needs `retire_on_observed_free` on: V3.1 default is 3 s (`P@308f663:versions/v3/wp3_live/config.py:97`) |
| TR-8 | One physical block keeps one track id | SR-1, SR-4 | 15 min soak with printed blocks; count ids | 26 Nov soak produced 3203 ids for 3 objects; V3.2 merge rule (`P@308f663:versions/v3/wp3_live/fusion_tracker.py:414`) fixes it in unit tests (`P@308f663:versions/v3/docs/FAULT_MATRIX.md:27`) | **Verified (unit)**; live re-test **Open** |
| TR-9 | Identity-unsure blocks are flagged, not certified: `identity_ambiguous` / `ambiguous_clusters` / `STALE` never carry `snapshot_commit_eligible` | SR-4 | Contract tests; risk-coverage analysis of flagged vs certified errors | Fields and target rule: `P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:49-50`, `P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:67`. The brief's term `uncertain_id` maps to `identity_ambiguous` in the code (`uncertain_id` does not exist in either repo). | **Partial** (contract defined; error distribution not yet measured on real data) |

### 2.3 Calibration integrity and isolation

| ID | Requirement | Traces to | Verification method | Current evidence | Status |
|---|---|---|---|---|---|
| TR-10 | **Camera-mismatch isolation:** a camera whose table plane disagrees with its calibration by > 6° or > 15 mm at the workspace centre is not fused; 2.5–6° is reported `suspect`; none left ⇒ `status: calibration_mismatch` | SR-5 | Unit tests + real-bag replay; live bump test | Thresholds `P@308f663:versions/v3/wp3_live/calib_check.py:86-89`; real-bag result: first 2.5° threshold wrongly rejected the 12 Nov tripod, fixed thresholds keep it as `suspect` (`P@308f663:versions/v3/README.md:17-18`). Audit F10: many 10 mm-class bumps still pass the plane check (P PR #5 report). | **Verified (unit + bag)**; live fault injection **Open** |
| TR-11 | A recalibration while running starts a new `calibration_epoch` and old poses are dropped in WP3 and in the bridge | SR-5 | Node test with a changed `/tf_static`; bridge epoch test | `P@308f663:versions/v3/docs/FAULT_MATRIX.md:19`; bridge clears on either epoch: `T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:121-122` | **Verified (unit)** |
| TR-12 | The wrist camera's pose must follow the arm (TF parent `link_eef`, not the board) | SR-2, SR-1 | Move J2 away from Home and compare block positions with the at-Home positions | Fixed in `2e774b4` (`T@739d23a:ros/wrist_mount_tf.py:14`); mount sanity limit 0.30 m (`T@739d23a:ros/wrist_mount_tf.py:46`, `T@739d23a:ros/wrist_mount_tf.py:118-125`). Residual ~7 mm after the fix (commit message). | **Partial** |
| TR-13 | The table frame cannot silently flip 180° | SR-2, SR-1 | Monte Carlo of reversed corner labels | Reversed labels fit exactly as well (2000/2000 pass the RMS gate); fit refused > 90° from the active epoch in T PR #6 (`T@9112847:ros/fit_table_tf.py:108`); board-seed guard `SEED_MAX_ROTATION_DEG = 45` in P PR #5 (`P@5045772:versions/v3/scripts/register_board.py:25`) | **Partial** (first touch-off has no reference) |

### 2.4 Safety, architecture and commercial constraints

| ID | Requirement | Traces to | Verification method | Current evidence | Status |
|---|---|---|---|---|---|
| TR-14 | WP3 has zero MoveIt / robot-control imports | SR-6 | `verify_zero_moveit.py` static audit on every change | PASS in every PR in both histories, e.g. P PR #3, #4, #5 bodies | **Verified** |
| TR-15 | Learned (YOLOE) outputs are advisory only: they can slow the arm or label an obstacle, never delete one or speed the arm up | SR-1, SR-6 | Code review + unit tests | `T@739d23a:docs/YOLOE_ROCM_INTEGRATION_PLAN.md:129`; flat 0.35× cap, 0.6 s expiry `T@739d23a:ros/envelope_protection.py:442-462`; P PR #4 fixes a hand in front of a block relabelling the block | **Verified (unit)** |
| TR-16 | Non-`ok` WP3 messages never remove obstacles; a blind or silent WP3 holds removals | SR-1 | Live A/B against fake MoveIt | Original v5 bridge 10/13, patched 13/13 (commit `633c177`); faults #5, #7, #9 Pass (`P@308f663:versions/v3/docs/FAULT_MATRIX.md:14-18`) | **Verified (fake hardware)** |
| TR-17 | Live mode refuses to start without a measured table frame | SR-1 | Launcher branch test | `P@308f663:versions/v3/docs/FAULT_MATRIX.md:25` (commit `df2ace9`) | **Verified** |
| TR-18 | **BOM cost per cell** reported, with the 2- vs 3-camera trade-off | SR-7 | Costed BOM from purchase records | Hardware in the cell: 1 × D435i (wrist) + 2 × D435 (tripod, third) (`T@739d23a:WP3_HANDOFF.md:11-13`), Ryzen 5 5600 + Radeon RX 7650 GRE PC (`T@739d23a:docs/YOLOE_ROCM_INTEGRATION_PLAN.md:60`), xArm 6. No prices are recorded in either repository; see table 3. | **Open** |
| TR-19 | Every shipped model weight has a hash and licence manifest; weights are not committed | SR-8 | Loader refuses missing manifest | `P@308f663:versions/v3/wp3_live/gpu_object_detector.py:143-160`; licence string `P@308f663:versions/v3/scripts/prepare_yoloe_rocm.py:91` | **Verified** |
| TR-20 | Operator interfaces bind to loopback and reject foreign origins | SR-8 | Live 403 test | `T@739d23a:ros/etee_bridge.py:31-32`, `T@739d23a:gui/twin_gui_server.py:590-601`; live 403 result `T@739d23a:docs/MERGE_REPORT_v8_2.md:102` | **Verified (sim)** |
| TR-21 | No arm motion during calibration faster than 5 mm/s or above 2.5 N contact | SR-8 | Lease unit tests | `T@739d23a:ros/envelope_protection.py:330-331`, `T@739d23a:ros/etee_hold.py:476` | **Verified (unit)**; real-arm GUI recalibration not run (commit `739d23a` message) |

## 3. BOM template for TR-18

Quantities are from the repositories. Prices are deliberately left blank: none are recorded in either repo and I will not quote a number I cannot cite. Fill from the purchase order or the supplier page on the day of submission, and state the date.

| Item | Qty (3-camera cell) | Qty (2-camera option) | Unit price (£, ex VAT, date, source) | Note |
|---|---:|---:|---|---|
| Intel RealSense D435i (wrist) | 1 | 1 | | IMU used for the dwell gate |
| Intel RealSense D435 (tripod, third) | 2 | 1 | | the third view is seam evidence only (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:23`) |
| Wrist bracket (printed) | 1 | 1 | | nominal CAD pose, not measured (`T@739d23a:README.md:66`) |
| PC: Ryzen 5 5600, Radeon RX 7650 GRE | 1 | 1 | | GPU optional: CPU fallback is mandatory |
| USB 3 controller card (if cameras share a controller) | 0–1 | 0 | | recommended in `P@308f663:versions/v3/docs/FAULT_MATRIX.md:43` |
| Printed Jenga blocks (75 × 25 × 15 mm, PLA) | n | n | | |
| **Total** | | | | |

## 4. Traceability summary

| SR | Covered by TR | Weakest link today |
|---|---|---|
| SR-1 | TR-7, TR-8, TR-12, TR-15, TR-16, TR-17 | live occlusion ≥ 10 s not yet run on the rig |
| SR-2 | TR-1–TR-4, TR-12, TR-13 | no printed-block ground truth yet; oblique Z bias |
| SR-3 | TR-5, TR-6 | p95 age 232–307 ms vs 150 ms |
| SR-4 | TR-9 | error distribution of flagged vs certified poses not measured |
| SR-5 | TR-10, TR-11, TR-13 | pans/slides invisible to the plane check |
| SR-6 | TR-14, TR-15 | — |
| SR-7 | TR-18 | prices not recorded |
| SR-8 | TR-19–TR-21 | see the ethics document |
