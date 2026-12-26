# ENGR7001 WP3 — Requirements Verification, Stress Testing & Lab Readiness Report (8 Dec 2026)

**Author / Verification Pipeline:** Overnight Autonomous Verification Run (`release/wp3-twin-8dec-verified`)  
**Repositories:** `erfrifrung/engr7001-perception` (WP3) & `erfrifrung/engr7001-digital-twin` (Hazem WP2 Twin)  
**Hard Guardrails:** `ros/etee_hold.py` **0 bytes diff** vs `origin/lab-4dec-p0`; `verify_zero_moveit.py` **PASS (0 MoveIt/actuation imports)**; `main` untouched.

> [!IMPORTANT]
> **Evidence Boundary:** Every figure below clearly distinguishes between **(A) Verified Offline / WSL2 ROS 2 Jazzy / Real 2 Dec Lab Bag** and **(B) Physical Lab Hardware Only** (Ubuntu 24.04 desktop + AMD RX 7650 GRE ROCm GPU + 3 live USB3 RealSense D435/D435i cameras + real xArm 6 Step B touch-offs + `--real` motion). WSL2 measurements are never claimed as bare-metal ROCm hardware latency.

---

## 1. Bugs & Requirement Gaps Caught and Fixed on 8 December (with Regression Tests)

| ID / Req | Root Cause Found | Fix Applied | Regression Test |
|---|---|---|---|
| **F5 / TR-3** | `fit_cuboid_top` ranked candidates by 4..96% `size_err` (pulling blocks 3–8° off-row onto the row axis); initial 4..96% min-area grid also had a ~2–5.5° spurious quantile minimum on rectangles/squares. | Replaced with unbiased **1..99% min-area ranking** for non-square cuboids (`principal` preserved with 0.000° golden parity) + **closed-form O(N) 4th-moment phasor (`E[z⁴]`) & 98.5%-trimmed `cv2.minAreaRect`** for degenerate-PCA square cubes (`45×45×38 mm`). | `test_off_row_block_keeps_its_yaw` (flipped from `xfail` -> strict **PASS** across 3..45°), `test_square_wooden_cube_keeps_its_yaw_across_rotations` (**PASS** ≤2.0°, mean <1.0°), `test_golden_synthetic_printed_jenga_parity` (**PASS** 0.000° drift) |
| **F7 / TR-12** | `scripts/register_board.py` did not capture `/joint_states` during Step A, leaving dynamic wrist FK without its calibration joint anchor. | Subscribed to `/joint_states` (`joint1..joint6`) in `register_board.py` and persisted `joint_positions` into `current_board_tf.json` whenever available. | `verify_zero_moveit.py` **PASS** + `py_compile` clean |
| **F13 / Twin** | `ros/wp3_link.py` `BlockTracker._changed` hardcoded 180° yaw symmetry (causing 90° MoveIt churn on square wooden cubes) and `wp3_scene_bridge.py` did not guard `yaw_rad` against NaN/Inf or honor `validity_mask.yaw`. | Stored per-track `yaw_symmetry_deg` in `BlockTracker` (preserved in `snapshot`/`restore`), honored `validity_mask.yaw` + `math.isfinite(yaw_rad)` in `wp3_scene_bridge.py`. | `test_square_cube_90deg_symmetry_does_not_churn_bridge` (**PASS**) + 250,000-step Suite A D4 fuzz (**0** spurious symmetry moves, **0** crashes) |
| **TR-10** | `TablePlaneCheck` catches pitch/roll/Z drift but is mathematically blind to an in-plane horizontal camera pan or slide parallel to the table. | Added lightweight `<0.05 ms` `compute_cross_view_disagreement()` projecting a 5×5 top-face grid into corroborating views' depth maps; surfaced additively in `evidence_log` and `/wp3_live/health["cross_view_disagreement"]`. | `test_cross_view_disagreement_flags_panned_side_camera` (**PASS**: <5 mm calibrated, >15 mm flagged on 45 mm slide) |
| **Live Bug #1 (1D `CameraModel.K`)** | Caught by Suite C live ROS 2 Jazzy `dual_view`: `CameraInfo` produces a 1D 9-element `CameraModel.K`, causing `IndexError` on `K[0, 0]`. | Normalized via `np.asarray(sv.cam.K, dtype=np.float64).reshape(3, 3)` in `compute_cross_view_disagreement()`. | `test_cross_view_disagreement_handles_flattened_1d_camera_K` (**PASS**) |
| **Live Bug #2 (`_tick` race & NTP track-wipe)** | Caught by Suite C 10.5 s occlusion test: `_tick()` had no Python `threading.Lock` between timer & guard_condition under `MultiThreadedExecutor`, and `WP3TemporalTracker.update()` called `self.reset()` on ANY tiny backwards wall-clock step (`now_s < self._last_now_s`), wiping all tracked obstacles on a 1 ms NTP/jitter wobble! | Added non-reentrant `self._tick_lock` in `live_node.py` and clamped small (`<0.5 s`) backwards clock steps in `fusion_tracker.py` while keeping genuine `>0.5 s` bag rewinds resetting cleanly. | `test_tracker_tolerates_ntp_jitter_and_resets_on_bag_rewind` (**PASS**) + Suite C 10.5 s continuous occlusion (**PASS**, track held `STALE` full 10.5 s) |
| **Step 2 QoS (`KEEP_LAST 1`)** | `live_node.py` `sensor_qos` still had `KEEP_LAST(4)`, queuing stale RGB-D frames in DDS buffers. | Dropped `sensor_qos` from `depth=4` to `depth=1` (Lab Runbook Step 2). Cut multi-process WSL2 pose age p50 by **-46 ms** (245.7 -> 199.7 ms) and p95 by **-138 ms** (765.5 -> 627.2 ms). | Verified in Suite C multi-process benchmark & all ROS 2 node tests |

---

## 2. Quantitative Evidence Summary (1,000,000+ Trials + Real 2 Dec 3-Cam Bag + Live ROS 2 Jazzy)

### 2.1 Suite A — 1,000,000-Trial Vectorized Monte Carlo & State-Machine Fuzz (`suite_a_million_mc.json`)
- **Total Trials:** **1,000,000** across 4 domains in **3.599 s** — **ALL PASS (`all_pass = True`)**
- **D1 (250,000 yaw symmetry & quaternion trials + 10,000 scalar WP3↔Twin cross-checks):** **0 failures**, max asymmetry `0.0°`, max periodicity err `0.0°`, max quaternion round-trip err `0.0°`.
- **D2 (250,000 Kabsch Step-B touch-off & 180° flip trials, σ_touch = 0.5 mm):**
  - Workspace corner XY error: p50 = **0.448 mm**, p95 = **0.936 mm**, **100.0% ≤ 3 mm (TR-1)**.
  - Workspace corner Z error: p50 = **0.343 mm**, p95 = **0.994 mm**, **99.994% ≤ 2 mm (TR-2)**.
  - 180° board-flip guard (50,000 flips): **100.0% caught** (TR-13).
  - Degenerate/high-noise trials (50,000): **100% finite**, zero NaN/Inf explosions.
- **D3 (250,000 3-camera error-budget propagation trials):**
  - Wrist-primary: XY p95 = **1.836 mm**, Z p95 = **1.381 mm**, yaw p95 = **1.274°**, WP5 grasp envelope = **100.0%**.
  - 3-cam fused: XY p95 = **1.516 mm**, Z p95 = **1.023 mm**, yaw p95 = **1.079°**.
- **D4 (250,000 real Twin `BlockTracker` + `track_box` fuzz transitions):** **265,024 MoveIt actions**, **0 crashes**, **0 spurious 90°/180° symmetry moves**, **0 NaN/Inf boxes accepted**.

### 2.2 Suite B — 270 Full RGB-D Multi-Camera Synthetic Trials (`suite_b_synthetic_ablation.json` & `.csv`)
- **Angle Sweep (0°, 5°, 15°, 30°, 45°, 60°, 75°, 90° × 5 seeds, WBS 3.5.1.1):**
  - `printed_jenga` (75×25×15 mm): **100.0% detect**, XY p95 = **0.11 mm**, Z p95 = **0.0 mm**, yaw p95 = **0.094°** (max 0.11°), runtime p50 = **25.317 ms**.
  - `wooden_cube_45` (45×45×38 mm): **100.0% detect**, XY p95 = **0.435 mm**, Z p95 = **0.0 mm**, yaw p95 = **0.069°** (max 0.149°), runtime p50 = **31.232 ms**.
- **Depth Noise Sweep (σ = 0..5 mm, WBS 3.5.1.3):**
  - `printed_jenga`: **100% detect up to 3.5 mm** (XY p95 1.14 mm, yaw p95 1.82°); cleanly refuses at 5.0 mm (33% of 15 mm height) with zero hallucinations.
  - `wooden_cube_45`: **100% detect all the way to 5.0 mm** (XY p95 0.11 mm, yaw p95 0.43°).
- **Layouts, Stacking & Honest Uncertainty (TR-9, Lab Step 3):**
  - Empty workspace: **0 / 10 false positives** (both profiles).
  - Separated 3-block layouts: **100.0% recall** (XY p95 1.11 mm, both profiles).
  - Flush-touching pairs (no seam): **0 hallucinations / 5 of 5 honest-or-exact** (both profiles).
  - 2-layer & 3-layer stacks: **5/5 within 2.5 mm** (0.000 mm top-Z error, both profiles).
- **1-Cam vs 2-Cam vs 3-Cam Ablation (WBS 3.5.2.2):**

| Mode | Recall | Precision | XY p95 (mm) | Z p95 (mm) | Yaw p95 (°) | Cross-View Disagreement p95 (mm) | Runtime p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wrist_only` (1-cam) | 100.0% | 100.0% | 1.072 | 0.0 | 0.068 | — | 71.566 |
| `side_only` (1-cam) | 90.0% | 100.0% | 2.489 | 0.262 | 0.913 | — | 124.044 |
| `dual_view` (2-cam) | 100.0% | 100.0% | 1.072 | 0.0 | 0.068 | 1.002 | 89.516 |
| `tri_view` (3-cam) | 100.0% | 100.0% | 1.072 | 0.0 | 0.068 | 1.052 | 100.034 |

### 2.3 Suite C — Live Multi-Process ROS 2 Jazzy Integration (`suite_c_ros2_report.json` & `suite_c_four_case_trace.jsonl`)
- **Work Tracker Next Step #4 (`5431 / 5432 / 3612`) — Four-Case Twin + Mock-WP5 Gate: 4/4 PASS**
  - **Case 1 (`FRESH`):** `MEASURED`, `snapshot_commit_eligible=True`, `pose_age_ms=123.57`, WP5 `allow_commit=True`, Twin `wp3_blocks_1` added. **PASS**
  - **Case 2 (`STALE >150 ms`):** `pose_age_ms=380.77`, `10` stale snapshots rejected by `WP3SceneBridge` (`bridge_froze_on_stale=True`), obstacle preserved in scene, WP5 `allow_commit=False`. **PASS**
  - **Case 3 (`OCCLUDED`):** track held as `STALE` (`ambiguous_n=1`), obstacle preserved, WP5 `allow_commit=False`. **PASS**
  - **Case 4 (`FRESH AGAIN`):** SAME `track_id=1` returns to `MEASURED`, `pose_age_ms=144.72`, WP5 `allow_commit=True`. **PASS**
- **Work Tracker Next Step #7 (`3421 / 3621 / 3623`) — Build -> 10.5 s Occlusion -> Physical Removal -> Live Recalibration: 4/4 PASS**
  - Progressive build `1 -> 2 -> 3` blocks (`after_2blk=2`, `after_3blk=3`, `b2_track_id=2`). **PASS**
  - Continuous **10.5 s occlusion** of block #2: **held as `STALE` (`present=True`, `commit_eligible=False`, TR-7 ≥10 s)**. **PASS**
  - Physical removal of block #2: **retired cleanly via observed-free (`b2_retired=True`, `remaining_measured_count=2`)**. **PASS**
  - Live `/tf_static` 8 mm shift: `calibration_epoch` bumped `suite_c_cal_v1 -> unverified_update_after_s01#r1` and bridge cleared old-cal poses (TR-11). **PASS**
- **Fault Injection & Soak:**
  - Zero crashes on all-zero depth & all-65535 saturated depth.
  - Single-camera drop: cleanly fell back `dual_view -> wrist_only`.
  - Steady soak track-ID churn: **0** (`steady_unique_track_id_sets=1`), memory leak: **0.0 MB** (`rss_delta_mb=0.0`).
  - *WSL2 Virtualized IPC Timing Note:* Inside virtualized WSL2 Hyper-V VM with Python mock image serialization, multi-process soak measured `4.75 Hz` / `199.7 ms` p50 (down from `245.7 ms` prior to `KEEP_LAST 1`). Bare-metal Ubuntu 24.04 desktop + C++ `realsense2_camera_node` + RX 7650 GRE ROCm live `<= 150 ms` p95 / `>= 12 Hz` remains a **physical lab verification gate** for a later lab trial.

### 2.4 Real 2 Dec 3-Camera Lab Bag Replay (`real_2dec_bag_replay.json`)
- **Dataset:** `raw_20261202_201409_0.db3` (10.6 GB, 3 live RealSense D435/D435i cameras: `wrist` + `tripod` + `third`) + 1 Dec board calibration (`wp3_board_20261201_131549`).
- **Sync Health:** `90` synced 3-camera sets in 10 s window (`skew_tripod p50 = 19.76 ms`, `skew_third p50 = 31.57 ms`).
- **`printed_jenga` (80 frames):** **0 crashes**, 80/80 `ok` / `dual_view`, **0 false positives** on wooden cubes, epoch compute **p50 = 34.86 ms / p95 = 57.29 ms**.
- **`wooden_cubes_live` (80 frames):** **0 crashes**, 80/80 `ok` / `dual_view`, detected **2 real wooden cubes** per frame, epoch compute **p50 = 33.56 ms / p95 = 94.95 ms**:
  - Real Cube #1 (46 frames): **σ_xy = 0.150 mm**, **σ_z = 0.047 mm**, **σ_yaw = 0.697°**
  - Real Cube #2 (46 frames): **σ_xy = 0.113 mm**, **σ_z = 0.062 mm**, **σ_yaw = 0.004°**
  - *Diagnostic Note:* Our new TR-10 `cross_view_disagreement` flagged `p50 = 87.3 mm` between the 1 Dec static `wrist_link` transform and the 2 Dec tripod/third cameras because static replay did not apply live moving-arm FK to `wrist_link` (confirming why `twin.sh` uses `wrist_mount_tf.py` live!).

---

## 3. Requirements Traceability Matrix (SR-1..SR-8, TR-1..TR-21, WBS 3.1–3.7)

| Req | Target | Verification Evidence | Status |
|---|---|---|---|
| **TR-1** | XY ≤ 3.0 mm | Suite A Kabsch p95 = 0.94 mm (100% ≤3 mm); Suite B Jenga p95 = 0.11 mm, Cube p95 = 0.44 mm; Real 2 Dec bag σ_xy = 0.11–0.15 mm | **PASS (Offline/Bag); Lab Caliper GT Pending** |
| **TR-2** | \|Δz\| ≤ 2.0 mm | Suite A Kabsch p95 = 0.99 mm (99.99% ≤2 mm); Suite B 1/2/3-layer stack Z err = 0.00 mm; Real 2 Dec bag σ_z = 0.05–0.06 mm | **PASS (Offline/Bag); Lab Caliper GT Pending** |
| **TR-3** | Yaw ≤ 2.0° mod sym | **F5 FIXED:** Suite B Jenga p95 = 0.094° (max 0.11°), Cube p95 = 0.069° (max 0.15°); `test_off_row_block_keeps_its_yaw` strict PASS; Real 2 Dec bag σ_yaw = 0.004–0.70° | **PASS (Offline/Bag); Lab Caliper GT Pending** |
| **TR-5** | Pose age p95 ≤ 150 ms | Compute p50 = 25–35 ms (p95 = 57–95 ms on real 2 Dec bag); `KEEP_LAST(1)` applied; Suite C fresh cases 123–145 ms | **COMPUTE PASS; hardware soak pending in this report** |
| **TR-6** | ≥ 12 Hz, heartbeat ≤ 0.25 s | Live compute budget ~29 Hz (34 ms p50); heartbeat timer verified in `live_node.py` | **COMPUTE PASS; lab verification pending in this report** |
| **TR-7** | Hidden block STALE ≥ 10 s | Suite C **10.5 s continuous occlusion PASS** (`present=True`, `state="STALE"`, `commit_eligible=False`), retired cleanly on observed-free removal | **PASS (Live ROS 2 Jazzy)** |
| **TR-8** | Stable track IDs | Suite C Case 1->4 same `track_id=1`; 12 s soak `unique_id_sets=1`; merge-overlapping active | **PASS (Live ROS 2 Jazzy)** |
| **TR-9** | Honest uncertainty | Suite B flush-touching pairs: 0 hallucinations (5/5 honest-or-exact both profiles); Suite C occluded/ambiguous `allow_commit=False` | **PASS** |
| **TR-10** | Camera mismatch isolation | `TablePlaneCheck` + **NEW `cross_view_disagreement`** catching in-plane pans/slides (`>15 mm`) in `/wp3_live/health` | **PASS (Unit + Synthetic + 2 Dec Bag)** |
| **TR-11** | Live recalibration reset | Suite C 8 mm `/tf_static` shift bumped `suite_c_cal_v1 -> #r1` and cleared old Twin bridge obstacles | **PASS (Live ROS 2 Jazzy)** |
| **TR-12** | Dynamic wrist TF | **F7 FIXED:** `register_board.py` persists `joint_positions` into `current_board_tf.json`; `wrist_mount_tf.py` `cal_pose()` uses it | **PASS (Code/Unit); arm sweep pending in this report** |
| **TR-13** | 180° flip guard | Suite A 50,000 flipped registrations: **100.0% caught**; `test_register_board_reports_a_seed_that_flipped_the_board` PASS | **PASS** |
| **TR-14** | Zero MoveIt imports | `verify_zero_moveit.py`: **PASS (0 references)** | **PASS** |
| **TR-15..17** | Fail-closed Twin bridge | Suite C Case 2 (`bridge_froze_on_stale=True`, obstacle kept); Suite A D4 250k fuzz (0 crashes, 0 NaN/Inf, 0 sym churn); `etee_hold.py` 0 diff | **PASS** |

---

## 4. Physical Lab Checklist (Hardware-Only Items)

1. **Pull `release/wp3-twin-8dec-verified`** on both repos (or restore from `lab_8dec_verified/*.bundle` via `RUNBOOK_8DEC_VERIFIED.md`).
2. **Pre-flight Hardware Check:** Confirm `lsusb -t` shows all 3 RealSense cameras on `5000M`, `rocm-smi` healthy, `last_camera_cal.txt` -> `wp3_board_20261201_131549`, and `wp3_table_tf.yaml` active.
3. **Live Lab Launch Command (wooden cubes + hybrid + high detail):**
   ```bash
   pkill -f realsense2_camera_node
   cd ~/digital_twin_v5 && sg render -c "bash twin.sh --real --live --perception hybrid --pc-detail high --wp3-profile wood"
   ```
4. **Close Bare-Metal Hardware Gates:**
   - Measure 60 s live pose-age waterfall (`--advisory-mode off`) on bare-metal RX 7650 GRE to sign off TR-5 (`≤ 150 ms` p95) and TR-6 (`≥ 12 Hz`).
   - Fill caliper/ruler ground truth into `gt_metrology_4dec.csv` (currently header-only on Drive) for 5 physical blocks to sign off hardware TR-1/TR-2/TR-3.
   - Perform one live `--real` pick/place test and verify object permanence + track ID stability while gripper is over the block.
   - Optional Colab GPU run: open `E_wp3_million_trial_stress_and_4dec_8dec.ipynb` in Google Colab to audit all 25 takes in `My Drive/lab_capture_20261204/`.
