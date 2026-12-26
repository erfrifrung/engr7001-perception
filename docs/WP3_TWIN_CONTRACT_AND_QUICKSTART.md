# ENGR7001 WP3 ↔ Digital Twin Integration Contract & Clean-Checkout Quickstart (8 Dec 2026)

This document defines the single clean-checkout launch path, the ROS 2 topic/frame/calibration contract between **WP3 (`engr7001-perception`)** and **WP2 (`engr7001-digital-twin`)**, and the measured verification boundary separating offline WSL/Colab checks from physical lab-only hardware tests.

---

## 1. Clean-Checkout Quickstart (Hazem / Lab PC)

Clone both repos as siblings (or set `WP3_DIR=/path/to/engr7001-perception/versions/v3`):

```bash
git clone -b release/wp3-twin-8dec-verified https://github.com/erfrifrung/engr7001-perception.git
git clone -b release/wp3-twin-8dec-verified https://github.com/erfrifrung/engr7001-digital-twin.git
```

### A. Simulation (zero real hardware, zero host calibration required)

```bash
cd engr7001-digital-twin
ROS_DOMAIN_ID=88 TWIN_LOG_ROOT=/tmp/twin_sim bash twin.sh --sim --fake-cameras --gui-port 8000
# Stop cleanly:
ROS_DOMAIN_ID=88 TWIN_LOG_ROOT=/tmp/twin_sim bash twin.sh --cleanup
```

### B. Isolated Bag Replay (simulated arm only; `/joint_states` & `/tf` excluded from bag)

```bash
ROS_DOMAIN_ID=88 TWIN_LOG_ROOT=/tmp/twin_replay bash twin.sh --replay /path/to/raw_bag --gpu off
```

### C. Physical Lab PC (Hazem / Shadi ONLY — E-stop in reach, supervisor present, typed `YES`)

```bash
pkill -f realsense2_camera_node
cd ~/digital_twin_v5 && sg render -c "bash twin.sh --real --live --perception hybrid --pc-detail high"
# For 45x45x38 mm wooden cubes (keeps robot self-filter + FK moving-wrist safety ON):
pkill -f realsense2_camera_node
cd ~/digital_twin_v5 && sg render -c "bash twin.sh --real --live --perception hybrid --pc-detail high --wp3-profile wood"
```

### Advisory Mode Resolution (`twin.sh`)

| Flag combination | Resolved `advisory_mode` | Point cloud & stitcher behaviour |
|---|---|---|
| Explicit `--advisory-mode off\|throttled\|on` | Exact flag value | Explicit flag always wins (`off` constructs zero advisory workers and spawns zero child processes; GUI shows `Point cloud off (advisory off)`). |
| `--pc-detail high` (no explicit `--advisory-mode`) | `on` | Out-of-process 3-cam stitcher (`WP3_STITCH_PROCESS=1`) on its own 10 Hz timer (`WP3_STITCH_HZ=10`), 2/5 mm voxels, up to 120k ROI-first points. |
| `--live` or `--replay` (default detail) | `throttled` | Out-of-process stitcher throttled via `SubmitThrottle` (`--stitch-min-period-s 2.0`). |
| `--sim` (no `--live`/`--replay`) | `off` | Zero advisory overhead. |

### Instant Runtime Fallbacks (no code edits)

- **Disable child stitch process:** prefix `WP3_STITCH_PROCESS=0` before `bash twin.sh ...` (reverts to in-process thread worker).
- **Disable all advisory workers for strict latency profiling:** pass `--advisory-mode off --max-pose-age-ms 150`.
- **Revert to printed-Jenga block profile:** omit `--wp3-profile wood`.

---

## 2. WP3 ↔ Digital Twin Contract

### Frames

| Frame | Owner | Meaning |
|---|---|---|
| `world` (`link_base`) | Robot / MoveIt | Single planning-scene authority frame; all MoveIt obstacles (`wp3_*`, `obj_*`, `board`) live here. |
| `jenga_table` | Twin `wp3_table_tf.py` | Touched-off workspace/board origin (`ros/wp3_table_tf.yaml`, Step B RMS < 3 mm, max < 5 mm). Manual fallback (`epoch 0`) triggers loud `MANUAL TABLE` banner in GUI. |
| `tripod_link`, `third_link` | Twin `wrist_mount_tf.py` | Fixed camera mounts under `jenga_table` from validated `current_board_tf.json` (Step A, 180° orientation guard active). |
| `wrist_link` | Twin `wrist_mount_tf.py` | Mounted dynamically under `link_eef` using Step A recorded `joint_positions` (`cal_pose()`); stamped TF lookup uses `rclpy.duration.Duration(seconds=0.05)` and never falls back to `"now"` while moving. |

### ROS 2 Topics & Ownership

| Topic | Type | Publisher → Subscriber | Contract & Safety Rules |
|---|---|---|---|
| `/wp3_live/scene_observation` | `std_msgs/String` (JSON) | WP3 `live_node` → Twin `wp3_scene_bridge` (`--use-scene-json`) | Atomic snapshot carrying `observation_stamp_ns`, `publish_stamp_ns`, `calibration_epoch`, `status`, and `tracks[]` with measured footprints (`dims_mm`, `dims_source`). If `pose_age_at_receipt_ms > max_pose_age_ms`, the bridge rejects the update and **preserves** existing obstacles (never deletes occupied space on stale data). |
| `/wp3_live/health` | `std_msgs/String` (JSON) | WP3 `live_node` → Twin `calib_launcher` + `twin_gui_server` | Carries `calibration_epoch` (camera-fit acknowledgement `#rN`), `camera_health`, `fallback_mode`, `gpu_telemetry.{advisory_mode, stitcher_backend, stitcher_ms, stitch_worker, stitch_ipc_ms}`. GUI dims badge (`WP3 quiet N s`) if silent > 3 s. |
| `/wp3_live/stitched_cloud_bin` | `std_msgs/UInt8MultiArray` (WP3C v2) | WP3 `live_node` (process worker) → Twin GUI WS `:9091` | Binary point cloud (`<= 120k` points, ROI-first budget >= 80%, `scene3d.js` `_cleanCloud()` speckle filter on splats). |
| `/wp3_live/gpu_detections` | `std_msgs/String` (JSON) | WP3 `live_node` → Twin `depth_objects` | 3D `robot_gripper` centroids transformed via `gripper_points_world()`; ground-gated `is_semantic_gripper_leak()` never deletes grounded table blocks. |
| `/twin/motion_request` | `std_msgs/String` (JSON) | Clients / `calib_wizard` → `motion_gate` → `etee_hold.py` | **Single motion authority.** `etee_hold.py` is untouched; MoveIt/driver is never bypassed. |
| `/twin/calib_session` | `std_msgs/String` (JSON, `TRANSIENT_LOCAL`) | Twin `calib_launcher` → `twin_gui_server` (`/rc_state.json`) | Server-side calibration state machine; browser refresh rebuilds full wizard & fit acknowledgement state. |

### Obstacle Lifecycle Semantics (`depth_objects.py` + `wp3_scene_bridge.py`)

- **Hybrid suppression (`HYBRID_PAD_M = 12 mm`, `HYBRID_PAD_Z_M = 12 mm`):** Height-gated suppression suppresses depth cells around corroborated `wp3_*` blocks up to `top_z + 12 mm` while keeping hands/tools above or beside the block visible. Confirmed `obj_*` duplicates covered `>= 50%` by WP3-explained cells retire cleanly within `DROP_MISSES = 6` updates.
- **Object permanence & slide re-acquisition:** Hidden (`occluded`) confirmed tracks stay in place and are never pulled onto adjacent detections (`_reacquire` skips occluded candidates inside the loop). Visible slid cubes keep their track ID instead of spawning ghosts; `unclear` ghosts cap at `UNCLEAR_MAX = 8` updates.

---

## 3. Version Comparison & Measured Evidence

| Lineage | Key Capabilities | Status in Unified 8 Dec Release |
|---|---|---|
| Public `main` (`79fbb96` / `739d23a`) | V4 GPU stitcher baseline + initial Recalibrate button | Superseded (lacked P0 pose-age, calib session state, depth levelling, thread locks) |
| `lab-4dec-p0` (`a12c2a4` / `c0d6444`) | `advisory_mode`, `dims_measured`, `--max-pose-age-ms`, 180° board guard, `calib_session.py`, height-gated 12 mm hybrid mask, ground-gated gripper-leak filter, `silent_failures` counters | **Preserved 100%** |
| 4 Dec Lab (`1b029d3` / `v9.4`) | `dwell_gate` lock, ROI-first point budget + `WP3_STITCH_*`, decoupled `WP3_STITCH_HZ` timer, per-camera RANSAC levelling, multi-view agreement, board support surface, object permanence, `scene3d._cleanCloud()`, `MultiThreadedExecutor(4)`, `cal_pose()` | **Merged & Verified** |
| 8 Dec Hardened (`lab_8dec` + review) | Out-of-process `stitch_process.py` (thread-safe `AutoStitchWorker._lock`, zero pipe FD leaks, lazy parent GPU init), safe `wooden_cubes_live.json`, `_reacquire()` occluded-filter fix, AABB-culled `near_segments`, GUI Objects row / folded logs / stale & advisory-off badge / `?` help, `test_twin_grasp.py` pytest fix | **Merged & Verified** |

### Offline / WSL ROS 2 Jazzy Verified on 8 December (`ROS_DOMAIN_ID=88`, Intel i7-1185G7)

- **WP3 full suite:** 156 passed, 2 skipped, 3 xfailed (incl. real-ROS `test_stitch_decoupled.py`, `test_v32_node_calibration.py`, `test_ros2_display_node.py`, `test_stitch_process.py` (incl. mid-run `SIGKILL` fallback + zero FD leak + `advisory_mode=off` zero child processes + `dwell_gate` concurrency stress).
- **Twin full suite:** **132 passed, 2 skipped, 1 xfailed** (zero failures across Tier-1 safety, depth regressions, 11 depth phantom/permanence/slide/hybrid tests, calibration session/fallback, scene-bridge pose-age, calibration Monte Carlo, and offline suites; `etee_hold.py` diff empty).
- **Combined WP3 ↔ Twin live ROS 2 Jazzy gate:** 25/25 active observations received with `unknown_age_active = 0`, stale-pose guard verified, mid-run `SIGKILL` of stitch child switched seamlessly to thread fallback (15 additional clouds published post-kill, zero lost tracks), and `/wp3_live/health` propagated cleanly to `twin_gui_server.run_summary()`.
- **Real 2 Dec lab bag parity (`raw_20261202_201409_0.db3`, 6 s window, 59 synced 2-cam sets, 12 parity sets checked):** Out-of-process stitcher matched in-process stitcher with **`max_xyz_diff_m = 0.0`**, identical RGB & per-view counts (~43,977 pts/frame), and **15.88 ms** median IPC overhead.

### Physical Lab Hardware Only (NOT Claimed from Offline Runs)

- Live glass-to-bridge `<= 150 ms` p95 pose age on the AMD RX 7650 GRE (ROCm `torch_rocm`) with 3 physical USB 3.0 `5000M` RealSense D435i cameras (`global_time_enabled:=true`).
- Live Step B fingertip touch-offs and `<= 3.0 mm` physical table-plane residual check.
- Any physical xArm 6 motion (`--real`), pick-and-place verification, or autonomous X–Y sweep under E-stop supervision.
