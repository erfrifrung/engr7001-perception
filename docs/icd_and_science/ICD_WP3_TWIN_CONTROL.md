# ICD: WP3 perception ↔ digital twin ↔ control (code-verified)

| | |
|---|---|
| Document | `ICD_WP3_TWIN_CONTROL.md`, revision 1, 3 Dec 2026 |
| Verified against | `erfrifrung/engr7001-perception` branch `v4-gpu-twin-v6` @ `308f663ab3377d739ed68fb88faa2e47f7501e21`; `erfrifrung/engr7001-digital-twin` `main` @ `739d23add47f0c1da6504a1dcdfd18e3f08e2026` (contains `2e774b4`) |
| Open PRs considered | perception #3 (`998ac80`), #4 (`8c9d4d0`), #5 (`5045772`); twin #1–#6. Only additive changes noted in §9. |
| Supersedes | nothing. It refines `versions/v3/docs/INTERFACE_SPEC_V1.md` (schema `wp3_scene_observation_v2.1`), which stays the signed schema. Where the two differ, the code wins and the difference is listed in §10. |

Path conventions: `P:` = perception repo, `T:` = twin repo. `live_node.py` = `P:versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py`. Every value below was read from the line cited; `docs/icd_and_science/test_error_budget_model.py::test_cited_constants_still_match_code` re-checks the numeric ones so this document fails CI if the code drifts.

---

## 1. Deployment and transport

| Item | Value | Source |
|---|---|---|
| ROS distribution | Jazzy | `P:versions/v3/scripts/launch_live.sh:124`, `P:versions/v3/scripts/lab_env.sh:3` |
| Domain | `ROS_DOMAIN_ID=67` (default, overridable by env) | `launch_live.sh:121`, `lab_env.sh:4` |
| Discovery | `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` | `launch_live.sh:122`, `lab_env.sh:5` |
| RMW | `rmw_fastrtps_cpp`, Fast DDS profile `fastdds_shm_profile.xml` (32 MiB SHM segment + UDPv4, builtin transports off) | `lab_env.sh:6-7`; `P:versions/v3/ros2_ws/src/wp3_live_perception/config/fastdds_shm_profile.xml:9,22-25` |
| Hosts | M1: WP3 node, twin bridge and `move_group` on one desktop. Cross-host needs a separate agreement (clock sync, discovery). | `P:versions/v3/docs/INTERFACE_SPEC_V1.md:13` |
| Clock | ROS time, ns. Same host, so `age_ms = now − observation_stamp_ns` needs no sync. | `INTERFACE_SPEC_V1.md:15` |
| Cameras | RealSense D435/D435i, launched per role by `start_camera.sh wrist\|tripod\|third SERIAL`: namespace `/perception/<role>`, colour and depth 1280×720 @ 15 Hz, `align_depth.enable:=true`, `enable_sync:=true`, IR and pointcloud off. **No `enable_gyro`/`enable_accel`.** | `P:versions/v3/scripts/start_camera.sh:17-21` |

Security note: domain 67 with `LOCALHOST` discovery limits the attack surface to processes on the lab desktop, but DDS has no authentication here (no SROS2 keystore is configured anywhere in either repo). Any local process on domain 67 can publish `/wp3_live/scene_observation` or `/tf_static`. The twin's mitigations are content checks (status, epoch, `gpu_only` filtering), not authentication.

## 2. Topic table

QoS shorthand: **R** = RELIABLE, **BE** = BEST_EFFORT, **V** = VOLATILE, **TL** = TRANSIENT_LOCAL, number = KEEP_LAST depth. An `rclpy` integer QoS (e.g. `10`) means R/V/KEEP_LAST(n).

### 2.1 Inputs to WP3 (`live_node.py`)

| Topic | Type | Publisher QoS | WP3 subscriber QoS | Rate | Source |
|---|---|---|---|---|---|
| `/perception/<role>/color/image_raw` | `sensor_msgs/Image` bgr8/rgb8 | RealSense `IMAGE_QOS = SYSTEM_DEFAULT` (resolves to R) | BE/V/4 | 15 Hz | `live_node.py:275-280, 303-306`; realsense-ros `include/constants.h` (`IMAGE_QOS`) |
| `/perception/<role>/aligned_depth_to_color/image_raw` | `Image` 16UC1, mm (`depth_scale_m = 0.001`) | as above | BE/V/4 | 15 Hz | `live_node.py:307-310`; `P:versions/v3/wp3_live/config.py:51` |
| `/perception/<role>/color/camera_info` | `CameraInfo` | `DEFAULT_QOS` | BE/V/4 | 15 Hz | `live_node.py:311-314` |
| `/joint_states` | `JointState`, rad | twin relay R/10 | R/10 | 143–150 Hz sim, ≥ 60 Hz target real | `live_node.py:317`; `T:ros/joint_state_relay.py:185-190,211`; `T:ARCHITECTURE_AND_CALIBRATION.md:19` |
| `/perception/wrist/gyro/sample` | `sensor_msgs/Imu`, rad/s | RealSense `HID_QOS = SENSOR_DATA` = **BE**/V/5 | **R**/10 | 200/400 Hz when enabled | `live_node.py:318`; realsense-ros `constants.h` `HID_QOS` |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | robot_state_publisher / static broadcasters | tf2 defaults | — | `live_node.py:270-271` |

The image subscription is deliberately BE/V so it matches both R and BE, V and TL publishers (`live_node.py:273-274`). Role namespaces default to `/perception/wrist`, `/perception/tripod`, and `third_ns = ""` (third camera off unless passed) (`live_node.py:101-103`, `launch_live.sh:54-56,159`).

### 2.2 Outputs of WP3 (all display-only, zero MoveIt clients)

| Topic | Type | QoS | Content | Consumer | Source |
|---|---|---|---|---|---|
| `/wp3_live/scene_observation` | `std_msgs/String` JSON `wp3_scene_observation_v2.1` | R/10 | one atomic snapshot per tick (§4) | twin `wp3_scene_bridge.py`, WP5 | `live_node.py:321,746`; `P:versions/v3/wp3_live/contract.py:91-116` |
| `/wp3_live/health` | String JSON | R/10 | `epoch_id`, `tick_start_ns`, `publish_stamp_ns`, `calibration_epoch`, `status`, `dwell_reason`, `fallback_mode`, `camera_health`, `stage_timings_ms`, `gpu_telemetry` | bridge (blind detection), GUI | `live_node.py:322,747-758` |
| `/wp3_live/detections3d` | `vision_msgs/Detection3DArray` | R/10 | per-track boxes, `frame_id = jenga_table` | RViz | `live_node.py:323,760` |
| `/wp3_live/markers` | `MarkerArray` (starts with DELETEALL) | R/10 | colour by state, `STALE` grey α 0.25 | RViz, legacy bridge mode | `live_node.py:324,825` |
| `/wp3_live/overlay` | `Image` | R/1 | 3-view debug overlay | humans | `live_node.py:325` |
| `/wp3_live/stitched_cloud_bin` | `std_msgs/UInt8MultiArray`, WP3C v2 (60 B header, 12 B/point) | R/2 (GUI subscribes BE/2, compatible) | V4 only | twin GUI server | `live_node.py:326`; `T:gui/twin_gui_server.py:302-303`; `T:ARCHITECTURE_AND_CALIBRATION.md:124-132` |
| `/wp3_live/gpu_detections` | String JSON `wp3_gpu_detections_v1` | R/5 | `advisory_only: true` | GUI | `live_node.py:327`; `T:ARCHITECTURE_AND_CALIBRATION.md:117` |
| `/wp3_live/object_boundaries` | String JSON | R/5 | footprints, OBBs, 5/15 mm shells; tiers `geometry_proven`, `ambiguous_cluster`, `gpu_detected` | GUI | `live_node.py:328`; `T:ARCHITECTURE_AND_CALIBRATION.md:118` |

### 2.3 Twin-side topics this interface depends on

| Topic | Type | QoS | Producer → consumer | Source |
|---|---|---|---|---|
| `/twin/table_calibration` | String JSON `{calibration_epoch, method, quality}` | R/TL/1 (latched) | `wp3_table_tf.py` → bridge, GUI, recorder | `T:ros/wp3_table_tf.py:42-43`; `T:ros/wp3_scene_bridge.py:76-78` |
| scene subscription | — | R/5 | bridge subscribes to `/wp3_live/scene_observation`, markers and health | `T:ros/wp3_scene_bridge.py:61-70` |
| `/apply_planning_scene`, `/get_planning_scene` | MoveIt `ApplyPlanningScene` / `GetPlanningScene` | service | bridge → `move_group`, 5 Hz flush | `T:ros/wp3_scene_bridge.py:30,59-60,329-335` |

## 3. Why `/perception/wrist/gyro/sample` was missing from `ros2 bag record`

Three independent faults are visible in code. Each alone empties or breaks the topic. They are listed in the order to check them.

1. **The stream is never enabled.** `start_camera.sh:17-21` launches `rs_launch.py` without `enable_gyro:=true`. In realsense-ros, `enable_gyro` and `enable_accel` default to `false` (`realsense2_camera/launch/rs_launch.py`, `ros2-development` branch, lines 63-64; README: "Default is true for images and false for orientation streams"). With the default, the topic does not exist, so there is nothing for `ros2 bag record` to subscribe to.
2. **When enabled, it is published with `SENSOR_DATA` QoS (BEST_EFFORT, depth 5).** realsense-ros `include/constants.h:87`: `HID_QOS = "SENSOR_DATA"` (motion streams), while images use `IMAGE_QOS = "SYSTEM_DEFAULT"` (`:85`). Any RELIABLE subscriber is QoS-incompatible with a BEST_EFFORT publisher and receives nothing (DDS rule: a reader may not request a stronger reliability than the writer offers). `rosbag2` picks a recording QoS from the publishers it discovers. If the recorder is started with an explicit topic before the camera node exists, or with an override file that requests `reliability: reliable`, the subscription is incompatible and the bag is silently empty for that topic.
3. **WP3's own subscription is RELIABLE.** `live_node.py:318` passes the integer `10`, which in `rclpy` is RELIABLE/VOLATILE/KEEP_LAST(10). Against a SENSOR_DATA publisher this subscription never matches.

**Consequence for the contract (a real defect, not only a recording problem).** `WristDwellGate.evaluate` starts from `imu_ok = True` and only evaluates the IMU when at least 3 gyro samples are in the window (`P:versions/v3/wp3_live/dwell_gate.py:80-85`). With no gyro (fault 1 or 3), every published `dwell.imu_corroborated` is `true` and `dwell.reason` is `"fk_and_imu_verified"` (`dwell_gate.py:107`) although no IMU sample was ever seen. Consumers must treat `imu_corroborated` as **"not contradicted"**, not "verified", until this is fixed.

**Fix (belongs to the separate hardware-fix thread, documented here as the interface requirement):**

- `start_camera.sh`: add `enable_gyro:=true enable_accel:=true` (wrist role at least).
- `live_node.py:318`: subscribe with `qos_profile_sensor_data` (BE/V/5).
- `dwell_gate.py`: publish `imu_corroborated = None` (or a separate `imu_samples` count) when fewer than 3 samples are present, and do not use the word "verified" in `reason` in that case.
- Record with an explicit override so the recorder is never stricter than the publisher. Format from the rosbag2 README (`ros2/rosbag2` `README.md`, "Overriding QoS Profiles"):

```yaml
# qos_overrides.yaml  ->  ros2 bag record --qos-profile-overrides-path qos_overrides.yaml <topics>
/perception/wrist/gyro/sample:
  history: keep_last
  depth: 200
  reliability: best_effort
  durability: volatile
/perception/wrist/accel/sample:
  history: keep_last
  depth: 200
  reliability: best_effort
  durability: volatile
```

Verification step for the lab: `ros2 topic info -v /perception/wrist/gyro/sample` must list a publisher with `Reliability: BEST_EFFORT`, and `ros2 bag info <bag>` must show a non-zero count for it. Not yet run on hardware by this thread.

## 4. Coordinate frames

### 4.1 Conventions

`T_A_B` maps coordinates in B into A: `p_A = T_A_B · p_B`. `world` is the robot base (`link_base`), z up. `jenga_table` is the centre of the 8 × 6 inner-corner, 20.0 mm checkerboard, +x along the 8-corner direction, +y along the 6-corner direction, z up. Bare table top is `Z_FLOOR = −0.008 m` in `world` (8 mm baseplate). Board thickness is signed (+ = board top above the bare table); if Stage A ran with `--board-thickness-mm`, `jenga_table` z = 0 is the bare table, otherwise it is the board top. (`T:ARCHITECTURE_AND_CALIBRATION.md:159-164`)

There is no separate `board` frame in either code base: the board frame **is** `jenga_table`.

### 4.2 Tree (live, twin `main` with `2e774b4`)

```
world ≡ link_base                                     (T:ARCHITECTURE_AND_CALIBRATION.md:159)
├── link1 … link6 → link_eef → link_tcp               (/tf, robot_state_publisher from /joint_states;
│   │                                                   WP3 self-filter links: live_node.py:67)
│   └── link_eef → wrist_link  (/tf_static)           (T:ros/wrist_mount_tf.py:14-16,180-184; commit 2e774b4)
│        └── wrist_color_frame → wrist_color_optical_frame          (RealSense driver, /tf_static)
└── jenga_table  (/tf_static, validated epochs only)  (T:ros/wp3_table_tf.py; P:integration/wp3_table_tf.py:34-50)
     ├── tripod_link → tripod_color_frame → tripod_color_optical_frame   (T:ros/wrist_mount_tf.py:11,180-183)
     └── third_link  → third_color_frame  → third_color_optical_frame
```

| Edge | Publisher | How it is measured | Source |
|---|---|---|---|
| `world → jenga_table` | `wp3_table_tf.py` (twin) | Stage B fiducial fit or touch-off `fit_table_tf.py`; accepted only if RMS ≤ 1.5 mm / 0.5°, held-out ≤ 2.5 mm, \|z residual\| ≤ 4 mm (touch-off: RMS ≤ 3 mm, max ≤ 5 mm) | `T:ARCHITECTURE_AND_CALIBRATION.md:186-193` |
| `jenga_table → {tripod,third}_link` | `wrist_mount_tf.py` (twin.sh `--live`) or `publish_board_tf.py` (WP3 standalone) | Stage A `register_board.py`: ≥ 4 complete board frames, `table_from_cam @ optical_from_link` | `P:versions/v3/scripts/register_board.py:59-60,116`; `P:versions/v3/scripts/publish_board_tf.py:53-55` |
| `link_eef → wrist_link` | `wrist_mount_tf.py` | `FK(HOME_Q)⁻¹ · T_world_table · T_table_wrist`, refused if > 0.30 m from `link_eef`, recomputed when `world → jenga_table` moves > 1 mm / 0.1° | `T:ros/wrist_mount_tf.py:14,46-48,106-108` |
| `<cam>_link → <cam>_color_optical_frame` | RealSense driver | factory extrinsics | driver |

**2 Dec root cause in frame terms.** Before `2e774b4`, `publish_board_tf.py:53-55` published `wrist_link` as a child of `jenga_table`, i.e. the wrist camera was frozen at the Home pose it had during Stage A. `live_node.py:504-511` does look the wrist up at the image stamp when `/joint_states` is live, but the chain it finds never passes through the arm, so the lookup returns the Home pose whatever the joints are. The error is the rigid motion of the camera between Home and the current pose. `error_budget_model.py` (model 4, `fig3_wrist_fk_lever_arm`) shows 4.1 mm per degree of J1 at Home and ≈ 70 mm at ≈ 17° of J1, matching the size of the shift seen. `twin.sh:327-348` now refuses to run if `publish_board_tf.py` is also running.

### 4.3 Time alignment rules

| Rule | Value | Source |
|---|---|---|
| Wrist TF looked up at the RGB stamp, 5 ms wait | dynamic when `/joint_states` seen, else static | `live_node.py:504-511` |
| Robot link TF for self-filtering | at frame stamp, 15 ms wait; latest TF only if within `robot_tf_max_age_s = 0.050` s | `live_node.py:130,443-447` |
| RGB↔depth pair skew | ≤ `max_pair_skew_s = 0.12` s | `P:versions/v3/wp3_live/config.py:99` |
| Wrist↔side cross-view skew | ≤ 0.08 s, else side dropped | `config.py:100`; `P:versions/v3/wp3_live/policies.py:131-136` |
| Wrist view used for geometry only when stationary | max joint speed ≤ 0.010 rad/s over 150 ms | `dwell_gate.py:29-30`; `policies.py:128,137-147` |

## 5. Units

All positions in metres, angles in radians, unless the field name says otherwise (`_mm`, `_deg`, `_ns`, `_ms`). `pose_table_m` is `[x, y, z_centre]` in `jenga_table` (`contract.py:38`). `yaw_rad` is about +z of `jenga_table`, of the `dims_mm[0]` axis, and is 180°-symmetric for 75 × 25 blocks, 90° for squares (`contract.py:41-43`; `config.py:37-39`). `z_top_table_rel_m` is the top-face height (`contract.py:39`). `pose_base_m` is always `null` (`contract.py:40`): `world ← jenga_table` comes only from TF. Depth images are uint16 mm (`config.py:51`).

## 6. Rates and latency

| Quantity | Value | Source |
|---|---|---|
| Camera streams | 15 Hz, 1280 × 720 | `start_camera.sh:19` |
| WP3 tick | `rate_hz = 15` timer; event-driven wake on a new synced pair (min gap 0.8/rate) | `launch_live.sh:57`; `live_node.py:298,330-332` |
| Heartbeat | re-publish at least every 0.25 s while stamps and health are unchanged | `live_node.py:583-590` |
| Bridge → MoveIt | 5 Hz flush | `T:ros/wp3_scene_bridge.py:329-335` |
| Bridge "blind" timeout | health silent > 1.0 s ⇒ hold removals | `T:ros/wp3_scene_bridge.py:141,324` |
| Release grace | 1.0 s before a just-released block may be removed | `T:ros/wp3_scene_bridge.py:326` |
| GUI cloud STALE pill | 1.5 s | `T:ARCHITECTURE_AND_CALIBRATION.md:132` |
| WP5 freshness bound A | 150 ms proposed, not signed; recorded live sample already `age_ms ≈ 134` | `INTERFACE_SPEC_V1.md:82` |

## 7. State semantics

### 7.1 Message `status`

Only `"ok"` carries usable geometry. Producers: `uncalibrated` (no `T_table_cam`, `policies.py:599`), `no_plane` (`:610`), `camera_moved` (`:634`), `roi_empty` (`:647`), `no_valid_stream` (`policies.py:147`), `calibration_mismatch` (every camera failed the plane check, `live_node.py:653-654`). The bridge drops every non-`ok` message and keeps the last scene (`T:ros/wp3_scene_bridge.py:184-189`). A non-`ok` message is **never** evidence that a block left.

### 7.2 Track `state` and lifetime

| State | Meaning | Timer / rule | Source |
|---|---|---|---|
| `MEASURED` | matched this epoch | — | `P:versions/v3/wp3_live/fusion_tracker.py:117` |
| `DISPLACED` | matched, moved ≥ 8 mm from anchor; re-anchors after `reanchor_after = 2` consistent observations | `target_shift_gate_m = 0.008` | `fusion_tracker.py:189`; `config.py:165` |
| `OCCLUDED` | unmatched, unseen ≤ `occlusion_hold_s = 1.8` s | | `fusion_tracker.py:344-345`; `config.py:95` |
| `STALE` | unmatched, unseen > 1.8 s, still an obstacle | | `fusion_tracker.py:346-347` |
| retired (absent) | V3.2: footprint seen free in `free_confirm_frames = 3` consecutive epochs, or unseen > `hidden_retire_max_s = 60` s | free test: ≥ 60 % of the 4 mm-shrunk footprint observed and ≥ 90 % of observed cells lower than `z_top − 0.5 h` (= 7.5 mm) | `fusion_tracker.py:204-209,349-351,392-395`; `config.py:169-171`; `P:versions/v3/wp3_live/free_space.py:23-25,48-51` |

On any non-matched epoch the tracker clears `snapshot_commit_eligible`, `target_side_fresh` and `identity_ambiguous`, and **keeps** the old `observation_stamp_ns` (`fusion_tracker.py:352-361`), so `age_ms` of a held track keeps growing. Track ids are never reused (`fusion_tracker.py:209`). Same-layer duplicates closer than `0.4 × 25 mm = 10 mm` are merged into the older id (`fusion_tracker.py:414`).

**Free-space hazard (from `error_budget_model.py`, model 3).** The heightmap used for the free test is built from the **primary view only** (`policies.py:652,1018`). When the arm moves, the wrist is disqualified and the tripod becomes primary (`fallback_mode = "side_only"`, `policies.py:144-145`). A track whose `z_top` was set by the wrist is then tested against the tripod's heights. The tripod's depth plane was measured 4.6–4.9° tilted against its board calibration on 12 Nov and the board-normal error reached +9.2 mm on 26 Nov (`calib_check.py:80-82`). At 4.6° the height bias exceeds the 7.5 mm free threshold beyond 93 mm from the plane-check pivot, inside the ±160 mm ROI (`config.py:121-122`). A present block there can read "free" for 3 epochs and be removed from the MoveIt world. The plane check only warns between 2.5° and 6° (`calib_check.py:86-87`). This is a model prediction, not yet reproduced on hardware; see §8 item 1.

### 7.3 Identity: `identity_ambiguous` (the "uncertain_id" state)

The code has no field named `uncertain_id`. The equivalent is per-track `identity_ambiguous: bool` plus `ambiguous_peer_ids: [int]` (`contract.py:58-59`). It is set on a matched epoch when identical blocks were hidden together (`persistent_joint_occlusion`, `config.py:164`) or after a near-tie association. Note that while a track is held (`OCCLUDED`/`STALE`) the published flag is reset to `false` and the peer list emptied (`fusion_tracker.py:360-361`); a held track is never eligible anyway, but a consumer must not read `false` on a held track as "identity verified". An identity-ambiguous track is still an obstacle (insert into MoveIt) but never a target (`INTERFACE_SPEC_V1.md:63-67`). Regions WP3 will not split into blocks are published separately as `ambiguous_clusters[]` with a per-message `cluster_id` (`AMB_nn`, not stable) (`contract.py:63-77`).

### 7.4 Target eligibility (`snapshot_commit_eligible`)

`confirmed ∧ ¬shifted ∧ ¬identity_ambiguous ∧ target_side_fresh ∧ stamp not older` (`fusion_tracker.py:320-322`). WP5 adds `status == "ok"`, `state == "MEASURED"`, `age_ms ≤ A` (`INTERFACE_SPEC_V1.md:67`). Per-axis `validity_mask`: `x`,`y` valid when MEASURED/DISPLACED and finite; `z` additionally needs a stationary dwell; `yaw` additionally needs a non-square block; `roll`,`pitch` always false (`contract.py:24,29-31,45-52`).

### 7.5 `calibration_epoch`

| Layer | Form | Change trigger | Consumer reaction | Source |
|---|---|---|---|---|
| WP3 | string from config `calib_epoch` (default `"unverified"`), suffixed `#rN` | `/tf_static` edge for a camera moved > 1 mm or > 0.1° | tracker and plane monitor reset, all ids new | `config.py:146`; `live_node.py:193,397-402,408-418` |
| Twin table | integer, 0 = manual, only grows; rollback = new epoch | new validated `wp3_table_tf.yaml` | bridge clears all poses | `T:ARCHITECTURE_AND_CALIBRATION.md:186-193`; `T:ros/wp3_scene_bridge.py:112-118` |
| Point cloud | i32 CRC31 of WP3's epoch string, −1 unknown | as WP3 | GUI drops clouds with a different tag | `live_node.py:684,702`; `T:ARCHITECTURE_AND_CALIBRATION.md:126-132` |

The bridge clears poses on a change of **either** epoch (mixed calibration) (`T:ros/wp3_scene_bridge.py:125-132,191-198`). Since `2e774b4`, a new table epoch also makes `wrist_mount_tf.py` re-publish `link_eef → wrist_link`, which WP3 sees as a `/tf_static` change and answers with a new `#rN`.

## 8. Open interface defects found while verifying (ranked)

1. **Free-space retirement can remove a present block** in `side_only` when the tripod plane is tilted > ~2.7° (§7.2). Proposed: run the free test only on cells from a view whose plane check is `ok` (not `suspect`), or require the view that set `z_top` to also see the footprint free, or widen the margin to `0.5 h + bias_view`.
2. **`imu_corroborated` is `true` without any IMU** (§3). Proposed: tri-state field.
3. **Gyro never published, and WP3's subscription QoS could not match it** (§3).
4. **`uncertain_id` and `board` are names used in planning documents that do not exist in code** (§4.1, §7.3). Use `identity_ambiguous` and `jenga_table`.
5. **`xy` validity does not depend on dwell** (`contract.py:30`): a pose from a moving wrist is impossible today only because `policies.py:137-147` disqualifies a moving wrist upstream. If that guard changes, xy-valid poses could carry the TF-skew error of model 4.

## 9. Open PRs that touch this interface

| PR | Interface effect | Source |
|---|---|---|
| perception #3 (`998ac80`) / twin #2 | adds optional `semantic_masks` (16-point outlines, ≤ 12 per view) to `/wp3_live/gpu_detections`; display only; additive | PR #3 description; `versions/v3/wp3_live/semantic_contours.py` on that branch |
| perception #4 (`8c9d4d0`) / twin #4 | Z-buffered YOLOE mask fusion inside `gpu_object_detector.py`, 4 lines in `live_node.py`; no topic or schema change | PR #4 file list |
| perception #5 (`5045772`) / twin #6 | board-orientation guard in `register_board.py` (+13 lines) affects how `jenga_table → <cam>_link` is fitted, not the message schema | PR #5 file list |

None of them changes `wp3_scene_observation_v2.1`.

## 10. Differences from `INTERFACE_SPEC_V1.md`

| Spec says | Code says |
|---|---|
| QoS "Reliable, keep-last depth 10 (publisher)" for the scene topic (`:14`) | true for scene, health, markers, detections; overlay is depth 1, stitched cloud 2, GPU topics 5 (`live_node.py:321-328`) |
| `dwell.imu_corroborated` (`:30`) | means "not contradicted" when no IMU data (§3) |
| Display topics list (`:11`) | V4 adds `/wp3_live/stitched_cloud_bin`, `/wp3_live/gpu_detections`, `/wp3_live/object_boundaries` |

## References (external)

- IntelRealSense/realsense-ros, `ros2-development`: `realsense2_camera/include/constants.h` lines 85-87 (`IMAGE_QOS`, `DEFAULT_QOS`, `HID_QOS`); `realsense2_camera/launch/rs_launch.py` lines 63-64 (`enable_gyro`, `enable_accel` default `false`); `README.md` parameters section. Read 3 Dec 2026.
- ros2/rosbag2, `rolling`: `README.md`, section "Overriding QoS Profiles". Read 3 Dec 2026.
