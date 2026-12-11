# Layered point cloud on Ryzen 5 5600 and Radeon

The optional `wp3_layered_cloud` executable reads the Tier-C C++ capture ring in a separate process. It selects timestamp-coherent views, resolves camera transforms at the depth capture time, and publishes WP3C v2 for the existing Firefox twin. Keep the pose node running with its original stitcher disabled so that only the cloud process writes the display stream. The cloud executable only publishes visualization and timing topics.

## Build and run

Build the Tier-C ROS workspace in a separate checkout using the [Tier-C build instructions](TIER_C_CPP_30HZ_RUNBOOK.md). In that workspace, with the Tier-C ingest and the pose node already running in the same ROS domain, start the cloud process with the same calibration configuration and SHM name as the pose node. An empty `shm_name` uses the existing domain-based convention.

```bash
ros2 run wp3_live_perception wp3_layered_cloud --ros-args \
  -p config:=/absolute/path/to/the/same/profile.json \
  -p gpu_mode:=rocm
```

Look for `torch_rocm` in the startup message and metrics on the Radeon PC. `gpu_mode:=cpu` explicitly selects NumPy for replay and debugging. The default `auto` mode can fall back. The `rocm` mode requires a working ROCm PyTorch backend and probes it before publishing.

The starting profile uses stride 3, 3 mm workspace voxels, 8 mm context voxels, a 48,000-point live budget and a 12,000-point context budget. It polls lightweight metadata at 120 Hz and renders only on a new anchor exposure. One executor thread serves the cloud callback and one allows TF and pose-status callbacks to progress. BLAS and PyTorch CPU pools are each capped at one thread in this process. The stride and voxel environment variables used by the legacy stitcher still take precedence, so compare effective values in the startup logs. The point budgets are display caps, and the stencil size is independent of metrology accuracy.

## Time and quality checks

- After starting or rebuilding the C++ ingest, run `ros2 topic echo /wp3_live/ingest_health std_msgs/msg/String --qos-durability transient_local --once`. For a three-view run, wait for `all_three_ready: true` inside the JSON payload. Every configured camera must have recently written RGB and aligned depth plus valid CameraInfo. The check does not change camera settings or restart the ingest. Keep `min_views:=3` to check timestamp coherence and projection separately.
- Start the diagnostics with `ros2 topic echo /wp3_live/layered_cloud_metrics --field data`. `camera_status` shows whether each role lacked an RGB/depth pair, missed the age or skew window, was rejected by WP3 health, lacked CameraInfo or TF, failed image validation, or produced no projectable points. `contributing_views` lists the views with projectable points before the combined robot mask.
- The tripod and third view use the latest calibrated fixed-camera transform, matching the pose node. The wrist still uses TF at depth capture. A retained `CameraInfo` message provides a fallback when the ingest ring lacks the calibration. Pass the same `wrist_ns`, `side_ns` and `third_ns` values used by the ingest if the camera topics were remapped.
- For a three-camera comparison add `-p min_views:=3`, so a partial cloud cannot enter the rate, age or gap measurement. Check `camera_status` before comparing runs, then report `contributing_views` coverage, point count, and pose timing alongside the cloud measurements. The default `min_views:=1` keeps the live display usable during a camera dropout.
- `/wp3_live/layered_cloud_metrics` provides the accepted input stamps and host receive times per view, the anchor and oldest/newest stamps, missing and reused views, active backend, stitch time, publish age and point counts. Browser acceptance is a separate measurement. Match the browser packet sequence to the `seq` field here.
- The workspace is rebuilt from each selected set. The cached context is a coarse snapshot outside the workspace. Both fixed views are required to refresh it in a three-view setup. A changed pose calibration epoch or rejected camera set clears it, and it expires after three seconds without a refresh by default. A short occlusion hides geometry in the live cloud until that geometry is visible again.
- Compare with the original stitcher using the same capture settings, scene, wrist mode and GUI load. Score cloud p95 gap, p95 age of the oldest contributing frame, full-view coverage, pose p95 and point counts. Use a block removal and a short occlusion to check visibility behaviour.
- For the v2/v3 comparison, keep stride 3 and the point budgets fixed first. Use `background_refreshed` to split stitch timing between background refreshes and live-only frames. Then test stride 4 as a separate quality/rate trade-off. A smaller point budget helps readback and publication when the budget is reached; it does not remove the upstream voxel fusion work.

## 11 Dec: camera readiness without ROS

`python3 versions/v3/tools/check_ingest.py --wait 20` reads the C++ ingest's shared memory and prints, per camera,
READY or MISSING with a reason (`no_frames_received`, `stream_stalled`, `frames_dropped_oversize`,
`waiting_camera_info`), frame ages and receive counters. Exit code 0 = all listed views ready, 1 = not ready,
2 = ingest not running. The same per-camera block is now in `/wp3_live/health` under `tier_c.cpp_ingest.views`,
and `/wp3_live/ingest_health` carries `missing`, `rgb_rx`/`depth_rx`, ages, `dropped_oversize` and `bad_encoding`.
