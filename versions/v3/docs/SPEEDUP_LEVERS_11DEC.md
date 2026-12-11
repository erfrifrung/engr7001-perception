# WP3 speed-up levers (11 Dec)

Five opt-in levers for the live pose loop and the cloud. Every lever is behind a flag and **off by default**,
so the node behaves exactly as before until you switch one on. Each lever was checked for **bit-identical
output**: the same pose/track digest on the replay benchmark, and the same WP3C payload bytes for the cloud.

Base: `claude/lab-10dec-v3.3` (Tier-C 429a704, pairing fix 5f3f410, layered cloud v3 9fa5f16).
Branch: `claude/project-thread-xe065y`. `ros/etee_hold.py` is untouched; there is no arm motion anywhere.

## Measured gains (cloud container, no lab hardware)

All numbers come from a 4-core Xeon VM at 2.1 GHz, which is roughly 2 to 3 times slower per core than
the lab Ryzen 5 5600. Expect lower absolute times on the lab PC. The ratios carry over better than the
absolute numbers. Scenes are synthetic 3-camera 848x480 renders at the 10 Dec lab camera distances and noise.

| Lever | Flag | Before | After | Accuracy |
|---|---|---|---|---|
| 1. C++ policy kernels | `WP3_CPP_POLICY=1` | policy p50 21.1 ms, tick p95 29.5 ms | policy p50 15–16 ms, tick p95 ~19–24 ms | digest identical on lab4, separated4, triple_stack and 3 policies |
| 2. Calibration check off the tick | `WP3_CALIB_CHECK_MODE=stagger` or `background` | spikes up to 11.9 ms | stagger p95 3.9 ms; background max 0.2 ms | digest identical |
| 3. CPU pinning | `WP3_CPU_POSE`, `WP3_CPU_CLOUD`, `WP3_CPU_TICK_WORKER` | n/a in the VM | measure on the lab PC | no effect on the maths |
| 4. C++ multi-core cloud | `WP3_CPP_CLOUD=1`, `WP3_CLOUD_THREADS=N` | NumPy: **120k-pt cloud 570–730 ms** + 10 ms encode | C++ (4 thr): **120k-pt cloud 11–18 ms + 1.3 ms encode** (1 thr: ~40 ms) | points, colours, normals, conf and WP3C bytes identical |
| 5. Shared-memory epoch worker | `WP3_SHM_TICK=1` | 37.6 fps with 10 ms of node work per tick | 46.3 fps (+23%) | digest identical |

The "120k-pt cloud" row is `bench/cloud_bench.py` with its defaults: all three cameras at full 848x480
(stride 1), 2 mm workspace voxels, a 0.6 x 0.6 m ROI, capped at 120,000 output points. That is 390k–545k
input points per frame depending on the ROI floor. With 4 VM threads the split is roughly extraction 4–7 ms,
voxel fusion 5–10 ms, Python ~1 ms, WP3C encode 1.3 ms. A background-refresh frame (context tier on, 606k
input points) takes ~26 ms, but it only runs once per background period.

How the cloud got from 46 ms (first version, 11 Dec morning) to 11–18 ms, every step bit-identical:
* Voxel fusion is a parallel LSD radix sort of `(voxel key, input position)` words, then one float64 pass per
  voxel in input order. It replaces the hash-table version (fusion 27 ms to 5–10 ms).
* The point cap is applied inside the fusion: voxels that `_sample_points` would drop are never summed.
* Extraction, robot mask, workspace/context split and voxel keys run in one pass per pixel. The per-row
  geometry (depth and edge tests, transform, normal) is a branch-free loop that GCC vectorises with AVX2.
  IEEE add, mul, div, sqrt and fma give the same bits in SIMD lanes, so nothing changes.
* A persistent thread pool and buffers reused frame to frame (no thread start-up, page faults or zero-fills).
* WP3C encode: parallel bounds scan, `rint` inlined.

**On the 60 fps / 16.7 ms target.** On this 4-core VM the 120k cloud is 12–19 ms including the encode, so
it is at the budget on hardware about 2.5x slower per core than the lab PC. On the Ryzen 5 5600 with
`WP3_CLOUD_THREADS=6` it should land well under 16.7 ms (probably 5–9 ms), but that is an estimate until
`bench/cloud_bench.py` is run there. The cameras also have to deliver 60 fps: on 10 Dec, 60 fps streams
were worse than 30 fps over USB, so check the camera frame rate before judging the cloud. The ROS publish
of a 1.4 MB WP3C message is not included in these numbers.

Lever 5 only pays off when the node itself is busy (decode, ROS callbacks, stitch hand-off, overlay).
With an idle node it costs ~1–2 ms of copying per tick (59 to 52 fps in the bare bench), so leave it
off unless the lab A/B shows a gain.

### Why C++ and not the GPU for the pose maths (lever 4 as first planned)

The per-camera depth maths in the pose step now run in C++ on the CPU. It is exact (bit-identical) and
there is no host-to-GPU copy, which would cost about as much as the work itself for ~1 MB images. For the
cloud, the existing Torch/ROCm stitcher (`gpu_mode:=rocm`) is still the GPU option; the new C++ path is
the CPU fallback and is used only when the GPU path is not active.

## Build (lab PC)

```bash
cd ~/engr7001-perception-tierc            # or wherever this branch is checked out
git fetch origin claude/project-thread-xe065y && git checkout claude/project-thread-xe065y
# or: git apply wp3_speedup_levers_11dec.patch on top of claude/lab-10dec-v3.3
cd versions/v3
bash cpp/build_cpp_core.sh                # adds -mavx2/-mfma automatically on the Ryzen; ABI_VERSION becomes 2
python3 -c "from wp3_live.cpp_bridge import get_cpp_core as g; print(g().ABI_VERSION)"   # expect 2
python3 -m pytest -q tests/test_speedup_levers_11dec.py tests/test_tier_c_cpp_acceleration.py
```

Rebuild the core after every pull: the Python side only uses the new kernels when ABI_VERSION >= 2.

## A/B on the lab PC

### Offline first (no cameras, 2 minutes)

```bash
cd versions/v3
python3 bench/cloud_bench.py --numpy --threads 1,3,6,12          # every line must say payload IDENTICAL
python3 bench/tick_replay_bench.py --scene lab4 --frames 30 --repeat 3 --npz /tmp/wp3npz --out /tmp/base.json
WP3_CPP_POLICY=1 python3 bench/tick_replay_bench.py --scene lab4 --frames 30 --repeat 3 --npz /tmp/wp3npz --compare /tmp/base.json
WP3_CPP_POLICY=1 python3 bench/tick_replay_bench.py --scene lab4 --frames 30 --repeat 3 --npz /tmp/wp3npz --calib-mode background --compare /tmp/base.json
WP3_CPP_POLICY=1 python3 bench/tick_replay_bench.py --scene lab4 --frames 30 --repeat 3 --npz /tmp/wp3npz --calib-mode background \
    --shm-tick --shm-cpus 1,7 --main-load-ms 10 --compare /tmp/base.json
```

Every `--compare` line must say `digest IDENTICAL`. If one says `DIFFERENT`, stop and send me the printed
first differing frame.

### Live, one lever at a time

Use the usual live command and add the variables in front. Record `stage_timings_ms`, `gpu_telemetry` and
`camera_health` from `/wp3_live/health`, plus the cloud node's timing message, for about 60 s each.

| Step | Add to the launch | What to watch |
|---|---|---|
| A (baseline) | nothing | tick p50/p95, cloud Hz |
| B, lever 1 | `WP3_CPP_POLICY=1` | `stage_timings_ms` total down by ~5 ms |
| C, lever 2 | `WP3_CALIB_CHECK_MODE=background` (or ROS param `calibration_check_mode:=background`) | no 10–30 ms spikes; `camera_health.*.calibration` still updates |
| D, lever 4 | `WP3_CPP_CLOUD=1 WP3_CLOUD_THREADS=4` | cloud `stitch_ms` and Hz; try 3, 4, 6 threads |
| E, lever 3 | `WP3_CPU_POSE=0,6,1,7 WP3_CPU_CLOUD=2-4,8-10` (+ `taskset -c 5,11` on the ingest) | p95 jitter; run `lscpu -e` first to confirm SMT sibling numbering |
| F, lever 5 | `WP3_SHM_TICK=1 WP3_CPU_TICK_WORKER=1,7` (ROS params `shm_tick:=true`, `shm_tick_inflight`) | `gpu_telemetry.shm_tick.worker_ms`, `dropped`; poses published per second |

Revert any step by removing its variable; nothing is persisted. When lever 3 is on and `WP3_CLOUD_THREADS`
is unset, the cloud node uses one thread per pinned CPU.

### Lever 5 clean-up check

```bash
ls /dev/shm | grep wp3_tick         # one segment while the node runs
# Ctrl+C the node, then:
ls /dev/shm | grep wp3_tick         # must be empty; a crash leftover is swept on the next start
```

## What changed

* `cpp/wp3_policy_kernels.cpp` (new): deprojection, heightmap, depth ROI, depth cues, RGB sampling,
  stripe peaks, coarse RGB stats, median, percentiles. Matches NumPy's float32/float64 promotion and
  median rules exactly.
* `cpp/wp3_cloud_kernels.cpp` (new): one-pass multi-threaded extraction + robot capsule mask + voxel keys,
  radix-sort voxel fusion with the point cap inside, and WP3C encoding. The result does not depend on the
  thread count. A one-time probe matches NumPy's BLAS
  3-term dot-product order (FMA chains), which keeps the points bit-identical.
* `cpp/build_cpp_core.sh`: builds the three sources with `-ffp-contract=off` (no silent FMA),
  `-fno-math-errno -fno-trapping-math` (lets GCC vectorise sqrt and selects; results unchanged) and
  `-mfma/-mavx2` when the CPU has them; `WP3_CPP_MARCH` overrides.
* `wp3_live/cpp_policy.py` (new): flag gates, thread count, BLAS order probe.
* `wp3_live/calib_check.py`: `CalibrationMonitor(schedule=inline|stagger|background)`; a reset discards
  pending background results.
* `wp3_live/affinity.py` (new): CPU-list parsing and pinning of all threads of a process.
* `wp3_live/shm_tick.py` (new): shared-memory epoch worker with stale-segment sweep, atexit and SIGTERM clean-up.
* `live_node.py`: new params `calibration_check_mode`, `shm_tick`, `shm_tick_inflight`, `cpu_affinity`,
  `tick_worker_cpu_affinity`. The tick is split into compute and `_tick_finish` (tracker and publish),
  so Lever 5 can finish epochs on a collector thread. Results computed under an old calibration epoch are
  dropped.
* `layered_cloud_node.py`: `WP3_CPU_CLOUD` pinning before rclpy starts.
* `bench/tick_replay_bench.py`, `bench/cloud_bench.py` and `tests/test_speedup_levers_11dec.py` (new, 16 tests).

Tests: 179 passed, 8 skipped, 2 xfailed with default flags and again with `WP3_CPP_POLICY=1 WP3_CPP_CLOUD=1
WP3_CALIB_CHECK_MODE=background`. Not run here: the two rclpy suites (`test_stitch_decoupled.py`,
`test_v4_gpu_and_stitcher.py`). Run them on the lab PC.
One default-flag run had a single failure in `test_optimisations.py::test_temporal_skip_refresh_invalidation_and_warm_start`,
which runs before any of the new tests. It passed in 7 reruns (alone, as a file and in the full suite), so it
looks like an existing timing flake rather than something these changes caused.
