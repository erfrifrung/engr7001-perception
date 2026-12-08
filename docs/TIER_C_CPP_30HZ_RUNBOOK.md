# ENGR7001 WP3 — Tier-C Native C++ 30 Hz Acceleration Pack Runbook

**Feature Branches:** `feat/wp3-tier-c-cpp-30hz` on both `engr7001-perception` and `engr7001-digital-twin`  
**Verified Lab Fallback (untouched):** `release/wp3-twin-8dec-verified` (`6a9f57f` WP3 / `9ca42cc` Twin)  
**Hard Safety Guardrails:** `ros/etee_hold.py` **0 bytes diff** vs `origin/lab-4dec-p0`; `verify_zero_moveit.py` **PASS**; `main` untouched.

---

## 1. Architecture Summary (Hybrid Tier-C)
1. **Native C++ ROS 2 Jazzy Zero-GIL Ingest (`wp3_cpp_ingest_node`):**
   - Subscribes in C++ (`rclcpp`, zero Python GIL) to 2–3 RealSense streams (`color/image_raw`, `aligned_depth_to_color/image_raw`, `color/camera_info`), `/joint_states` (64-slot ring), and `/perception/wrist/gyro/sample` (64-slot ring).
   - Writes versioned lock-free 4-slot rings into `/dev/shm/wp3_ingest_v1_d<ROS_DOMAIN_ID>` (`55.3 MB`) with per-slot odd/even sequence fences, producer generation nonce, separate `CLOCK_MONOTONIC` heartbeat, and exact original sensor `stamp_ns` / `rx_ns`.
2. **Native C++17 `pybind11` Accelerated Core (`_wp3_cpp_core.so`):**
   - Portable `-O3 -fPIC` C++17 drop-in kernels for `deproject_roi_points_fast`, `build_heightmap_fast` (fused with `fill_isolated_pinholes`), `heightmap_max_z_fast`, `group_component_points`, and fast strided ROI grayscale (`rgb_roi_to_gray_cpp`).
   - Releases the Python GIL (`py::gil_scoped_release`) and achieves **0.00000 mm / 0.00000° bit-exact parity** with Python.
   - Controlled via `WP3_CPP_CORE=auto|required|0` (auto-falls back to pure Python if unbuilt; `required` prevents silent fallback during benchmarking).
3. **Out-of-Process Parallel YOLOE + Boundary Worker (`advisory_process.py`) + ROCm GPU Mutex:**
   - Hosts both `GPUObjectDetector` (YOLOE + geometric clustering) and `GPUBoundaryGenerator` in ONE dedicated off-GIL child process (single ROCm HIP context to protect 8 GB RX 7650 GRE VRAM) with a depth-1 drop-oldest queue and `SIGKILL` crash isolation.
   - Shares an optional cross-process `fcntl.flock` GPU mutex (`WP3_GPU_LOCK=1`) with `stitch_process.py` so heavy GPU passes never collide while the 30 Hz CPU/C++ pose solver stays 100% unblocked.

---

## 2. Verified WSL2 / ROS 2 Jazzy Benchmark Results (`ROS_DOMAIN_ID=88`)

### Live Multi-Process ROS 2 Jazzy (30 Hz dual-cam RGB+Depth + 150 Hz `/joint_states` + 200 Hz `/gyro/sample`)
| Mode | Unique Fresh Rate | Pub Rate | Pose Age p50 | Pose Age p95 | Pose Age max | Compute p50 / p95 | SHM Torn Drops |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Baseline Python `rclpy` (848×480@30)** | **2.39 Hz** *(GIL starved)* | 2.12 Hz | 621.2 ms | 1070.6 ms | 1189.1 ms | 484.9 / 1003.5 ms | N/A |
| **B: Tier-C C++ SHM + C++ Core (848×480@30)** | **21.48 Hz** *(9.0×)* | 23.90 Hz | **59.1 ms** | **85.6 ms** | 164.2 ms | **13.8 / 20.1 ms** | **0** |
| **C: Tier-C C++ SHM + C++ Core (1280×720@30)** | **25.68 Hz** *(10.7×)* | **27.63 Hz** | **56.3 ms** | **79.7 ms** | **90.9 ms** | **7.0 / 10.6 ms** | **0** |
| **D: Tier-C + Parallel Stitcher + Detector + Boundary (1280×720@30)** | **22.64 Hz** | 23.24 Hz | **58.4 ms** | **83.6 ms** | **100.1 ms** | **10.0 / 21.9 ms** | **0** |

### Differential Parity & Fault Recovery Gates
- **Gate 1 (Clean Build + Full Regression):** `build_tier_c.sh` clean; **183 existing + 3 new Tier-C WP3 tests PASS** with `WP3_CPP_CORE=required`; **12/12 Twin offline/grasp suites PASS**; `verify_zero_moveit.py` **PASS**; `ros/etee_hold.py` **0 diff**.
- **Gate 2 (Real 2 Dec 3-Cam Bag Differential Parity, 60 frames):** `0` mismatched safety decisions, **`0.00000 mm` max XY/Z diff, `0.00000°` max yaw diff** (`wooden_cubes_live` 1.52× speedup: 102.6 → 67.3 ms; `printed_jenga` 1.25× speedup: 57.7 → 46.3 ms).
- **Gate 3 (`SIGKILL` Fault Injection):** Killing `wp3_cpp_ingest_node` fails closed (`status=no_valid_stream`, `shm_alive=False`, `0.0 Hz` fresh); restarting auto-reconnects with a new `producer_generation` and resumes at **22.14 Hz**. Killing `advisory_process` leaves the pose solver completely uninterrupted.

> [!IMPORTANT]
> **Bare-Metal Lab Verification Still Required:** WSL2 numbers authorize hardware testing, not final sign-off. On the Ryzen 5 5600 + RX 7650 GRE lab desktop, expect bare-metal rates to hit **27–30 Hz** (eliminating WSL2 Hyper-V overhead), plus real USB3 `hdr -> rx` floor (~43 ms at 30 Hz) for ~80–125 ms end-to-end p95. Always run a 60 s soak and check `plane_offset_mm <= 3.0 mm` at `848×480@30` or `1280×720@30`.

---

## 3. Exact Lab PC Commands

### One-Time Pull & 5-Second Native C++ Build on Lab PC
```bash
cd ~/engr7001-perception && git fetch origin && git switch feat/wp3-tier-c-cpp-30hz && git pull
bash versions/v3/scripts/build_tier_c.sh

cd ~/digital_twin_v5 && git fetch origin && git switch feat/wp3-tier-c-cpp-30hz && git pull
```

### Launch Tier-C 30 Hz Mode (Real Arm + Hybrid + High Detail + Parallel Advisory)
```bash
pkill -f realsense2_camera_node; pkill -f wp3_cpp_ingest_node || true
cd ~/digital_twin_v5 && sg render -c "bash twin.sh --real --live --perception hybrid --pc-detail high --wp3-profile wood --tier-c --wp3-rate-hz 30"
```
*(To also run YOLOE + 3D stitcher in parallel off-GIL, add `--advisory-mode throttled --stitch-min-period-s 0.25 --semantic-min-period-s 0.5 --semantic-weights auto`.)*

### Instant Safe Fallback (Verified 8 Dec Baseline, Zero C++ SHM)
Just omit `--tier-c` (or `git switch release/wp3-twin-8dec-verified` on both repos).
