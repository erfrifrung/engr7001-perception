"""11 Dec speed-up levers: every opt-in path must give the same bits as the default path.

Lever 1  WP3_CPP_POLICY=1     C++ policy kernels           -> same poses/tracks digest, same kernel outputs
Lever 2  calibration schedule stagger/background             -> same poses/tracks digest
Lever 3  CPU affinity helper                                 -> parsing + pinning
Lever 4  WP3_CPP_CLOUD=1      C++ multi-core cloud stitcher  -> same points and same WP3C payload bytes
Lever 5  shared-memory epoch worker                          -> same digest, /dev/shm cleaned up
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

V3 = Path(__file__).resolve().parents[1]
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

from wp3_live import cpp_policy  # noqa: E402
from wp3_live.cpp_bridge import get_cpp_core  # noqa: E402

_core = get_cpp_core()
needs_core = pytest.mark.skipif(
    _core is None or int(getattr(_core, "ABI_VERSION", 0)) < 2,
    reason="C++ core with ABI>=2 not built (run cpp/build_cpp_core.sh)",
)


@pytest.fixture
def flag(monkeypatch):
    def _set(name: str, on: bool):
        monkeypatch.setenv(name, "1" if on else "0")
        cpp_policy.refresh()
    yield _set
    cpp_policy.refresh()


# ------------------------------------------------------------------ small 3-camera sequence for the digests

W_SMALL, H_SMALL, N_FRAMES = 424, 240, 6


@pytest.fixture(scope="module")
def sequence():
    from bench.tick_replay_bench import render_sequence
    return render_sequence("lab4", N_FRAMES, width=W_SMALL, height=H_SMALL)


def _run_digest(sequence, *, calib_mode="inline", shm=False):
    from bench.tick_replay_bench import LIVE_CFG, pose_digest
    from wp3_live import ViewInput, run_perception_epoch
    from wp3_live.calib_check import CalibrationMonitor
    from wp3_live.config import load_runtime_config
    from wp3_live.dwell_gate import DwellStatus
    from wp3_live.fusion_tracker import tracker_from_config
    from wp3_live.temporal_cache import EpochTemporalCache

    cams, frames = sequence
    (cw, Tw), (cs, Ts), (ct, Tt) = cams
    cfg = load_runtime_config(str(LIVE_CFG), overrides={"enable_v3_regions": False})
    tracker = tracker_from_config(cfg)
    mon = CalibrationMonitor(schedule=calib_mode)
    dwell = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")
    temporal = EpochTemporalCache()
    worker = None
    if shm:
        from wp3_live.shm_tick import ShmTickWorker
        worker = ShmTickWorker(cfg, max_inflight=1, slot_bytes=3 * W_SMALL * H_SMALL * 5 + 1024)
    out, statuses = [], []
    try:
        for k in range(2 * N_FRAMES):            # two loops: exercises the temporal cache on repeats
            fr = frames[k % N_FRAMES]
            stamp = 1_000_000_000 + k * 33_333_333
            now_s = stamp * 1e-9 + 0.05
            wv = ViewInput("wrist", cw, fr["wrist"][0], fr["wrist"][1], Tw, stamp, stamp)
            sv = ViewInput("tripod", cs, fr["tripod"][0], fr["tripod"][1], Ts, stamp, stamp)
            tv = ViewInput("third", ct, fr["third"][0], fr["third"][1], Tt, stamp, stamp)
            mon.begin_tick()
            for role, vi in (("wrist", wv), ("side", sv), ("third", tv)):
                statuses.append(mon.observe(role, now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m,
                                            vi.T_table_cam, ref_xyz_table=(0.0, 0.0, 0.0)))
            if worker is not None:
                assert worker.submit(wrist=wv, side=sv, third=tv, policy="merged_corroborated", dwell=dwell,
                                     robot_links=None, epoch_id=k + 1, config=cfg)
                res = None
                while res is None:
                    res = worker.poll(5.0)
                _, ep, _ = res
            else:
                ep = run_perception_epoch(wrist=wv, side=sv, third=tv, config=cfg, dwell=dwell, epoch_id=k + 1,
                                          temporal_cache=temporal)
            tracks = tracker.update(ep.poses, ep.pose_sources, ep.stamp_ns, now_s, side_fresh_global=True,
                                    pose_side_visible=ep.pose_side_visible, free_space=ep.free_space)
            out.append((ep, list(tracks)))
    finally:
        mon.close()
        if worker is not None:
            name = worker.name
            worker.close()
            assert not Path("/dev/shm", name).exists(), "shm segment left behind"
    digest, rows = pose_digest(out)
    assert any(r["poses"] for r in rows), "scene produced no poses; the digest would prove nothing"
    return digest


@pytest.fixture(scope="module")
def baseline_digest(sequence):
    os.environ["WP3_CPP_POLICY"] = "0"
    os.environ["WP3_CPP_CLOUD"] = "0"
    cpp_policy.refresh()
    return _run_digest(sequence)


# ------------------------------------------------------------------ Lever 1

@needs_core
def test_lever1_policy_kernels_same_digest(sequence, baseline_digest, flag):
    flag("WP3_CPP_POLICY", True)
    assert cpp_policy.policy_kernels() is not None
    assert _run_digest(sequence) == baseline_digest


@needs_core
def test_lever1_median_and_percentiles_match_numpy(flag):
    from wp3_live.fast_ops import fast_median_1d, fast_percentiles_2col
    rng = np.random.default_rng(3)
    cases = [rng.normal(size=n).astype(dt) for n in (4, 5, 6, 7, 64, 65, 1001) for dt in (np.float32, np.float64)]
    with_nan = rng.normal(size=33).astype(np.float32)
    with_nan[[2, 9]] = np.nan
    cases.append(with_nan)   # NaN handling must follow np.median
    for a in cases:
        flag("WP3_CPP_POLICY", False)
        ref = fast_median_1d(a.copy())
        flag("WP3_CPP_POLICY", True)
        got = fast_median_1d(a.copy())
        assert (np.isnan(ref) and np.isnan(got)) or ref == got, (a.dtype, a.size, ref, got)
    for n in (3, 10, 257):
        a = rng.normal(size=(n, 2)).astype(np.float32)
        flag("WP3_CPP_POLICY", False)
        ref = fast_percentiles_2col(a.copy())
        flag("WP3_CPP_POLICY", True)
        got = fast_percentiles_2col(a.copy())
        np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))


@needs_core
def test_lever1_depth_to_float32_roi_matches(flag):
    from types import SimpleNamespace

    from wp3_live.policies import _depth_to_float32_roi
    cam = SimpleNamespace(depth_scale_m=0.001)
    rng = np.random.default_rng(5)
    d = rng.integers(0, 3000, size=(120, 160)).astype(np.uint16)
    d[::7, ::5] = 0
    for bbox in ((0, 0, 160, 120), (13, 7, 101, 88)):
        flag("WP3_CPP_POLICY", False)
        ref = _depth_to_float32_roi(d, cam, bbox)
        flag("WP3_CPP_POLICY", True)
        got = _depth_to_float32_roi(d, cam, bbox)
        np.testing.assert_array_equal(ref, got)


# ------------------------------------------------------------------ Lever 2

@pytest.mark.parametrize("mode", ["stagger", "background"])
def test_lever2_calibration_schedule_same_digest(sequence, baseline_digest, mode):
    assert _run_digest(sequence, calib_mode=mode) == baseline_digest


def test_lever2_background_reset_discards_stale_results():
    from wp3_live.calib_check import CalibrationMonitor
    mon = CalibrationMonitor(schedule="background")
    try:
        mon.reset()
        mon.begin_tick()
        assert isinstance(mon.diagnostics("wrist"), dict)
    finally:
        mon.close()


# ------------------------------------------------------------------ Lever 3

def test_lever3_parse_cpu_list():
    from wp3_live.affinity import parse_cpu_list
    assert parse_cpu_list("") == []
    assert parse_cpu_list("0-2,6") == [0, 1, 2, 6]
    assert parse_cpu_list(" 3, 1,3 ") == [3, 1]
    with pytest.raises(ValueError):
        parse_cpu_list("4-2")


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux only")
def test_lever3_pin_current_process_restores(monkeypatch):
    from wp3_live.affinity import pin_current_process
    before = os.sched_getaffinity(0)
    first = min(before)
    monkeypatch.setenv("WP3_CPU_CLOUD", f"{first},99999")    # a missing CPU is dropped, not fatal
    try:
        assert pin_current_process("cloud") == [first]
        assert os.sched_getaffinity(0) == {first}
    finally:
        os.sched_setaffinity(0, before)
    monkeypatch.delenv("WP3_CPU_CLOUD")
    assert pin_current_process("cloud") == []


# ------------------------------------------------------------------ Lever 4

@needs_core
@pytest.mark.parametrize("include_background", [True, False])
def test_lever4_cpp_cloud_payload_identical(sequence, flag, include_background):
    from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher, encode_wp3c_binary
    cams, frames = sequence
    q6 = [0.0, -0.5, -0.8, 0.0, 1.2, 0.0]
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=1, max_points=120000, roi_max=(0.18, 0.18, 0.55))
    for i in (0, 3):
        views = {r: {"depth_raw": frames[i][r][1], "rgb_img": frames[i][r][0], "rays_f32": c.rays_f32,
                     "depth_scale_m": 0.001, "T_table_cam": T.astype(np.float32)}
                 for (c, T), r in zip(cams, ("wrist", "tripod", "third"))}
        res = {}
        for on in (False, True):
            flag("WP3_CPP_CLOUD", on)
            env = st.stitch(views, q6=q6, include_background=include_background, split_normals=True,
                            batch_readback=True, workspace_point_limit=96000, background_point_limit=24000)
            res[on] = (env, encode_wp3c_binary(env, seq=1, stamp_ns=5, calib_epoch=3))
        (e0, p0), (e1, p1) = res[False], res[True]
        assert len(e0.pts_xyz) > 1000
        assert e0.per_view_counts == e1.per_view_counts
        assert e0.workspace_count == e1.workspace_count
        assert e0.masked_robot_points == e1.masked_robot_points
        np.testing.assert_array_equal(e0.pts_xyz, e1.pts_xyz)
        np.testing.assert_array_equal(e0.rgb_u8, e1.rgb_u8)
        np.testing.assert_array_equal(e0.normals, e1.normals)
        np.testing.assert_array_equal(e0.conf_f32, e1.conf_f32)
        assert p0 == p1, "WP3C payload bytes differ"


@needs_core
@pytest.mark.parametrize("limits", [(4000, 1500), (1, 1), (0, 0)])
def test_lever4_point_cap_inside_fusion_matches(sequence, flag, limits):
    """The C++ path applies the workspace/background point caps inside the voxel fusion (skipped voxels are
    never summed); the kept voxels and payload must equal NumPy's fuse-then-sample."""
    from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher, encode_wp3c_binary
    cams, frames = sequence
    views = {r: {"depth_raw": frames[2][r][1], "rgb_img": frames[2][r][0], "rays_f32": c.rays_f32,
                 "depth_scale_m": 0.001, "T_table_cam": T} for (c, T), r in zip(cams, ("wrist", "tripod", "third"))}
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=1, max_points=120000)
    res = {}
    for on in (False, True):
        flag("WP3_CPP_CLOUD", on)
        env = st.stitch(views, q6=None, include_background=True, split_normals=True,
                        workspace_point_limit=limits[0], background_point_limit=limits[1])
        res[on] = (env, encode_wp3c_binary(env, seq=1, stamp_ns=5, calib_epoch=3))
    (e0, p0), (e1, p1) = res[False], res[True]
    assert e0.workspace_count == e1.workspace_count
    np.testing.assert_array_equal(e0.pts_xyz, e1.pts_xyz)
    np.testing.assert_array_equal(e0.rgb_u8, e1.rgb_u8)
    assert p0 == p1


@needs_core
def test_lever4_thread_count_does_not_change_result(sequence, flag, monkeypatch):
    from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher, encode_wp3c_binary
    cams, frames = sequence
    views = {r: {"depth_raw": frames[1][r][1], "rgb_img": frames[1][r][0], "rays_f32": c.rays_f32,
                 "depth_scale_m": 0.001, "T_table_cam": T.astype(np.float32)}
             for (c, T), r in zip(cams, ("wrist", "tripod", "third"))}
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=1, max_points=120000)
    flag("WP3_CPP_CLOUD", True)
    payloads = set()
    for n in ("1", "2", "5"):
        monkeypatch.setenv("WP3_CLOUD_THREADS", n)
        env = st.stitch(views, q6=None, include_background=True, split_normals=True)
        payloads.add(encode_wp3c_binary(env, seq=1, stamp_ns=5, calib_epoch=3))
    assert len(payloads) == 1


# ------------------------------------------------------------------ Lever 5

def test_lever5_shm_worker_same_digest_and_cleanup(sequence, baseline_digest):
    assert _run_digest(sequence, shm=True) == baseline_digest


def test_lever5_sweeps_stale_segments(tmp_path):
    from wp3_live.shm_tick import sweep_stale_segments
    dead = tmp_path / "wp3_tick_999999999_deadbeef"
    alive = tmp_path / f"wp3_tick_{os.getpid()}_cafe"
    other = tmp_path / "wp3_ingest_x"
    for p in (dead, alive, other):
        p.write_bytes(b"x")
    removed = sweep_stale_segments(str(tmp_path))
    assert removed == [dead.name]
    assert alive.exists() and other.exists() and not dead.exists()
