"""WP3_ASYNC_TICK=1 overlapped tick worker (11 Dec): parity with the serial tick, latest-only, stale drops,
fallback on child death, and no /dev/shm leftovers. Uses a Python fake of the C++ ingest SHM under a unique
test name. No ROS needed."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time
import uuid

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_shm_producer import FakeIngestProducer  # noqa: E402
from scenes import box, render  # noqa: E402
from wp3_live import ViewInput, preset_config, run_perception_epoch  # noqa: E402
from wp3_live.async_tick import AsyncTickWorker, TickComputeState, async_result_drop_reason  # noqa: E402
from wp3_live.calib_check import CalibrationMonitor, TablePlaneCheck  # noqa: E402
from wp3_live.cpp_bridge import get_cpp_core  # noqa: E402
from wp3_live.contract import build_atomic_scene_payload  # noqa: E402
from wp3_live.fusion_tracker import tracker_from_config  # noqa: E402
from wp3_live.dwell_gate import WristDwellGate  # noqa: E402
from wp3_live.geometry_cache import CameraModelCache  # noqa: E402
from wp3_live.shm_ingest_client import ShmIngestClient  # noqa: E402
from wp3_live.temporal_cache import EpochTemporalCache  # noqa: E402

W, H = 848, 480
K = np.array([[608.0, 0, 424.0], [0, 608.0, 240.0], [0, 0, 1.0]])


def _look(pos, target=(0.0, 0.0, 0.0)):
    pos = np.asarray(pos, float)
    fwd = np.asarray(target, float) - pos
    fwd /= np.linalg.norm(fwd)
    up = np.array([0, 0, 1.0]) if abs(fwd[2]) < 0.95 else np.array([0, 1.0, 0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right); down /= np.linalg.norm(down)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, pos
    return T


T_CAM = {"wrist": np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 0.45], [0, 0, 0, 1]]),
         "side": _look((-0.38, -0.38, 0.37)), "third": _look((0.40, -0.30, 0.40))}
FRAME = {"wrist": "wrist_color_optical_frame", "side": "tripod_color_optical_frame",
         "third": "third_color_optical_frame"}
OBJECTS = [box(0.0, 0.0, 10.0, 0.0, 0.015), box(0.08, 0.05, -30.0, 0.0, 0.015), box(-0.06, 0.07, 75.0, 0.0, 0.015)]


@pytest.fixture(scope="module")
def frames():
    cache = CameraModelCache()
    rng = np.random.default_rng(7)
    out = {}
    for role in ("wrist", "side", "third"):
        cam = cache.get(role, W, H, K.reshape(-1), np.zeros(5), FRAME[role], 0.001)
        rgb, dep = render(cam, T_CAM[role], OBJECTS, rng, noise_m=0.0005)
        out[role] = (np.ascontiguousarray(rgb, dtype=np.uint8), np.ascontiguousarray(dep, dtype=np.uint16))
    return out


@pytest.fixture()
def producer(frames):
    if not sys.platform.startswith("linux") or not os.access("/dev/shm", os.W_OK):
        pytest.skip("Linux shared-memory integration test")
    name = f"/wp3_test_async_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    p = FakeIngestProducer(name, W, H)
    for role in ("wrist", "side", "third"):
        p.set_camera_info(role, K, FRAME[role])
    yield p
    p.close()


def _publish_all(p, frames, stamp_ns):
    for role in ("wrist", "side", "third"):
        p.publish(role, frames[role][0], frames[role][1], stamp_ns)


def _cfg():
    return preset_config("printed_jenga")


def _make_req(client, req_id, calib_epoch, now_s):
    views = {}
    stamps = {}
    for role in ("wrist", "side", "third"):
        meta = client.read_latest_pair_meta(role)
        cm = client.read_camera_model(role)
        views[role] = {"meta": meta, "cam": (cm.width, cm.height, np.asarray(cm.K).reshape(-1), np.asarray(cm.D),
                                             cm.frame_id, 0.001),
                       "T_tc": T_CAM[role], "is_fresh": True, "is_frozen": False}
        stamps[role] = (meta["h_rgb"], meta["h_dep"])
    return {"req_id": req_id, "epoch_id": req_id, "calib_epoch": calib_epoch, "now_s": now_s,
            "generation": client.producer_generation, "views": views, "health_roles": ["wrist", "side", "third"],
            "robot_links": None, "joints": [], "gyro": [], "stamps": stamps}


def _serial_epoch(client, cfg, epoch_id, now_s, monitor, dwell_gate, tcache):
    """The node's serial tick (SHM copy -> ViewInput -> dwell -> plane check -> policy), outside ROS."""
    cache = CameraModelCache()
    vis = {}
    for role in ("wrist", "side", "third"):
        meta = client.read_latest_pair_meta(role)
        rgb_d, dep_d = client.copy_pair_arrays(meta)
        cm = client.read_camera_model(role)
        cam = cache.get(role, cm.width, cm.height, np.asarray(cm.K).reshape(-1), np.asarray(cm.D), cm.frame_id, 0.001)
        vis[role] = ViewInput(role="tripod" if role == "side" else role, cam=cam, rgb_img=rgb_d["array"],
                              depth_raw=dep_d["array"], T_table_cam=T_CAM[role], stamp_ns=rgb_d["stamp_ns"],
                              rx_ns=rgb_d["rx_ns"], is_fresh=True, is_frozen=False, pose_frame_mode="table")
    w = vis["wrist"]
    cpp = get_cpp_core()
    gray = (cpp.rgb_roi_to_gray_cpp(w.rgb_img, 0, 0, W, H, 1) if cpp is not None
            else cv2.cvtColor(w.rgb_img, cv2.COLOR_RGB2GRAY))
    dwell = dwell_gate.evaluate(w.stamp_ns * 1e-9, gray)
    ref = (0.5 * (cfg.roi_xyz_min[0] + cfg.roi_xyz_max[0]), 0.5 * (cfg.roi_xyz_min[1] + cfg.roi_xyz_max[1]), 0.0)
    for role, vi in vis.items():
        assert monitor.observe(role, now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m, vi.T_table_cam,
                               ref_xyz_table=ref) != "mismatch"
    return run_perception_epoch(wrist=vis["wrist"], side=vis["side"], config=cfg, policy="merged_corroborated",
                                dwell=dwell, robot_links=None, epoch_id=epoch_id, temporal_cache=tcache,
                                third=vis["third"])


def _pose_tuple(ep):
    return [(float(p.xy_m[0]), float(p.xy_m[1]), float(p.yaw_rad), float(p.z_top_m), tuple(p.dims_mm), int(p.n_points))
            for p in ep.poses]


def _wait(pred, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def _shm_listing():
    # Only names this code could create (wp3_* files, multiprocessing psm_/sem.mp-). Other processes (e.g. the
    # live DDS stack's fastrtps_* segments) come and go concurrently and are not ours.
    return {f for f in os.listdir("/dev/shm")
            if (f.startswith(("wp3_", "psm_", "sem.mp-")) and not f.startswith("wp3_test_async_")
                and not f.startswith("wp3_ingest_v1_"))}


def test_async_same_poses_as_serial(producer, frames):
    cfg = _cfg()
    base_ns = time.time_ns()
    w = AsyncTickWorker(shm_name=producer.name, cfg=_cfg(), policy="merged_corroborated")
    try:
        assert _wait(lambda: w.ready), w.failed
        client = ShmIngestClient(producer.name)
        assert client.connect()
        mon = CalibrationMonitor(plane=TablePlaneCheck(max_offset_mm=15.0, warn_offset_mm=6.0))
        dg, tc = WristDwellGate(require_fk=cfg.require_fk_for_moving_wrist), EpochTemporalCache()
        for k in range(3):
            st = base_ns + k * 33_333_333
            _publish_all(producer, frames, st)
            now_s = st * 1e-9 + 0.01
            req = _make_req(client, k + 1, cfg.calib_epoch, now_s)
            assert w.submit(req)
            assert _wait(lambda: not w.busy), w.failed
            res = w.take_result()
            ref = _serial_epoch(client, cfg, k + 1, now_s, mon, dg, tc)
            assert res is not None and res["req_id"] == k + 1 and res["calib_epoch"] == cfg.calib_epoch
            assert res["epoch"].status == ref.status
            assert len(ref.poses) >= 1, ref.status
            assert _pose_tuple(res["epoch"]) == _pose_tuple(ref)
            assert res["epoch"].pose_sources == ref.pose_sources
            assert res["epoch"].primary_img_ctx is None            # overlay contexts are never shipped
            assert res["view_status"] == {} and all(res["present"].values())
        client.close()
    finally:
        w.stop()


def test_latest_only_one_in_flight_and_stale_drop(producer, frames):
    cfg = _cfg()
    w = AsyncTickWorker(shm_name=producer.name, cfg=_cfg(), policy="merged_corroborated")
    try:
        assert _wait(lambda: w.ready), w.failed
        client = ShmIngestClient(producer.name)
        client.connect()
        st = time.time_ns()
        _publish_all(producer, frames, st)
        assert w.submit(_make_req(client, 1, cfg.calib_epoch, st * 1e-9))
        assert not w.submit(_make_req(client, 2, cfg.calib_epoch, st * 1e-9))     # at most one in flight
        # Even a reply that arrived immediately must stay queued until consumed.
        assert _wait(lambda: not w.busy)
        res = w.take_result()
        assert res["req_id"] == 1 and w.take_result() is None                       # latest-only slot
        ctx = {"req_id": 1, "epoch_id": 1, "calib_epoch": cfg.calib_epoch, "frame_stamp_ns": st,
               "now_ns": st, "generation": client.producer_generation,
               "stamps": {role: (st, st) for role in FRAME}}
        assert async_result_drop_reason(res, ctx, cfg.calib_epoch, st * 1e-9 + 0.05, 0.35) is None
        # calibration epoch changed while the request was in flight -> drop
        assert async_result_drop_reason(res, ctx, cfg.calib_epoch + "#r1", st * 1e-9 + 0.05, 0.35) == "calibration_epoch"
        assert async_result_drop_reason(res, dict(ctx, req_id=2), cfg.calib_epoch, st * 1e-9, 0.35) == "request_mismatch"
        assert async_result_drop_reason(res, ctx, cfg.calib_epoch, st * 1e-9 + 1.0, 0.35) == "too_old"
        # the child follows the new epoch carried by the next request
        _publish_all(producer, frames, st + 33_333_333)
        assert w.submit(_make_req(client, 3, cfg.calib_epoch + "#r1", st * 1e-9 + 0.04))
        assert _wait(lambda: not w.busy)
        assert w.take_result()["calib_epoch"] == cfg.calib_epoch + "#r1"
        # a slot overwritten after selection is dropped, not mis-read
        req = _make_req(client, 4, cfg.calib_epoch, st * 1e-9 + 0.1)
        for k in range(4):
            _publish_all(producer, frames, st + (2 + k) * 33_333_333)
        assert w.submit(req) and _wait(lambda: not w.busy)
        res = w.take_result()
        assert set(res["view_status"].values()) == {"shm_slot_overwritten"} and not any(res["present"].values())
        client.close()
    finally:
        w.stop()


def test_fallback_flag_on_child_kill_and_timeout(producer, frames):
    cfg = _cfg()
    w = AsyncTickWorker(shm_name=producer.name, cfg=_cfg(), policy="merged_corroborated", timeout_s=0.5)
    try:
        assert _wait(lambda: w.ready)
        assert w.check() is None
        os.kill(w.child_pid, signal.SIGKILL)
        assert _wait(lambda: w.check() is not None, 5.0)
        assert not w.usable
        client = ShmIngestClient(producer.name); client.connect()
        _publish_all(producer, frames, time.time_ns())
        assert not w.submit(_make_req(client, 1, cfg.calib_epoch, time.time()))    # node then runs serial ticks
        client.close()
    finally:
        w.stop()
    # timeout: a stopped (SIGSTOP) child is detected without blocking the caller
    w = AsyncTickWorker(shm_name=producer.name, cfg=_cfg(), policy="merged_corroborated", timeout_s=0.3)
    try:
        assert _wait(lambda: w.ready)
        client = ShmIngestClient(producer.name); client.connect()
        os.kill(w.child_pid, signal.SIGSTOP)
        req = _make_req(client, 1, cfg.calib_epoch, time.time())
        assert w.submit(req)
        assert _wait(lambda: w.check() is not None, 3.0) and "timeout" in w.failed
        os.kill(w.child_pid, signal.SIGCONT)
        client.close()
    finally:
        w.stop()


def test_no_dev_shm_leftovers_after_sigint(producer):
    before = _shm_listing()
    script = textwrap.dedent(f"""
        import sys, time, signal
        sys.path.insert(0, {str(ROOT)!r})
        from wp3_live import preset_config
        from wp3_live.async_tick import AsyncTickWorker
        w = AsyncTickWorker(shm_name={producer.name!r}, cfg=preset_config("printed_jenga"), policy="merged_corroborated")
        while not w.ready and w.failed is None:
            time.sleep(0.01)
        try:
            print("CHILD", w.child_pid, flush=True)
            while True:
                time.sleep(0.05)
        except KeyboardInterrupt:
            w.stop()
            print("STOPPED", flush=True)
    """)
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, start_new_session=True)
    line = proc.stdout.readline()
    assert line.startswith("CHILD"), line
    child = int(line.split()[1])
    os.killpg(proc.pid, signal.SIGINT)          # like Ctrl-C: the whole process group gets SIGINT
    out, _ = proc.communicate(timeout=10)
    assert "STOPPED" in out
    assert _wait(lambda: not os.path.exists(f"/proc/{child}") or
                 open(f"/proc/{child}/stat").read().split()[2] == "Z", 5.0)
    assert _shm_listing() - before == set()        # nothing created in /dev/shm
    assert os.path.exists(producer.path)            # the ingest segment is never unlinked by the worker


def _scene(epoch, cfg, tracker, epoch_id, receipt_ns):
    tracks = tracker.update(epoch.poses, epoch.pose_sources, epoch.stamp_ns, receipt_ns * 1e-9,
                            side_fresh_global=True, pose_side_visible=epoch.pose_side_visible,
                            free_space=epoch.free_space)
    return build_atomic_scene_payload(epoch, tracks, cfg, epoch_id=epoch_id,
                                      publish_stamp_ns=receipt_ns, code_hash="synthetic")


def test_file_backed_worker_matches_serial_and_rejects_reused_slots(tmp_path, frames):
    """Run the same copy and compute code on a private map, even without Linux SHM or ROS."""
    cfg = _cfg()
    p = FakeIngestProducer("/wp3_test_async_local", W, H, directory=tmp_path)
    client = ShmIngestClient(p.name)
    client.shm_path = p.path
    try:
        for role in FRAME:
            p.set_camera_info(role, K, FRAME[role])
        assert client.connect()
        state = TickComputeState(dict(cfg=cfg, policy="merged_corroborated"))
        monitor = CalibrationMonitor(plane=TablePlaneCheck(max_offset_mm=15.0, warn_offset_mm=6.0))
        dwell = WristDwellGate(require_fk=cfg.require_fk_for_moving_wrist)
        cache = EpochTemporalCache()
        serial_tracker, worker_tracker = tracker_from_config(cfg), tracker_from_config(cfg)
        for epoch_id in (1, 2, 3):
            stamp = 1_000_000_000 + epoch_id * 33_333_333
            now_s = stamp * 1e-9 + .01
            _publish_all(p, frames, stamp)
            request = _make_req(client, epoch_id, cfg.calib_epoch, now_s)
            meta = request["views"]["wrist"]["meta"]
            sig = client.read_pair_signature(meta)
            assert sig["rgb_hw"] == sig["depth_hw"] == (H, W)
            assert client.read_pair_signature(dict(meta, h_dep=stamp + 1)) is None
            assert client.read_pair_signature(dict(meta, h_rgb=stamp + 1)) is None
            actual = state.compute(client, request)
            assert actual["stamps"] == request["stamps"]
            assert all("last_check" in actual["calib_diag"][role] for role in FRAME)
            expected = _serial_epoch(client, cfg, epoch_id, now_s, monitor, dwell, cache)
            assert len(expected.poses) >= 1
            assert actual["epoch"].status == expected.status
            assert _pose_tuple(actual["epoch"]) == _pose_tuple(expected)
            assert actual["epoch"].pose_sources == expected.pose_sources
            # Identical simulated observation and hand-off times on each path.
            receipt_ns = stamp + 40_000_000
            context = dict(request, now_ns=stamp + 10_000_000, frame_stamp_ns=stamp)
            assert async_result_drop_reason(actual, context, cfg.calib_epoch, receipt_ns * 1e-9, .35) is None
            reference = _scene(expected, cfg, serial_tracker, epoch_id, receipt_ns)
            scene = _scene(actual["epoch"], cfg, worker_tracker, epoch_id, receipt_ns)
            assert scene["tracks"] and scene["tracks"] == reference["tracks"]
            assert scene["publish_stamp_ns"] - scene["observation_stamp_ns"] == 40_000_000
            assert all(receipt_ns - tr["observation_stamp_ns"] == 40_000_000 for tr in scene["tracks"])
        for n in range(4):
            _publish_all(p, frames, stamp + (n + 1) * 33_333_333)
        assert client.read_pair_signature(meta) is None
        stale = state.compute(client, request)
        assert not stale["stamps"] and not any(stale["present"].values())
        assert set(stale["view_status"].values()) == {"shm_slot_overwritten"}
    finally:
        client.close()
        p.close()


def test_spawned_worker_no_stream_and_error():
    """Exercise the real process boundary with no connection to a producer."""
    cfg = _cfg()
    w = AsyncTickWorker(shm_name=None, cfg=cfg, policy="merged_corroborated", timeout_s=5)
    try:
        assert _wait(lambda: w.ready or w.failed)
        assert w.usable, w.failed
        req = dict(req_id=1, epoch_id=1, now_s=1.0, views={}, calib_epoch=cfg.calib_epoch)
        assert w.submit(req)
        assert _wait(lambda: not w.busy)
        assert not w.submit(dict(req, req_id=2))
        reply = w.take_result()
        assert reply["epoch"].status == "no_valid_stream"
        assert not reply["stamps"]
        assert w.submit({"req_id": 2})  # missing required fields exercise child failure
        assert _wait(lambda: w.check() is not None)
        assert not w.usable and w.take_result() is None
    finally:
        w.stop()
    assert not w._proc.is_alive() and not w._reader.is_alive() and not w._writer.is_alive()
