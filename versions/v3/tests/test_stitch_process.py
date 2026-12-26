"""8 Dec 2026: out-of-process stitcher parity, concurrent SIGKILL fallback, FD hygiene, advisory_mode=off, and dwell_gate locking."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np
import pytest

IMPL_ROOT = Path(__file__).resolve().parents[1]
for p in (IMPL_ROOT, IMPL_ROOT / 'ros2_ws' / 'src' / 'wp3_live_perception'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from wp3_live.dwell_gate import WristDwellGate  # noqa: E402
from wp3_live.gpu_env_stitcher import AsyncStitchWorker, MultiViewEnvironmentStitcher, decode_wp3c_binary  # noqa: E402
from wp3_live import stitch_process as sp  # noqa: E402

H, W = 120, 160


def _views():
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    rays = np.dstack(((u - 80) / 150.0, (v - 60) / 150.0, np.ones_like(u))).astype(np.float32)
    rng = np.random.default_rng(3)
    out = {}
    for k, (x, z) in {'wrist': (0.0, 0.45), 'tripod': (-0.05, 0.5), 'third': (0.05, 0.55)}.items():
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = (x, 0.0, z)
        d = (np.full((H, W), z * 1000.0) + rng.normal(0, 1.0, (H, W)))
        d[40:70, 60:90] -= 38.0
        out[k] = {'depth_raw': d.astype(np.uint16), 'rgb_img': rng.integers(0, 255, (H, W, 3), dtype=np.uint8),
                  'rays_f32': rays, 'depth_scale_m': 0.001, 'T_table_cam': T}
    return out


def _wait(worker, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = worker.poll()
        if r is not None:
            return r
        time.sleep(0.05)
    raise AssertionError('no stitched frame')


@pytest.mark.parametrize('stride', [1, 2])
def test_process_worker_matches_in_process_stitch(stride):
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=stride)
    views = _views()
    ref = st.stitch(views, frame_id='jenga_table', mode='splats')
    w = sp.make_stitch_worker(st, log=lambda m: None)
    try:
        assert isinstance(w, sp.AutoStitchWorker) and w.mode == 'process'
        w.submit(views, seq=7, stamp_ns=123, calib_epoch=5, frame_id='jenga_table', mode='splats')
        env, pkt, seq, stamp = _wait(w)
    finally:
        w.stop()
    assert (seq, stamp) == (7, 123)
    assert env.backend.endswith('+proc')
    assert env.per_view_counts == ref.per_view_counts
    np.testing.assert_allclose(env.pts_xyz, ref.pts_xyz, atol=1e-6)
    np.testing.assert_array_equal(env.rgb_u8, ref.rgb_u8)
    dec = decode_wp3c_binary(pkt)
    assert dec['seq'] == 7 and len(dec['pts_xyz']) == len(ref.pts_xyz)


def test_switch_off_keeps_the_thread_worker(monkeypatch):
    monkeypatch.setenv('WP3_STITCH_PROCESS', '0')
    w = sp.make_stitch_worker(MultiViewEnvironmentStitcher(use_gpu=False, stride=2))
    try:
        assert isinstance(w, AsyncStitchWorker)
    finally:
        w.stop()


def test_a_dead_child_falls_back_to_the_thread_worker(monkeypatch):
    monkeypatch.setattr(sp.sys, 'executable', '/bin/false')
    monkeypatch.setattr(sp, '_STARTUP_TIMEOUT_S', 2.0)
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=2)
    w = sp.make_stitch_worker(st, log=lambda m: None)
    try:
        time.sleep(0.5)
        views = _views()
        deadline = time.time() + 10
        res = None
        while res is None and time.time() < deadline:
            w.submit(views, seq=1, stamp_ns=1, calib_epoch=None, frame_id='jenga_table', mode='splats')
            time.sleep(0.2)
            res = w.poll()
        assert res is not None and w.mode == 'thread'
        assert not res[0].backend.endswith('+proc')
    finally:
        w.stop()


def test_sigkill_mid_run_falls_back_cleanly_under_concurrent_access_and_closes_fds():
    """A process killed mid-run must switch to threads without racing or leaking file descriptors."""
    fd_dir = '/dev/fd' if sys.platform == 'darwin' else '/proc/self/fd'
    fd_before = len(os.listdir(fd_dir))
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=2)
    views = _views()
    w = sp.make_stitch_worker(st, log=lambda m: None)
    errors: list[Exception] = []
    try:
        w.submit(views, seq=1, stamp_ns=10, calib_epoch=1, frame_id='jenga_table', mode='splats')
        env1, _, _, _ = _wait(w)
        assert env1.backend.endswith('+proc')
        os.kill(w._proc._proc.pid, signal.SIGKILL)

        stop_ev = threading.Event()
        got_fallback = threading.Event()

        def submitter():
            seq = 2
            while not stop_ev.is_set():
                try:
                    w.submit(views, seq=seq, stamp_ns=seq * 10, calib_epoch=1, frame_id='jenga_table', mode='splats')
                    seq += 1
                except Exception as e:
                    errors.append(e)
                time.sleep(0.03)

        def poller():
            while not stop_ev.is_set():
                try:
                    r = w.poll()
                    if r is not None and w.mode == 'thread' and not r[0].backend.endswith('+proc'):
                        got_fallback.set()
                        return
                except Exception as e:
                    errors.append(e)
                time.sleep(0.02)

        t1 = threading.Thread(target=submitter, daemon=True)
        t2 = threading.Thread(target=poller, daemon=True)
        t1.start(); t2.start()
        assert got_fallback.wait(timeout=10.0), 'thread fallback did not produce a frame after SIGKILL'
        stop_ev.set()
        t1.join(timeout=2.0); t2.join(timeout=2.0)
        assert not errors, errors
    finally:
        w.stop()
        w.stop()  # idempotent
    fd_after = len(os.listdir(fd_dir))
    assert fd_after <= fd_before + 2, f'FD leak: before={fd_before}, after={fd_after}'


def test_advisory_mode_off_spawns_zero_stitch_children(tmp_path):
    """P0 invariant: advisory_mode=off constructs zero stitch workers and spawns zero child processes."""
    rclpy = pytest.importorskip('rclpy')
    from rclpy.parameter import Parameter
    from wp3_live_perception import live_node as ln

    rclpy.init()
    node = None
    try:
        node = ln.WP3LivePerceptionNode(parameter_overrides=[
            Parameter('config', Parameter.Type.STRING,
                      str(IMPL_ROOT / 'ros2_ws/src/wp3_live_perception/config/printed_jenga_live.json')),
            Parameter('save_dir', Parameter.Type.STRING, str(tmp_path / 'off_run')),
            Parameter('advisory_mode', Parameter.Type.STRING, 'off'),
            Parameter('enable_gpu_stitcher', Parameter.Type.BOOL, True),
            Parameter('gpu_mode', Parameter.Type.STRING, 'off'),
        ])
        assert node._env_stitcher is None
        assert node._detector_worker is None
        assert node._boundary_worker is None
        assert node._last_gpu_telemetry.get('advisory_mode') == 'off'
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_dwell_gate_thread_safe_under_concurrent_push_and_evaluate():
    """4 Dec thread-race regression: concurrent joint/IMU pushes and evaluate() never raise RuntimeError."""
    gate = WristDwellGate(require_fk=True)
    stop = threading.Event()
    errors: list[Exception] = []

    def writer():
        t = 1.0
        q = np.zeros(6)
        w = np.zeros(3)
        while not stop.is_set():
            try:
                gate.push_joint_state(t, q)
                gate.push_imu_gyro(t, w)
                t += 0.005
            except Exception as e:
                errors.append(e)

    def reader():
        t = 1.0
        while not stop.is_set():
            try:
                gate.evaluate(t)
                t += 0.005
            except Exception as e:
                errors.append(e)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for th in threads:
        th.start()
    time.sleep(0.5)
    stop.set()
    for th in threads:
        th.join(timeout=2.0)
    assert not errors, errors
