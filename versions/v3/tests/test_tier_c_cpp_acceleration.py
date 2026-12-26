"""Regression & parity tests for Tier-C C++17 core, SHM client contract, and out-of-process advisory worker."""
from __future__ import annotations

from importlib.util import find_spec
import os
import signal
import time
import numpy as np
import pytest

from wp3_live.config import load_runtime_config
from wp3_live.cpp_bridge import cpp_core_status, get_cpp_core
from wp3_live.geometry_cache import CameraModel, deproject_roi_points_fast
from wp3_live.heightmap_core import HeightmapGrid, build_heightmap_fast, extract_height_band_components
from wp3_live.policies import ViewInput, run_perception_epoch
from wp3_live.shm_ingest_client import ShmIngestClient
from wp3_live.advisory_process import ProcessAdvisoryHub, optional_gpu_lock


def _make_synth_scene(W: int = 640, H: int = 480):
    K = np.array([[615.0 * W / 640.0, 0.0, W / 2.0], [0.0, 615.0 * H / 480.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = CameraModel(camera_id="wrist", width=W, height=H, K=K, D=np.zeros(5), frame_id="wrist_color_optical_frame")
    T_w = np.eye(4, dtype=np.float64)
    T_w[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_w[:3, 3] = [0.0, 0.0, 0.45]
    rng = np.random.default_rng(7)
    rgb = np.clip(140 + rng.integers(-12, 13, (H, W, 3)), 0, 255).astype(np.uint8)
    dep = np.full((H, W), 450, dtype=np.uint16)
    dep[H // 2 - 28 : H // 2 + 28, W // 2 - 28 : W // 2 + 28] = 412
    # Inject some invalid zero & far depths
    dep[10:20, 10:20] = 0
    dep[30:40, 30:40] = 5000
    return cam, T_w, rgb, dep


def test_cpp_core_bit_exact_parity_and_edge_cases(monkeypatch):
    # A present but broken extension must still fail the required import below.
    required = cpp_core_status()["mode"] in ("required", "strict", "on")
    if not required and find_spec("wp3_live._wp3_cpp_core") is None:
        pytest.skip("C++ extension absent. On Linux run bash cpp/build_cpp_core.sh from versions/v3")
    cam, T_w, rgb, dep = _make_synth_scene()
    roi_min = (-0.20, -0.15, -0.02)
    roi_max = (0.20, 0.15, 0.25)
    grid = HeightmapGrid.from_roi(roi_min[:2], roi_max[:2], cell_m=0.002)

    monkeypatch.setenv("WP3_CPP_CORE", "0")
    assert get_cpp_core() is None
    py_dep = deproject_roi_points_fast(dep, rgb, cam, T_w, roi_min, roi_max, need_pts_cam=False)
    py_hm = build_heightmap_fast(py_dep["pts_tbl_f32"], py_dep["rgb_u8"], grid)
    py_regs = extract_height_band_components(py_hm, block_h_m=0.038)

    monkeypatch.setenv("WP3_CPP_CORE", "required")
    cpp_mod = get_cpp_core()
    assert cpp_mod is not None
    assert cpp_core_status()["active"] is True
    c_dep = deproject_roi_points_fast(dep, rgb, cam, T_w, roi_min, roi_max, need_pts_cam=False)
    c_hm = build_heightmap_fast(c_dep["pts_tbl_f32"], c_dep["rgb_u8"], grid)
    c_regs = extract_height_band_components(c_hm, block_h_m=0.038)

    assert py_dep["pts_tbl_f32"].shape == c_dep["pts_tbl_f32"].shape
    assert np.allclose(py_dep["pts_tbl_f32"], c_dep["pts_tbl_f32"], atol=1e-6)
    assert np.array_equal(py_dep["rgb_u8"], c_dep["rgb_u8"])
    assert np.array_equal(np.isfinite(py_hm.h_filled), np.isfinite(c_hm.h_filled))
    fin = np.isfinite(py_hm.h_filled)
    assert np.allclose(py_hm.h_filled[fin], c_hm.h_filled[fin], atol=1e-6)
    assert np.array_equal(py_hm.counts, c_hm.counts)
    assert np.array_equal(py_hm.color_valid, c_hm.color_valid)
    assert np.array_equal(py_hm.color_rgb, c_hm.color_rgb)
    assert len(py_regs) == len(c_regs)

    # Edge case: NaN & empty points
    pts_nan = np.array([[np.nan, 0.0, 0.04], [0.0, 0.0, np.inf], [99.0, 99.0, 0.04]], dtype=np.float32)
    hm_empty = build_heightmap_fast(pts_nan, None, grid)
    assert int(np.sum(hm_empty.counts)) == 0
    assert len(hm_empty.pts_tbl) == 0

    # Fast strided ROI gray
    gray = cpp_mod.rgb_roi_to_gray_cpp(rgb, 0, 0, rgb.shape[1], rgb.shape[0], 2)
    assert gray.shape == (rgb.shape[0] // 2, rgb.shape[1] // 2)
    assert gray.dtype == np.uint8


def test_shm_client_handles_missing_segment_gracefully():
    client = ShmIngestClient(shm_name="/wp3_nonexistent_test_shm_9999")
    assert client.connect() is False
    alive, tel = client.check_health()
    assert alive is False
    assert tel["connected"] is False
    assert client.read_camera_model("wrist") is None
    assert client.read_latest_pair_meta("wrist") is None
    assert client.drain_joint_states() == []
    assert client.drain_gyro_samples() == []
    client.close()


def test_advisory_process_parallel_and_sigkill_isolation():
    with optional_gpu_lock(True):
        pass
    hub = ProcessAdvisoryHub(
        enable_detector=True,
        enable_boundary=True,
        use_gpu=False,
    )
    try:
        assert hub.child_pid > 0
        pts = np.array([[0.0, 0.0, 0.038], [0.01, 0.0, 0.038], [0.0, 0.01, 0.038]], dtype=np.float32)
        rgb = np.full((3, 3), 180, dtype=np.uint8)
        hub.detector_worker.submit(1, "ep1", pts, rgb, {}, ())
        det = None
        for _ in range(50):
            det = hub.detector_worker.poll("ep1")
            if det is not None:
                break
            time.sleep(0.05)
        assert det is not None
        assert det.get("worker_mode") == "process"

        hub.boundary_worker.submit(1, "ep1", pts, (), det.get("detections", []), (), [])
        bnd = None
        for _ in range(50):
            bnd = hub.boundary_worker.poll("ep1")
            if bnd is not None:
                break
            time.sleep(0.05)
        assert bnd is not None
        assert bnd.get("worker_mode") == "process"

        # SIGKILL child mid-run: parent must NOT crash or hang!
        os.kill(hub.child_pid, signal.SIGKILL)
        hub.detector_worker.submit(2, "ep1", pts, rgb, {}, ())
        time.sleep(0.25)
        assert hub.mode == "dead"
        # Submitting after death is a safe non-blocking no-op
        hub.detector_worker.submit(3, "ep1", pts, rgb, {}, ())
    finally:
        hub.stop()
