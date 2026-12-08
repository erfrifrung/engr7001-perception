"""Astra red-team regression tests for WP3 (pure Python; rclpy stubbed for imports only).

Fixed findings are plain tests; open findings are strict xfails (a fix flips them, so the marker is removed on
purpose). Numbers: scripts/astra_monte_carlo.py; write-up: engr7001-digital-twin docs/ASTRA_AUDIT_REPORT.md.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ros_stubs  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from bench.score import yaw_err  # noqa: E402
from wp3_live.config import BlockSpec  # noqa: E402
from wp3_live.fusion_tracker import symmetry_yaw_diff_rad  # noqa: E402
from wp3_live.proposals import fit_cuboid_top, fold_yaw_rad  # noqa: E402

import astra_monte_carlo as mc  # noqa: E402

BLOCK = BlockSpec()


# --------------------------------------------------------------------------------------------- yaw symmetry
def test_fold_and_diff_helpers_respect_180_deg_symmetry():
    rng = np.random.default_rng(0)
    for _ in range(5000):
        y, ref = rng.uniform(-20, 20), rng.uniform(-4, 4)
        f = fold_yaw_rad(y, ref, False)
        assert ref - math.pi / 2 - 1e-9 <= f < ref + math.pi / 2 + 1e-9 and abs(math.sin(f - y)) < 1e-9
        a, b = rng.uniform(-10, 10), rng.uniform(-10, 10)
        assert abs(math.degrees(symmetry_yaw_diff_rad(a, b, False)) - yaw_err(a, b)) < 1e-6
        assert abs(symmetry_yaw_diff_rad(a, b + math.pi, False) - symmetry_yaw_diff_rad(a, b, False)) < 1e-9
        assert symmetry_yaw_diff_rad(a, a + math.pi / 2, True) < 1e-9


def test_square_fold_stays_within_45_deg_of_reference():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        y, ref = rng.uniform(-10, 10), rng.uniform(-3, 3)
        f = fold_yaw_rad(y, ref, True)
        assert abs(f - ref) <= math.pi / 4 + 1e-9 and abs(math.sin(2 * (f - y))) < 1e-9


def test_block_turned_180_deg_fits_to_the_same_pose():
    rng = np.random.default_rng(2)
    for _ in range(100):
        y = rng.uniform(-math.pi, math.pi)
        pts = mc.block_top_points(y, rng)
        rot = pts.copy()
        rot[:, :2] = 2 * pts[:, :2].mean(axis=0) - pts[:, :2]
        f1, _ = fit_cuboid_top(pts, BLOCK)
        f2, _ = fit_cuboid_top(rot, BLOCK)
        assert symmetry_yaw_diff_rad(f1.yaw_rad, f2.yaw_rad, False) < math.radians(0.01)
        assert math.hypot(f1.xy_m[0] - f2.xy_m[0], f1.xy_m[1] - f2.xy_m[1]) < 0.004
        assert 0.0 <= f1.yaw_deg_mod < 180.0


def test_gpu_geometry_yaw_is_the_long_axis():
    """cv2.minAreaRect's angle convention changed in OpenCV 4.5; the detector swaps w/h so yaw = long axis."""
    rng = np.random.default_rng(3)
    from wp3_live.gpu_object_detector import GPUObjectDetector
    det = GPUObjectDetector(use_gpu=False)
    for y in np.radians([0, 20, 45, 70, 89, 91, 135, 179, -60]):
        pts = mc.block_top_points(float(y), rng)
        d = det.detect_from_points_and_views(pts, np.full((len(pts), 3), (200, 160, 110), np.uint8))["detections"][0]
        gy = d["yaw_rad"] if isinstance(d, dict) else d.yaw_rad
        assert math.degrees(symmetry_yaw_diff_rad(gy, float(y), False)) < 2.0


def test_off_row_block_keeps_its_yaw():
    """F5 fixed: min-area robust footprint keeps off-row block yaw within 1.5 deg across 3..45 deg."""
    rng = np.random.default_rng(4)
    for off in (3.0, 5.0, 7.0, 15.0, 30.0, 45.0):
        f, _ = fit_cuboid_top(mc.block_top_points(math.radians(off), rng), BLOCK)
        assert f is not None
        assert math.degrees(symmetry_yaw_diff_rad(f.yaw_rad, math.radians(off), False)) < 1.5, off


def test_square_wooden_cube_keeps_its_yaw_across_rotations():
    """Square 45x45x38 mm cubes (degenerate PCA) satisfy TR-3 yaw <= 2.0 deg (mean < 1.0 deg) mod 90 deg."""
    cube_spec = BlockSpec(name="wooden_cube_45", length_m=0.045, width_m=0.045, height_m=0.038,
                          edge_loss_m=0.005, size_tol=0.24, min_fill=0.55, square_symmetry=True)
    rng = np.random.default_rng(42)
    errs = []
    for off in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0):
        u = rng.uniform(-0.0225, 0.0225, 450)
        v = rng.uniform(-0.0225, 0.0225, 450)
        c, s = math.cos(math.radians(off)), math.sin(math.radians(off))
        pts = np.column_stack((c * u - s * v, s * u + c * v, np.full(450, 0.038) + rng.normal(0, 0.0005, 450)))
        f, _ = fit_cuboid_top(pts, cube_spec)
        assert f is not None, off
        err = math.degrees(symmetry_yaw_diff_rad(f.yaw_rad, math.radians(off), True))
        errs.append(err)
        assert err <= 2.0, (off, f.yaw_deg_mod, err)
    assert float(np.mean(errs)) < 1.0, errs


# --------------------------------------------------------------------------------------------- board orientation
def _register_board():
    with ros_stubs.stubbed():
        import scripts.register_board as rb
    return rb


def test_orientation_seed_reads_both_saved_formats():
    read_seed = _register_board().orientation_seed
    matrix = np.eye(4).tolist()
    for reference in ({"diagnostics": {"wrist": {"board_top_from_optical": matrix}}},
                      {"diagnostics": {}, "poses": {"wrist": {"board_from_optical": matrix}}}):
        np.testing.assert_array_equal(read_seed(reference, "wrist"), matrix)
        assert read_seed(reference, "third") is None
    with pytest.raises(ValueError, match="invalid orientation seed"):
        read_seed({"diagnostics": {"wrist": {"board_from_optical": np.zeros((4, 4)).tolist()}}}, "wrist")


def _board_fit(seed_turn_deg, rng):
    fit_board_camera_single_frame = _register_board().fit_board_camera_single_frame
    k = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1.0]])
    T_bc = mc.random_board_view(rng)
    img = mc.render_board(np.linalg.inv(T_bc), k, noise=2.0, rng=rng)
    turn = np.eye(4)
    turn[:3, :3] = Rotation.from_euler("z", seed_turn_deg, degrees=True).as_matrix()
    info, T_fit = fit_board_camera_single_frame(img, np.full((480, 640), 500, np.uint16), k, np.zeros(5),
                                                seed_board_from_optical=turn @ T_bc)
    dr = math.degrees(Rotation.from_matrix(np.asarray(T_fit)[:3, :3].T @ T_bc[:3, :3]).magnitude())
    return info, dr


def test_register_board_recovers_order_from_a_seed_within_90_deg():
    rng = np.random.default_rng(5)
    for turn in (0, 25, -40, 70):
        info, dr = _board_fit(turn, rng)
        assert dr < 0.5
        assert abs(info["seed_rotation_deg"] - abs(turn)) < 1.0


def test_register_board_reports_a_seed_that_flipped_the_board():
    """Past 90 deg the nearer corner order is the wrong one; the fit is then 180 deg off. seed_rotation_deg shows
    it (> SEED_MAX_ROTATION_DEG), and main() no longer passes the stationary smoke gate on it."""
    SEED_MAX_ROTATION_DEG = _register_board().SEED_MAX_ROTATION_DEG
    rng = np.random.default_rng(6)
    info, dr = _board_fit(110, rng)
    assert dr > 170.0
    assert info["seed_rotation_deg"] > SEED_MAX_ROTATION_DEG


def test_cross_view_disagreement_flags_panned_side_camera():
    """TR-10: horizontal camera pan/slide (invisible to TablePlaneCheck) is flagged by cross_view_disagreement."""
    from types import SimpleNamespace
    from wp3_live.geometry_cache import CameraModel
    from wp3_live.policies import compute_cross_view_disagreement

    # Overhead-oblique camera looking at (0, 0, 0) from (0, -0.45, 0.45)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = CameraModel(camera_id="tripod", width=640, height=480, K=K, D=np.zeros(5))
    cam_pos = np.array([0.0, -0.45, 0.45], dtype=np.float64)
    z_axis = -cam_pos / np.linalg.norm(cam_pos)
    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_axis = np.cross(z_axis, x_axis)
    T_ts = np.eye(4, dtype=np.float64)
    T_ts[:3, 0], T_ts[:3, 1], T_ts[:3, 2], T_ts[:3, 3] = x_axis, y_axis, z_axis, cam_pos

    # Render exact depth map of table z=0 + 45x45x38 mm cube centered at (0, 0, 0.019)
    uu, vv = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
    dx = (uu - 320.0) / 600.0
    dy = (vv - 240.0) / 600.0
    rays_cam = np.stack((dx, dy, np.ones_like(dx)), axis=-1)
    rays_tbl = rays_cam @ T_ts[:3, :3].T
    t_tbl = (0.0 - cam_pos[2]) / rays_tbl[:, :, 2]
    t_top = (0.038 - cam_pos[2]) / rays_tbl[:, :, 2]
    hit_x = cam_pos[0] + t_top * rays_tbl[:, :, 0]
    hit_y = cam_pos[1] + t_top * rays_tbl[:, :, 1]
    on_cube = (np.abs(hit_x) <= 0.0225) & (np.abs(hit_y) <= 0.0225)
    depth_m = np.where(on_cube, t_top, t_tbl).astype(np.float32)

    cube = BlockSpec(name="wooden_cube_45", length_m=0.045, width_m=0.045, height_m=0.038,
                     edge_loss_m=0.005, size_tol=0.24, min_fill=0.55, square_symmetry=True)
    rng = np.random.default_rng(7)
    u = rng.uniform(-0.0225, 0.0225, 450)
    v = rng.uniform(-0.0225, 0.0225, 450)
    fit, _ = fit_cuboid_top(np.column_stack((u, v, np.full(450, 0.038))), cube)
    assert fit is not None

    sv_ok = SimpleNamespace(cam=cam, T_table_cam=T_ts, depth_m=depth_m)
    d_ok = compute_cross_view_disagreement([fit], {"tripod": sv_ok}, cube)
    assert d_ok["max_mm"] < 5.0, d_ok
    assert d_ok["suspect_cameras"] == [], d_ok

    # In-plane 45 mm lateral slide of tripod camera (table plane z=0 unchanged!)
    T_shifted = T_ts.copy()
    T_shifted[0, 3] += 0.045
    sv_bad = SimpleNamespace(cam=cam, T_table_cam=T_shifted, depth_m=depth_m)
    d_bad = compute_cross_view_disagreement([fit], {"tripod": sv_bad}, cube)
    assert d_bad["max_mm"] > 15.0, d_bad
    assert "tripod" in d_bad["suspect_cameras"], d_bad


def test_tracker_tolerates_ntp_jitter_and_resets_on_bag_rewind():
    """Small (<0.5 s) NTP/clock jitter must NOT wipe tracked obstacles; genuine >0.5 s bag rewind resets."""
    from wp3_live.config import PolicyThresholds
    from wp3_live.fusion_tracker import WP3TemporalTracker

    tr = WP3TemporalTracker(BLOCK, PolicyThresholds(), retire_on_observed_free=True, hidden_retire_max_s=60.0)
    rng = np.random.default_rng(11)
    fit, _ = fit_cuboid_top(mc.block_top_points(0.0, rng), BLOCK)
    assert fit is not None

    t1 = tr.update([fit], ["wrist"], stamp_ns=10_000_000_000, now_s=10.0)
    assert len(t1) == 1 and t1[0].track_id == 1

    # 50 ms backwards wall-clock NTP adjustment -> track 1 survives intact!
    t2 = tr.update([], [], stamp_ns=0, now_s=9.95)
    assert len(t2) == 1 and t2[0].track_id == 1

    # 2.0 s backwards bag seek -> resets cleanly
    t3 = tr.update([], [], stamp_ns=0, now_s=7.9)
    assert t3 == []


def test_cross_view_disagreement_handles_flattened_1d_camera_K():
    """Live ROS 2 CameraInfo produces 1D 9-element CameraModel.K; compute_cross_view_disagreement must not crash."""
    from types import SimpleNamespace
    from wp3_live.policies import compute_cross_view_disagreement

    rng = np.random.default_rng(12)
    fit, _ = fit_cuboid_top(mc.block_top_points(0.0, rng), BLOCK)
    assert fit is not None
    cam_1d = SimpleNamespace(K=np.array([600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0], dtype=np.float64))
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = 0.5
    depth_m = np.full((480, 640), 0.5, dtype=np.float32)
    sv = SimpleNamespace(cam=cam_1d, T_table_cam=T, depth_m=depth_m)
    res = compute_cross_view_disagreement([fit], {"tripod": sv}, BLOCK)
    assert isinstance(res, dict) and "max_mm" in res and "status" in res
    # Missing/zero corroborating depth must report max_mm=None and status="no_corroborating_depth" (never 0.0 mm!)
    sv_zero = SimpleNamespace(cam=cam_1d, T_table_cam=T, depth_m=np.zeros((480, 640), dtype=np.float32))
    res_none = compute_cross_view_disagreement([fit], {"tripod": sv_zero}, BLOCK)
    assert res_none["max_mm"] is None and res_none["status"] == "no_corroborating_depth"
