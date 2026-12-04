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


@pytest.mark.xfail(strict=True, reason="P2 open: fit_cuboid_top's percentile spans read ~92 % of the true extent, so "
                                       "a candidate turned toward the row axis scores a lower size_err and a block "
                                       "up to ~8 deg off-row is reported ON the row (full offset as yaw error)")
def test_off_row_block_keeps_its_yaw():
    rng = np.random.default_rng(4)
    for off in (3.0, 5.0, 7.0):
        f, _ = fit_cuboid_top(mc.block_top_points(math.radians(off), rng), BLOCK)
        assert abs(math.degrees(f.yaw_rad) - off) < 1.5, off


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
