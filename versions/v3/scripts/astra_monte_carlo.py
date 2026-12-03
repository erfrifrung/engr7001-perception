#!/usr/bin/env python3
"""Astra red-team Monte Carlo for WP3 perception (pure Python: no ROS, no GPU; rclpy is stubbed for imports only).

Each experiment attacks one claim WP3's poses depend on and prints measured numbers; the twin repository's
docs/ASTRA_AUDIT_REPORT.md quotes them. Deterministic (fixed seeds).

    python3 scripts/astra_monte_carlo.py [--quick] [--only P2 P4] [--json out.json]

  P1  yaw folding helpers: 180-deg (and 90-deg square) symmetry, range, agreement between modules
  P2  fit_cuboid_top: yaw error vs true offset from the row axis (row-prior snapping) and reported dims bias
  P3  fit_cuboid_top: the same block turned 180 deg gives the same pose
  P4  TablePlaneCheck: which camera moves are caught, and how large the block error of the missed ones is
  P5  register_board: 180-deg corner order with a seed from a moved camera; pose accuracy vs image noise
  P6  GPU geometry detector (minAreaRect) yaw vs fit_cuboid_top yaw
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import ros_stubs  # noqa: E402  (tests/ros_stubs.py: rclpy stand-ins while register_board is imported)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from bench.score import yaw_err  # noqa: E402
from wp3_live.calib_check import TablePlaneCheck  # noqa: E402
from wp3_live.config import BlockSpec  # noqa: E402
from wp3_live.fusion_tracker import symmetry_yaw_diff_rad  # noqa: E402
from wp3_live.geometry_cache import CameraModel  # noqa: E402
from wp3_live.proposals import fit_cuboid_top, fold_yaw_rad  # noqa: E402

RESULTS: dict[str, dict] = {}
BLOCK = BlockSpec()


def pct(a, ps=(50, 95, 99)):
    a = np.asarray(a, float)
    if a.size == 0:
        return None
    return {f"p{p}": round(float(np.percentile(a, p)), 3) for p in ps}


def report(key, title, **vals):
    RESULTS[key] = {"title": title, **vals}
    print(f"\n[{key}] {title}")
    for k, v in vals.items():
        print(f"    {k}: {v}")


def block_top_points(yaw, rng, n=1500, sigma=0.0005, cx=0.05, cy=-0.03, inset=0.0015, dims=(0.075, 0.025)):
    """Points on the top face of a block (edge pixels lost: `inset`), depth noise `sigma` in x, y and z."""
    u = rng.uniform(-dims[0] / 2 + inset, dims[0] / 2 - inset, n)
    v = rng.uniform(-dims[1] / 2 + inset, dims[1] / 2 - inset, n)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.c_[cx + c * u - s * v + rng.normal(0, sigma, n), cy + s * u + c * v + rng.normal(0, sigma, n),
                 0.015 + rng.normal(0, sigma, n)]


# ------------------------------------------------------------------------------------------------------------- P1
def p1_folding(n):
    rng = np.random.default_rng(1)
    bad = {"fold_range": 0, "fold_congruent": 0, "diff_vs_score": 0, "diff_180_invariant": 0, "square_90": 0}
    for _ in range(n):
        y, ref = rng.uniform(-20, 20), rng.uniform(-4, 4)
        f = fold_yaw_rad(y, ref, False)
        if not (ref - math.pi / 2 - 1e-9 <= f < ref + math.pi / 2 + 1e-9):
            bad["fold_range"] += 1
        if abs(math.sin(f - y)) > 1e-9:                           # same line (mod pi)
            bad["fold_congruent"] += 1
        a, b = rng.uniform(-10, 10), rng.uniform(-10, 10)
        if abs(math.degrees(symmetry_yaw_diff_rad(a, b, False)) - yaw_err(a, b)) > 1e-6:
            bad["diff_vs_score"] += 1
        if abs(symmetry_yaw_diff_rad(a, b + math.pi, False) - symmetry_yaw_diff_rad(a, b, False)) > 1e-9:
            bad["diff_180_invariant"] += 1
        if symmetry_yaw_diff_rad(a, a + math.pi / 2, True) > 1e-9:
            bad["square_90"] += 1
    report("P1", "yaw folding / symmetry helpers", trials=n, violations=bad)


# ------------------------------------------------------------------------------------------------------------- P2
def p2_row_snap(n):
    rng = np.random.default_rng(2)
    table = {}
    for off in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 30):
        errs, snapped, dims = [], 0, []
        for t in range(n):
            y = math.radians(off) * (1 if t % 2 else -1) + (math.pi if t % 4 > 1 else 0.0)
            f, _ = fit_cuboid_top(block_top_points(y, rng), BLOCK)
            if f is None:
                continue
            errs.append(abs((math.degrees(f.yaw_rad - y) + 90) % 180 - 90))
            snapped += abs((math.degrees(f.yaw_rad) + 90) % 180 - 90) < 1e-6
            dims.append(f.dims_mm)
        d = np.asarray(dims)
        table[f"{off}deg"] = {"yaw_err_deg": pct(errs, (50, 95)), "snapped_to_row": f"{snapped}/{len(errs)}",
                              "dims_mm_median": [round(float(v), 1) for v in np.median(d, axis=0)]}
    report("P2", "fit_cuboid_top yaw vs offset from the row axis (row_yaw = 0, ideal 1500-pt top, 0.5 mm noise)",
           trials_per_offset=n, nominal_dims_mm=[75.0, 25.0], table=table,
           cause="spans are 4-96th percentiles (+3 mm edge_loss): about 92 % of the true extent, so the true yaw "
                 "reads 'too small' and a candidate turned a few degrees, whose minor span is inflated by the "
                 "corners, has the lower size_err. The row candidate wins up to ~8 deg off-row")


# ------------------------------------------------------------------------------------------------------------- P3
def p3_half_turn(n):
    rng = np.random.default_rng(3)
    dyaw, dxy = [], []
    for _ in range(n):
        y = rng.uniform(-math.pi, math.pi)
        pts = block_top_points(y, rng)
        c = pts[:, :2].mean(axis=0)
        rot = pts.copy()
        rot[:, :2] = 2 * c - pts[:, :2]                     # same cloud turned 180 deg about its centre
        f1, _ = fit_cuboid_top(pts, BLOCK)
        f2, _ = fit_cuboid_top(rot, BLOCK)
        if f1 is None or f2 is None:
            continue
        dyaw.append(math.degrees(symmetry_yaw_diff_rad(f1.yaw_rad, f2.yaw_rad, False)))
        dxy.append(1000 * math.hypot(f1.xy_m[0] - f2.xy_m[0], f1.xy_m[1] - f2.xy_m[1]))
    report("P3", "fit_cuboid_top invariance to a 180-deg turn of the block", trials=n,
           yaw_diff_deg=pct(dyaw), centre_diff_mm=pct(dxy))


# ------------------------------------------------------------------------------------------------------------- P4
W, H = 640, 480
K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1.0]])
CAM = CameraModel("tripod", W, H, K, np.zeros(5), "tripod_color_optical_frame", 0.001)


def look_at(eye, target=(0.0, 0.0, 0.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    return T


def render_table(T_true):
    rays = CAM.rays_f32.reshape(-1, 3).astype(np.float64)
    R, t = T_true[:3, :3], T_true[:3, 3]
    dirs = rays @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -t[2] / dirs[:, 2]
    ok = (s > 0) & (np.abs(t[0] + s * dirs[:, 0]) < 0.40) & (np.abs(t[1] + s * dirs[:, 1]) < 0.40)
    depth = np.zeros(len(rays))
    depth[ok] = s[ok]
    return np.round(depth * 1000).astype(np.uint16).reshape(H, W)


def p4_plane_check(n):
    """The camera physically moves by a random rigid motion; the calibration still says the old pose."""
    rng = np.random.default_rng(4)
    chk = TablePlaneCheck()
    T_cal = look_at((0.05, -0.40, 0.55))
    probe = np.array([[0.15, 0.15, 0.0], [-0.15, 0.15, 0.0], [0.15, -0.15, 0.0], [-0.15, -0.15, 0.0],
                      [0.0, 0.0, 0.0]])
    rows = {"caught": 0, "suspect": 0, "ok": 0, "unverified": 0}
    missed_err, caught_err = [], []
    for _ in range(n):
        # moves like a bumped tripod: up to ~4 deg, ~20 mm, about the camera
        dR = Rotation.from_rotvec(rng.normal(0, math.radians(1.5), 3)).as_matrix()
        dT = np.eye(4)
        dT[:3, :3], dT[:3, 3] = dR, rng.normal(0, 0.010, 3)
        T_true = T_cal @ dT
        res = chk.check(render_table(T_true), CAM.rays_f32, 0.001, T_cal)
        # block error: where the twin puts a table point seen by this camera (true -> camera -> wrong calibration)
        P = np.c_[probe, np.ones(len(probe))]
        err = float(np.max(np.linalg.norm(((T_cal @ np.linalg.inv(T_true)) @ P.T).T[:, :3] - probe, axis=1)) * 1000)
        key = "caught" if res.status == "mismatch" else res.status
        rows[key] += 1
        (caught_err if key == "caught" else missed_err).append(err)
    worst_missed = float(max(missed_err)) if missed_err else 0.0
    report("P4", "TablePlaneCheck vs random camera bumps (1.5 deg / 10 mm sigma per axis)", trials=n,
           outcomes=rows, missed_moves_max_point_error_mm=pct(missed_err), worst_missed_mm=round(worst_missed, 1),
           caught_moves_point_error_mm=pct(caught_err),
           share_of_missed_with_error_over_10mm=f"{sum(e > 10 for e in missed_err)}/{len(missed_err)}",
           note="error = largest displacement of a table point within +-0.15 m of the board centre. In-plane "
                "slides and pans keep the plane: only the session-start board check (check_calibration_drift.py) "
                "sees them")


# ------------------------------------------------------------------------------------------------------------- P5
def render_board(T_cam_board, k, w=640, h=480, pitch=0.020, noise=0.0, rng=None):
    """8x6 inner corners (9x7 squares) in the register_board UNIT_GRID frame: x = +cols, y = -rows, origin centre."""
    sq = 40
    img = np.full((7 * sq + 2 * sq, 9 * sq + 2 * sq), 235, np.uint8)
    for r in range(7):
        for c in range(9):
            if (r + c) % 2 == 0:
                img[sq + r * sq: sq + (r + 1) * sq, sq + c * sq: sq + (c + 1) * sq] = 25
    # board-image pixel (u, v) -> board metres: x = (u - centre_u) / sq * pitch, y = -(v - centre_v) / sq * pitch
    cu, cv_ = img.shape[1] / 2.0, img.shape[0] / 2.0
    src = np.array([[0, 0], [img.shape[1], 0], [img.shape[1], img.shape[0]], [0, img.shape[0]]], np.float64)
    obj = np.c_[(src[:, 0] - cu) / sq * pitch, -(src[:, 1] - cv_) / sq * pitch, np.zeros(4)]
    rv, _ = cv2.Rodrigues(T_cam_board[:3, :3])
    dst = cv2.projectPoints(obj, rv, T_cam_board[:3, 3], k, np.zeros(5))[0].reshape(4, 2)
    Hm = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    gray = cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_AREA, borderValue=200)
    if noise > 0:
        gray = np.clip(gray + rng.normal(0, noise, gray.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def random_board_view(rng):
    eye = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.45, -0.25), rng.uniform(0.40, 0.60)])
    T_board_cam = look_at(eye, (rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.0))
    # roll the camera about its axis so the board is seen at any in-image angle
    roll = np.eye(4)
    roll[:3, :3] = Rotation.from_euler("z", rng.uniform(-180, 180), degrees=True).as_matrix()
    return T_board_cam @ roll


def p5_board(n):
    with ros_stubs.stubbed():
        from scripts.register_board import fit_board_camera_single_frame
    rng = np.random.default_rng(5)
    k = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1.0]])
    depth = np.full((480, 640), 500, np.uint16)
    table = {}
    for seed_err_deg in (0, 30, 60, 85, 95, 120):
        right, wrong, failed, t_err, r_err = 0, 0, 0, [], []
        for _ in range(n):
            T_bc = random_board_view(rng)
            img = render_board(np.linalg.inv(T_bc), k, noise=2.0, rng=rng)
            # seed = the previous calibration of a camera that has since turned seed_err_deg about the board normal
            turn = np.eye(4)
            turn[:3, :3] = Rotation.from_euler("z", seed_err_deg * rng.choice([-1, 1]), degrees=True).as_matrix()
            seed = turn @ T_bc
            try:
                _, T_fit = fit_board_camera_single_frame(img, depth, k, np.zeros(5), seed_board_from_optical=seed)
            except Exception:                                  # noqa: BLE001
                failed += 1
                continue
            T_fit = np.asarray(T_fit)
            dr = math.degrees(Rotation.from_matrix(T_fit[:3, :3].T @ T_bc[:3, :3]).magnitude())
            if dr > 90:
                wrong += 1
            else:
                right += 1
                t_err.append(np.linalg.norm(T_fit[:3, 3] - T_bc[:3, 3]) * 1000)
                r_err.append(dr)
        table[f"seed_off_by_{seed_err_deg}deg"] = {"correct_order": right, "flipped_180": wrong,
                                                   "no_board": failed, "cam_pos_err_mm": pct(t_err, (50, 95)),
                                                   "cam_rot_err_deg": pct(r_err, (50, 95))}
    report("P5", "register_board corner order with a stale seed (camera turned about the board normal since)",
           trials_each=n, table=table,
           note="the 8x6 board is 180-deg symmetric; the seed picks the order. A camera turned > 90 deg about the "
                "board normal since the reference was saved gets a table frame turned 180 deg. register_board now "
                "reports seed_rotation_deg and fails the smoke gate above 45 deg (this audit)")


# ------------------------------------------------------------------------------------------------------------- P6
def p6_gpu_yaw(n):
    from wp3_live.gpu_object_detector import GPUObjectDetector
    det = GPUObjectDetector(use_gpu=False)
    rng = np.random.default_rng(6)
    diffs, missing = [], 0
    for _ in range(n):
        y = rng.uniform(-math.pi, math.pi)
        pts = block_top_points(y, rng, cx=rng.uniform(-0.1, 0.1), cy=rng.uniform(-0.1, 0.1))
        out = det.detect_from_points_and_views(pts, np.full((len(pts), 3), (200, 160, 110), np.uint8))
        ds = out.get("detections") or []
        if not ds:
            missing += 1
            continue
        d = ds[0]
        gy = d["yaw_rad"] if isinstance(d, dict) else d.yaw_rad
        diffs.append(math.degrees(symmetry_yaw_diff_rad(gy, y, False)))
    report("P6", "GPU geometry detector yaw (cv2.minAreaRect, long axis) vs truth", trials=n,
           yaw_err_deg=pct(diffs), no_detection=missing)


EXPERIMENTS = {
    "P1": lambda q: p1_folding(20000 if q else 200000),
    "P2": lambda q: p2_row_snap(60 if q else 300),
    "P3": lambda q: p3_half_turn(200 if q else 1000),
    "P4": lambda q: p4_plane_check(150 if q else 1000),
    "P5": lambda q: p5_board(15 if q else 60),
    "P6": lambda q: p6_gpu_yaw(100 if q else 500),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", choices=sorted(EXPERIMENTS))
    ap.add_argument("--json")
    a = ap.parse_args()
    t0 = time.time()
    for k in (a.only or EXPERIMENTS):
        t1 = time.time()
        EXPERIMENTS[k](a.quick)
        print(f"    ({time.time() - t1:.1f} s)")
    if a.json:
        Path(a.json).write_text(json.dumps(RESULTS, indent=1, default=str), encoding="utf-8")
    print(f"\ntotal {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
