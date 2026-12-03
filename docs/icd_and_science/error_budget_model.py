#!/usr/bin/env python3
"""First-principles error budget for the WP3 perception -> twin -> controller chain.

Every constant below is either (a) copied from the code at engr7001-perception @ 308f663 /
engr7001-digital-twin @ 739d23a, with its file:line, or (b) a sensor/physics parameter, marked
ASSUMPTION, with the value used and a sensitivity range. Nothing here is fitted to the 2 Dec data.

Models (each is a pure function, unit-tested in test_error_budget_model.py):

  1. Stereo depth noise          sigma_z(z) = z^2 * s / (f * B)                    [D400 stereo geometry]
  2. Oblique height noise        sigma_h(R, theta) = sigma_z(R) * cos(theta)^(1-p)  [grazing degradation]
  3. Oblique plane bias          eps(theta) = atan(c * R * sin(2 theta)),  c = dd / (f B)
                                 dz_bias(rho) = rho * tan(eps_total)             vs the 7.5 mm free-space test
  4. Wrist FK lever arm          dp = J_cam(q) * dq  (xArm6 DH)  and the fixed-board-wrist shift (2 Dec)
  5. Board-plane projection      dxy = dz_board * tan(theta)   (ray / wrong-height plane intersection)
  6. Yaw from edge quantisation  sigma_yaw = sigma_e * sqrt(12 / n) / L

Run:  python3 error_budget_model.py [--out DIR]   ->  DIR/figures/*.svg|pdf and DIR/error_budget_results.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------------------------------------- constants
# Code-derived (cited) --------------------------------------------------------------------------------------
BLOCK_LENGTH_M = 0.0750          # versions/v3/wp3_live/config.py:16
BLOCK_WIDTH_M = 0.0250           # versions/v3/wp3_live/config.py:17
BLOCK_HEIGHT_M = 0.0150          # versions/v3/wp3_live/config.py:18
CELL_M = 0.0020                  # versions/v3/wp3_live/config.py:60 (heightmap cell)
ROI_HALF_M = 0.16                # versions/v3/wp3_live/config.py:121-122 (roi_xyz_min/max x,y = +-0.16 m)
FREE_EDGE_MARGIN_M = 0.004       # versions/v3/wp3_live/free_space.py:23
FREE_MIN_FREE_FRAC = 0.90        # versions/v3/wp3_live/free_space.py:25
# free_space.py:50 -> a cell is "free" if h < z_top - 0.5 * height  => 7.5 mm for 15 mm blocks
FREE_THRESHOLD_M = 0.5 * BLOCK_HEIGHT_M
CAL_WARN_DEG = 2.5               # versions/v3/wp3_live/calib_check.py:87
CAL_MAX_DEG = 6.0                # versions/v3/wp3_live/calib_check.py:86
CAL_WARN_OFFSET_MM = 6.0         # versions/v3/wp3_live/calib_check.py:89
CAL_MAX_OFFSET_MM = 15.0         # versions/v3/wp3_live/calib_check.py:88
# Measured tilt of the tripod depth plane vs its board calibration on the 12 Nov bag, 4.6-4.9 deg
# (calib_check.py:80-81), and 26 Nov board-normal error -0.6 .. +9.2 mm across the board (calib_check.py:81-82).
MEASURED_TRIPOD_TILT_DEG = (4.6, 4.9)
MEASURED_BOARD_NORMAL_ERR_MM = (-0.6, 9.2)
GRAZING_COS_MIN = 0.25           # versions/v3/wp3_live/gpu_env_stitcher.py:395 (cos_view > 0.25 -> theta < 75.5 deg)
GRAZING_WEIGHT_POWER = 1.5       # versions/v3/wp3_live/gpu_env_stitcher.py:393 (confidence ~ cos(theta)^1.5)
ROBOT_TF_MAX_AGE_S = 0.050       # versions/v3/ros2_ws/.../live_node.py:130
DWELL_MAX_JOINT_SPEED = 0.010    # versions/v3/wp3_live/dwell_gate.py:30 (wrist view used only below this)
TCP_OFFSET_M = 0.242             # versions/v3/wp3_live/config.py:143
# engr7001-digital-twin ros/xarm_kin.py:7-14 (standard DH: theta_offset, d, a, alpha)
XARM6_DH = (
    (0.0, 0.267, 0.0, -math.pi / 2),
    (-1.3849, 0.0, 0.2894888, 0.0),
    (1.3849, 0.0, 0.0775, -math.pi / 2),
    (0.0, 0.3425, 0.0, math.pi / 2),
    (0.0, 0.0, 0.076, -math.pi / 2),
    (0.0, 0.097, 0.0, 0.0),
)
HOME_Q = (-0.0086, -0.9809, -0.9284, 0.0141, 1.9111, -0.0140)   # engr7001-digital-twin ros/build_scene.py:32
# Third camera pose in jenga_table, 26 Nov lab fit: engr7001-digital-twin ros/fixtures/third_cam_lab_20261126.json
# -> range to table origin 0.809 m, incidence 40.6 deg (computed in test_error_budget_model.py).
THIRD_RANGE_M = 0.809
THIRD_INCIDENCE_DEG = 40.6

# Requirements (versions/v3/docs/INTERFACE_SPEC_V1.md:69-70, section 5 rule 3) ---------------------------------
REQ_XY_M = 0.003
REQ_Z_M = 0.002
REQ_YAW_DEG = 2.0


@dataclass(frozen=True)
class StereoParams:
    """D435/D435i depth module. ASSUMPTION values: Intel D400 datasheet nominals, to be replaced by CameraInfo."""

    baseline_m: float = 0.050        # ASSUMPTION: D435 stereo baseline 50 mm
    hfov_deg: float = 87.0           # ASSUMPTION: D435 depth HFOV 87 deg (+-3)
    width_px: int = 1280             # versions/v3/scripts/start_camera.sh:19 depth_profile 1280x720x15
    subpixel_px: float = 0.08        # ASSUMPTION: RMS subpixel disparity error, textured target (range 0.05-0.15)
    corr_window_px: int = 7          # ASSUMPTION: effective spatial correlation of the depth map (census window)

    @property
    def focal_px(self) -> float:
        return focal_px(self.width_px, self.hfov_deg)


def focal_px(width_px: int, hfov_deg: float) -> float:
    """Pinhole focal length in pixels from image width and horizontal field of view."""
    return 0.5 * width_px / math.tan(math.radians(hfov_deg) / 2.0)


# ------------------------------------------------------------------------------------------------- model 1
def sigma_z(z_m, p: StereoParams = StereoParams()):
    """Per-pixel RMS depth error of a rectified stereo pair: dz = z^2 / (f B) * dd."""
    z = np.asarray(z_m, dtype=float)
    return z * z * p.subpixel_px / (p.focal_px * p.baseline_m)


def n_independent(area_m2: float, z_m, p: StereoParams = StereoParams()):
    """Independent depth samples on a patch of `area_m2` seen fronto-parallel at z (pixels / window^2)."""
    z = np.asarray(z_m, dtype=float)
    px_side_m = z / p.focal_px
    n_px = area_m2 / (px_side_m * px_side_m)
    return np.maximum(1.0, n_px / float(p.corr_window_px ** 2))


def sigma_patch(z_m, area_m2: float = BLOCK_LENGTH_M * BLOCK_WIDTH_M, p: StereoParams = StereoParams()):
    """RMS error of a patch-mean height (block top face) = sigma_z / sqrt(N_independent)."""
    return sigma_z(z_m, p) / np.sqrt(n_independent(area_m2, z_m, p))


# ------------------------------------------------------------------------------------------------- model 2
def sigma_height_oblique(range_m, theta_deg, p: StereoParams = StereoParams(), power: float = GRAZING_WEIGHT_POWER):
    """Per-cell height noise at incidence theta (angle between ray and table normal).

    Range error projects onto the normal with cos(theta); matching degrades as the projected texture foreshortens,
    modelled as dd(theta) = dd0 / cos(theta)^power, the same law the stitcher uses for its confidence weight
    (gpu_env_stitcher.py:393). Net: sigma_h = sigma_z(R) * cos(theta)^(1 - power). ASSUMPTION: power = 1.5.
    """
    c = np.cos(np.radians(np.asarray(theta_deg, dtype=float)))
    return sigma_z(range_m, p) * np.power(np.maximum(c, 1e-6), 1.0 - power)


# ------------------------------------------------------------------------------------------------- model 3
def disparity_offset_depth_bias(z_m, dd_px: float, p: StereoParams = StereoParams()):
    """First-order depth bias of a constant disparity offset dd (what RealSense on-chip self-calibration trims)."""
    z = np.asarray(z_m, dtype=float)
    return z * z * dd_px / (p.focal_px * p.baseline_m)


def induced_plane_tilt_deg(range_m, theta_deg, dd_px: float, p: StereoParams = StereoParams()):
    """Apparent tilt of a flat table seen at incidence theta with a disparity offset dd.

    Depth bias b(z) = c z^2 (c = dd / (f B)). Moving s along the table in the incidence plane changes depth by
    s sin(theta); the normal component of the bias is b cos(theta). So d(b_n)/ds = 2 c z sin(theta) cos(theta)
    = c z sin(2 theta): zero head-on, maximum at 45 deg.
    """
    c = dd_px / (p.focal_px * p.baseline_m)
    th = np.radians(np.asarray(theta_deg, dtype=float))
    return np.degrees(np.arctan(c * np.asarray(range_m, dtype=float) * np.sin(2.0 * th)))


def dd_needed_for_tilt(range_m: float, theta_deg: float, tilt_deg: float, p: StereoParams = StereoParams()) -> float:
    """Disparity offset (px) that would by itself explain an observed plane tilt (inverse of the function above)."""
    s2 = math.sin(2.0 * math.radians(theta_deg))
    if s2 <= 0:
        return math.inf
    return math.tan(math.radians(tilt_deg)) * p.focal_px * p.baseline_m / (range_m * s2)


def tilt_height_bias(rho_m, tilt_deg):
    """Height error at distance rho from the plane-check pivot (the workspace reference point)."""
    return np.asarray(rho_m, dtype=float) * np.tan(np.radians(np.asarray(tilt_deg, dtype=float)))


def critical_radius_for_false_free(tilt_deg: float, sigma_cell_m: float = 0.0, k_sigma: float = 0.0,
                                   threshold_m: float = FREE_THRESHOLD_M) -> float:
    """Distance from the pivot beyond which a PRESENT block's footprint reads 'free' in a biased view.

    A present block reads free when bias + k * sigma > 0.5 h (free_space.py:50), i.e. rho > (0.5 h - k sigma) / tan.
    """
    t = math.tan(math.radians(tilt_deg))
    margin = threshold_m - k_sigma * sigma_cell_m
    if t <= 0:
        return math.inf
    return max(0.0, margin / t)


def false_free_probability_per_cell(bias_m: float, sigma_m: float, threshold_m: float = FREE_THRESHOLD_M) -> float:
    """P(cell reads below z_top - 0.5 h) for a present block, Gaussian cell noise around a downward bias."""
    if sigma_m <= 0:
        return 1.0 if bias_m > threshold_m else 0.0
    return 0.5 * math.erfc((threshold_m - bias_m) / (sigma_m * math.sqrt(2.0)))


# ------------------------------------------------------------------------------------------------- model 4
def _dh(theta, d, a, al):
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(al), math.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def fk_eef(q) -> np.ndarray:
    """world (= link_base) -> link_eef, 4x4, xArm6 standard DH (twin ros/xarm_kin.py:7-31)."""
    M = np.eye(4)
    for (off, d, a, al), qi in zip(XARM6_DH, q):
        M = M @ _dh(qi + off, d, a, al)
    return M


@dataclass(frozen=True)
class WristMount:
    """link_eef -> wrist camera optical frame. ASSUMPTION: camera 70 mm off the flange axis, 30 mm down,
    optical axis parallel to the tool z axis (the lab mount is measured by wrist_mount_tf.py, not here)."""

    offset_m: tuple[float, float, float] = (0.070, 0.0, 0.030)
    view_range_m: float = 0.45       # ASSUMPTION: wrist camera to table top at Home (eef z 0.559 m above world)

    def T(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, 3] = self.offset_m
        return M


def wrist_observed_point(q, mount: WristMount = WristMount()) -> np.ndarray:
    """World position of the point the wrist camera sees on its optical axis at view_range_m."""
    T = fk_eef(q) @ mount.T()
    return (T @ np.array([0.0, 0.0, mount.view_range_m, 1.0]))[:3]


def wrist_point_jacobian(q, mount: WristMount = WristMount(), h: float = 1e-6) -> np.ndarray:
    """d(observed point)/dq, 3x6, metres per radian (central differences)."""
    q = np.asarray(q, dtype=float)
    J = np.zeros((3, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = h
        J[:, i] = (wrist_observed_point(q + e, mount) - wrist_observed_point(q - e, mount)) / (2 * h)
    return J


def lever_arm_mm_per_mrad(q=HOME_Q, mount: WristMount = WristMount()) -> list[float]:
    """|column i of J| in mm per mrad: how far the observed point moves per mrad of joint-i error or skew."""
    J = wrist_point_jacobian(q, mount)
    return [float(np.linalg.norm(J[:, i])) for i in range(6)]


def mount_rotation_error_m(rot_err_deg, range_m: float = WristMount().view_range_m):
    """Observed-point error from a camera-mount rotation error: R * tan(d phi)."""
    return range_m * np.tan(np.radians(np.asarray(rot_err_deg, dtype=float)))


def timing_skew_error_m(joint_speed_rad_s: float, skew_s: float = ROBOT_TF_MAX_AGE_S, q=HOME_Q,
                        mount: WristMount = WristMount()) -> float:
    """Worst-case observed-point error when all joints move at `joint_speed` and TF is `skew_s` old."""
    J = wrist_point_jacobian(q, mount)
    return float(np.sum(np.linalg.norm(J, axis=0)) * joint_speed_rad_s * skew_s)


def fixed_board_wrist_shift_m(q, q_ref=HOME_Q, mount: WristMount = WristMount()) -> float:
    """2 Dec failure mode: the wrist camera published as FIXED on the board (calibrated at q_ref) while the arm is
    at q. Every wrist point lands displaced by the difference between the true and the frozen camera pose."""
    p_true = wrist_observed_point(q, mount)
    T_frozen = fk_eef(q_ref) @ mount.T()
    T_true = fk_eef(q) @ mount.T()
    # A point seen at camera coordinates c: true world = T_true c; published world = T_frozen c.
    c = np.linalg.inv(T_true) @ np.append(p_true, 1.0)
    return float(np.linalg.norm((T_frozen @ c)[:3] - p_true))


# ------------------------------------------------------------------------------------------------- model 5
def board_plane_projection_xy(dz_board_m, theta_deg):
    """XY error of intersecting a camera ray with a table plane that is dz_board too high/low: dz * tan(theta)."""
    return np.abs(np.asarray(dz_board_m, dtype=float)) * np.tan(np.radians(np.asarray(theta_deg, dtype=float)))


# ------------------------------------------------------------------------------------------------- model 6
def sigma_yaw_deg(edge_len_m: float = BLOCK_LENGTH_M, cell_m: float = CELL_M, extra_sigma_m: float = 0.0) -> float:
    """Yaw RMS from a least-squares line through n = L / cell edge samples with lateral sigma_e.

    sigma_e = cell / sqrt(12) (quantisation) RSS extra noise; slope variance of n equally spaced points = 12 s^2 / (n L^2).
    """
    n = max(2, int(round(edge_len_m / cell_m)))
    sig_e = math.sqrt((cell_m / math.sqrt(12.0)) ** 2 + extra_sigma_m ** 2)
    return math.degrees(sig_e * math.sqrt(12.0 / n) / edge_len_m)


# ------------------------------------------------------------------------------------------------- budget
@dataclass
class ViewCase:
    name: str
    range_m: float
    theta_deg: float


VIEWS = (
    ViewCase("wrist_at_home", WristMount().view_range_m, 0.0),
    ViewCase("third_26nov", THIRD_RANGE_M, THIRD_INCIDENCE_DEG),
)


@dataclass
class BudgetLine:
    item: str
    value_mm: float
    source: str


@dataclass
class Budget:
    view: str
    z_lines: list[BudgetLine] = field(default_factory=list)
    xy_lines: list[BudgetLine] = field(default_factory=list)

    @staticmethod
    def rss(lines):
        return float(math.sqrt(sum(l.value_mm ** 2 for l in lines)))


def build_budget(v: ViewCase, p: StereoParams = StereoParams(), dd_px: float = 0.1, dz_board_m: float = 0.0,
                 rho_m: float = 0.10, joint_speed_rad_s: float = DWELL_MAX_JOINT_SPEED) -> Budget:
    """1-sigma budget lines for one view. Biases enter at their full value (worst sign), noise at 1 sigma."""
    b = Budget(v.name)
    sp = float(sigma_patch(v.range_m, p=p) * np.cos(np.radians(v.theta_deg)) ** (1 - GRAZING_WEIGHT_POWER))
    tilt = float(induced_plane_tilt_deg(v.range_m, v.theta_deg, dd_px, p))
    b.z_lines += [
        BudgetLine("top-face patch noise", sp * 1e3, "model 1+2"),
        BudgetLine(f"disparity offset {dd_px} px, offset at pivot",
                   float(disparity_offset_depth_bias(v.range_m, dd_px, p) * math.cos(math.radians(v.theta_deg))) * 1e3,
                   "model 3"),
        BudgetLine(f"induced tilt {tilt:.2f} deg at rho {rho_m*1e3:.0f} mm", float(tilt_height_bias(rho_m, tilt)) * 1e3,
                   "model 3"),
        BudgetLine("uncompensated board thickness", abs(dz_board_m) * 1e3, "model 5"),
    ]
    b.xy_lines += [
        BudgetLine("heightmap cell quantisation (cell/sqrt12)", CELL_M / math.sqrt(12) * 1e3, "config.py:60"),
        BudgetLine("board-plane ray projection", float(board_plane_projection_xy(dz_board_m, v.theta_deg)) * 1e3,
                   "model 5"),
    ]
    if v.name.startswith("wrist"):
        b.xy_lines.append(BudgetLine(f"TF skew {ROBOT_TF_MAX_AGE_S*1e3:.0f} ms at {joint_speed_rad_s} rad/s all joints",
                                     timing_skew_error_m(joint_speed_rad_s) * 1e3, "model 4, live_node.py:130"))
        b.xy_lines.append(BudgetLine("wrist mount rotation 0.2 deg", float(mount_rotation_error_m(0.2)) * 1e3, "model 4"))
    return b


def results(p: StereoParams = StereoParams()) -> dict:
    out: dict = {"params": asdict(p) | {"focal_px": p.focal_px},
                 "free_threshold_mm": FREE_THRESHOLD_M * 1e3,
                 "requirements_mm_deg": {"xy_mm": REQ_XY_M * 1e3, "z_mm": REQ_Z_M * 1e3, "yaw_deg": REQ_YAW_DEG}}
    zs = [0.30, 0.45, 0.60, 0.809, 1.00]
    out["sigma_z_mm"] = {f"{z:.3f}": round(float(sigma_z(z, p)) * 1e3, 3) for z in zs}
    out["sigma_patch_mm"] = {f"{z:.3f}": round(float(sigma_patch(z, p=p)) * 1e3, 4) for z in zs}
    out["third_view"] = {
        "range_m": THIRD_RANGE_M, "incidence_deg": THIRD_INCIDENCE_DEG,
        "sigma_cell_mm": round(float(sigma_height_oblique(THIRD_RANGE_M, THIRD_INCIDENCE_DEG, p)) * 1e3, 3),
        "tilt_deg_for_dd": {str(dd): round(float(induced_plane_tilt_deg(THIRD_RANGE_M, THIRD_INCIDENCE_DEG, dd, p)), 3)
                            for dd in (0.1, 0.25, 0.5)},
        "dd_px_needed_for_measured_4p75deg": round(dd_needed_for_tilt(THIRD_RANGE_M, 45.0, 4.75, p), 2),
    }
    out["free_space"] = {
        "critical_radius_mm_at_tilt_deg": {str(t): round(critical_radius_for_false_free(t) * 1e3, 1)
                                           for t in (CAL_WARN_DEG, 4.6, 4.9, CAL_MAX_DEG)},
        "roi_corner_radius_mm": round(math.hypot(ROI_HALF_M, ROI_HALF_M) * 1e3, 1),
        "bias_at_roi_edge_mm_for_measured_tilt": [round(float(tilt_height_bias(ROI_HALF_M, t)) * 1e3, 1)
                                                  for t in MEASURED_TRIPOD_TILT_DEG],
        "measured_board_normal_error_mm_26nov": list(MEASURED_BOARD_NORMAL_ERR_MM),
        "p_false_free_cell_at_9p2mm_bias": round(false_free_probability_per_cell(
            MEASURED_BOARD_NORMAL_ERR_MM[1] * 1e-3, float(sigma_height_oblique(THIRD_RANGE_M, THIRD_INCIDENCE_DEG, p))), 4),
    }
    lev = lever_arm_mm_per_mrad()
    out["wrist_fk"] = {
        "eef_at_home_m": [round(float(x), 4) for x in fk_eef(HOME_Q)[:3, 3]],
        "lever_mm_per_mrad_per_joint": [round(x, 3) for x in lev],
        "mount_rot_0p2deg_mm": round(float(mount_rotation_error_m(0.2)) * 1e3, 3),
        "tf_skew_50ms_at_dwell_limit_0p010rad_s_mm": round(timing_skew_error_m(DWELL_MAX_JOINT_SPEED) * 1e3, 3),
        "tf_skew_50ms_at_0p05rad_s_mm": round(timing_skew_error_m(0.05) * 1e3, 3),
        "fixed_board_shift_mm_for_dq1_deg": {str(d): round(fixed_board_wrist_shift_m(
            np.add(HOME_Q, [math.radians(d), 0, 0, 0, 0, 0])) * 1e3, 1) for d in (1, 5, 10, 15)},
        "dq1_deg_for_70mm_shift": round(_solve_dq1_for_shift(0.070), 2),
    }
    out["board_projection_xy_mm"] = {
        f"dz{dz}mm": {v.name: round(float(board_plane_projection_xy(dz * 1e-3, v.theta_deg)) * 1e3, 2) for v in VIEWS}
        for dz in (1, 3, 6)}
    out["yaw_sigma_deg"] = {"quantisation_only": round(sigma_yaw_deg(), 3),
                            "plus_1mm_edge_noise": round(sigma_yaw_deg(extra_sigma_m=0.001), 3)}
    bud = {}
    for v in VIEWS:
        for dz in (0.0, 0.006):
            b = build_budget(v, p, dz_board_m=dz)
            bud[f"{v.name}_dzboard{dz*1e3:.0f}mm"] = {
                "z": [asdict(l) | {"value_mm": round(l.value_mm, 3)} for l in b.z_lines],
                "z_rss_mm": round(Budget.rss(b.z_lines), 3), "z_req_mm": REQ_Z_M * 1e3,
                "xy": [asdict(l) | {"value_mm": round(l.value_mm, 3)} for l in b.xy_lines],
                "xy_rss_mm": round(Budget.rss(b.xy_lines), 3), "xy_req_mm": REQ_XY_M * 1e3,
            }
    out["budget"] = bud
    return out


def _solve_dq1_for_shift(target_m: float) -> float:
    lo, hi = 0.0, 90.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = fixed_board_wrist_shift_m(np.add(HOME_Q, [math.radians(mid), 0, 0, 0, 0, 0]))
        lo, hi = (mid, hi) if s < target_m else (lo, mid)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------------------------------------- figures
# Reference palette slots 1-3 (light) from the dataviz skill; thresholds in neutral ink with direct labels.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def _hline(ax, y, label, x_text):
    ax.axhline(y, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(x_text, y, f" {label}", va="bottom", ha="left", color=INK2, fontsize=8)


def make_figures(out_dir: Path, p: StereoParams = StereoParams()) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"svg.fonttype": "none", "font.size": 9, "lines.linewidth": 2.0,
                                "svg.hashsalt": "wp3-error-budget", "pdf.compression": 6})
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig, stem):
        for ext in ("svg", "pdf"):
            path = out_dir / f"{stem}.{ext}"
            fig.savefig(path, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else
                        {"CreationDate": None, "ModDate": None})
            written.append(path)
        plt.close(fig)

    # 1. sigma_z(z)
    z = np.linspace(0.2, 1.1, 200)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for s, col in ((0.05, C3), (0.08, C1), (0.15, C2)):
        pp = StereoParams(subpixel_px=s)
        ax.plot(z, sigma_z(z, pp) * 1e3, color=col)
        ax.text(z[-1], sigma_z(z[-1], pp) * 1e3, f" per pixel, {s} px", color=INK2, fontsize=8, va="center")
    ax.plot(z, sigma_patch(z, p=p) * 1e3, color=C1, linestyle=(0, (1, 1.5)))
    ax.text(z[-1], sigma_patch(z[-1], p=p) * 1e3, " top-face mean, 0.08 px", color=INK2, fontsize=8, va="center")
    _hline(ax, REQ_Z_M * 1e3, "Z requirement 2 mm", 0.21)
    for zz, lab in ((0.45, "wrist"), (THIRD_RANGE_M, "third")):
        ax.axvline(zz, color="#bbbbbb", linewidth=0.8)
        ax.text(zz, ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] else 1, f" {lab}", color=INK2, fontsize=8, va="top")
    _style(ax, "range z (m)", "depth RMS error (mm)", "Stereo depth noise sigma_z(z) = z^2 s / (f B), D435, f = %.0f px"
           % p.focal_px)
    ax.set_xlim(0.2, 1.35)
    save(fig, "fig1_sigma_z")

    # 2. induced tilt and height bias vs incidence vs 7.5 mm
    th = np.linspace(0, 75, 200)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for dd, col in ((0.1, C3), (0.25, C1), (0.5, C2)):
        tilt = induced_plane_tilt_deg(THIRD_RANGE_M, th, dd, p)
        k = int(np.argmax(tilt))
        a1.plot(th, tilt, color=col)
        a1.text(th[k], tilt[k], f"dd = {dd} px", color=INK2, fontsize=8, ha="center", va="bottom")
        a2.plot(th, tilt_height_bias(ROI_HALF_M, tilt) * 1e3, color=col)
        a2.text(th[k], float(tilt_height_bias(ROI_HALF_M, tilt[k])) * 1e3, f"dd = {dd} px", color=INK2, fontsize=8,
                ha="center", va="bottom")
    a1.axhspan(*MEASURED_TRIPOD_TILT_DEG, color="#dddddd")
    a1.text(1, MEASURED_TRIPOD_TILT_DEG[1], " measured tripod tilt 12 Nov, 4.6-4.9 deg", color=INK2, fontsize=8,
            va="bottom")
    _hline(a1, CAL_WARN_DEG, "plane check 'suspect' 2.5 deg", 1)
    _style(a1, "incidence theta (deg)", "apparent table tilt (deg)", "a) Tilt from a disparity offset, R = 0.81 m")
    a1.set_xlim(0, 76)
    _hline(a2, FREE_THRESHOLD_M * 1e3, "free-space threshold 7.5 mm (0.5 h)", 1)
    for t in MEASURED_TRIPOD_TILT_DEG[:1]:
        a2.axhline(float(tilt_height_bias(ROI_HALF_M, t)) * 1e3, color=INK, linewidth=1.0, linestyle=(0, (1, 1.5)))
        a2.text(1, float(tilt_height_bias(ROI_HALF_M, t)) * 1e3, " measured 4.6 deg at ROI edge", color=INK,
                fontsize=8, va="bottom")
    a2.axhline(MEASURED_BOARD_NORMAL_ERR_MM[1], color=INK, linewidth=1.0, linestyle=(0, (1, 1.5)))
    a2.text(1, MEASURED_BOARD_NORMAL_ERR_MM[1], " measured 26 Nov board-normal error 9.2 mm", color=INK, fontsize=8,
            va="top")
    _style(a2, "incidence theta (deg)", "height bias at rho = 160 mm (mm)", "b) Bias at the ROI edge vs 7.5 mm")
    a2.set_xlim(0, 76)
    fig.tight_layout()
    save(fig, "fig2_oblique_plane_bias")

    # 3. wrist FK lever arm and fixed-board shift
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    lev = lever_arm_mm_per_mrad()
    a1.bar([f"J{i+1}" for i in range(6)], lev, color=C1, width=0.6)
    for i, v in enumerate(lev):
        a1.text(i, v, f"{v:.2f}", ha="center", va="bottom", color=INK2, fontsize=8)
    _style(a1, "joint", "observed-point shift (mm per mrad)", "a) Lever arm at Home, R = 0.45 m")
    dq = np.linspace(0, 20, 81)
    sh = [fixed_board_wrist_shift_m(np.add(HOME_Q, [math.radians(d), 0, 0, 0, 0, 0])) * 1e3 for d in dq]
    a2.plot(dq, sh, color=C2)
    _hline(a2, 70.0, "~7 cm seen on 2 Dec", 0.2)
    _hline(a2, REQ_XY_M * 1e3, "XY requirement 3 mm", 0.2)
    _style(a2, "J1 rotation away from Home (deg)", "wrist point error (mm)",
           "b) Wrist TF frozen at Home (pre-2e774b4)")
    fig.tight_layout()
    save(fig, "fig3_wrist_fk_lever_arm")

    # 4. board plane projection
    dz = np.linspace(0, 6, 61)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (lab, th_deg), col in ((("wrist, 10 deg", 10.0), C3), (("tripod, 30 deg (ASSUMED)", 30.0), C1),
                               (("third, 40.6 deg", THIRD_INCIDENCE_DEG), C2)):
        y = board_plane_projection_xy(dz * 1e-3, th_deg) * 1e3
        ax.plot(dz, y, color=col)
        ax.text(dz[-1], y[-1], f" {lab}", color=INK2, fontsize=8, va="center")
    _hline(ax, REQ_XY_M * 1e3, "XY requirement 3 mm", 0.05)
    _style(ax, "uncompensated board thickness dz_board (mm)", "XY error of ray-plane lifting (mm)",
           "Board-plane projection error dxy = dz_board tan(theta)")
    ax.set_xlim(0, 8.2)
    save(fig, "fig4_board_plane_projection")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    res = results()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "error_budget_results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    if not args.no_figures:
        for f in make_figures(args.out / "figures"):
            print(f)
    print(json.dumps({k: res[k] for k in ("third_view", "free_space", "wrist_fk")}, indent=1))


if __name__ == "__main__":
    main()
