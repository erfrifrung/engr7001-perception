"""Tests for error_budget_model.py: physics sanity, code-constant provenance, and reproducible outputs.

Run from the repository root:  python3 -m pytest -q docs/icd_and_science
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import error_budget_model as m  # noqa: E402

V3 = REPO / "versions" / "v3"


# The ICD and the model cite file:line against this commit (ICD_WP3_TWIN_CONTROL.md header). Later merges
# shift line numbers, so the line check runs on the pinned commit and the drift check on the working tree.
PINNED_SHA = "308f663ab3377d739ed68fb88faa2e47f7501e21"


def _line(path: Path, lineno: int) -> str:
    return path.read_text(encoding="utf-8").splitlines()[lineno - 1]


def _pinned_line(rel: str, lineno: int) -> str | None:
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{PINNED_SHA}:versions/v3/{rel}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return r.stdout.splitlines()[lineno - 1]


# ------------------------------------------------------------------------------------------- provenance
@pytest.mark.parametrize("rel, lineno, pattern", [
    ("wp3_live/config.py", 16, r"length_m: float = 0\.0750"),
    ("wp3_live/config.py", 17, r"width_m: float = 0\.0250"),
    ("wp3_live/config.py", 18, r"height_m: float = 0\.0150"),
    ("wp3_live/config.py", 60, r"cell_m: float = 0\.0020"),
    ("wp3_live/config.py", 143, r"tcp_offset_z_m: float = 0\.242"),
    ("wp3_live/free_space.py", 23, r"edge_margin_m: float = 0\.004"),
    ("wp3_live/free_space.py", 50, r"h < float\(z_top_m\) - 0\.5 \* float\(block\.height_m\)"),
    ("wp3_live/calib_check.py", 86, r"max_angle_deg: float = 6\.0"),
    ("wp3_live/calib_check.py", 87, r"warn_angle_deg: float = 2\.5"),
    ("wp3_live/calib_check.py", 81, r"4\.6-4\.9 deg"),
    ("wp3_live/calib_check.py", 82, r"\+9\.2 mm"),
    ("wp3_live/gpu_env_stitcher.py", 395, r"cos_view > 0\.25"),
    ("wp3_live/dwell_gate.py", 30, r"max_joint_speed_rad_s: float = 0\.010"),
    ("wp3_live/policies.py", 145, r"return side, None, \"side_only\""),
    ("ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py", 130, r"robot_tf_max_age_s\", 0\.050"),
])
def test_cited_constants_still_match_code(rel, lineno, pattern):
    """Every file:line the model and the ICD cite says what they claim at the pinned commit, and the
    constant still exists unchanged in the current code (guards against value drift, not line shifts)."""
    pinned = _pinned_line(rel, lineno)
    if pinned is None:
        pinned = _line(V3 / rel, lineno)  # no git history (e.g. exported tarball): fall back to the working tree
    assert re.search(pattern, pinned), f"{rel}:{lineno} @ {PINNED_SHA[:7]} does not match {pattern!r}"
    current = (V3 / rel).read_text(encoding="utf-8")
    assert re.search(pattern, current), f"{rel} no longer contains {pattern!r} (cited value changed)"


def test_free_threshold_is_half_block_height():
    assert m.FREE_THRESHOLD_M == pytest.approx(0.0075)


# ------------------------------------------------------------------------------------------- model 1
def test_focal_from_fov():
    assert m.focal_px(1280, 90.0) == pytest.approx(640.0)
    assert m.StereoParams().focal_px == pytest.approx(674.6, abs=0.5)


def test_sigma_z_scales_with_square_of_range():
    a, b = m.sigma_z(0.4), m.sigma_z(0.8)
    assert b / a == pytest.approx(4.0)
    # hand value: 0.5^2 * 0.08 / (674.6 * 0.05) = 0.593 mm
    assert float(m.sigma_z(0.5)) * 1e3 == pytest.approx(0.593, abs=0.002)


def test_patch_average_is_below_pixel_noise_and_monotone():
    z = np.array([0.3, 0.6, 0.9])
    sp, sz = m.sigma_patch(z), m.sigma_z(z)
    assert np.all(sp < sz)
    assert np.all(np.diff(sp) > 0)


def test_n_independent_never_below_one():
    assert float(m.n_independent(1e-8, 2.0)) == 1.0


# ------------------------------------------------------------------------------------------- model 2/3
def test_oblique_height_noise_equals_depth_noise_head_on_and_grows_with_angle():
    assert float(m.sigma_height_oblique(0.8, 0.0)) == pytest.approx(float(m.sigma_z(0.8)))
    s = m.sigma_height_oblique(0.8, np.array([0.0, 30.0, 60.0]))
    assert np.all(np.diff(s) > 0)


def test_induced_tilt_zero_head_on_and_peaks_at_45_deg():
    th = np.linspace(0, 89, 891)
    t = m.induced_plane_tilt_deg(0.8, th, 0.25)
    assert t[0] == pytest.approx(0.0, abs=1e-12)
    assert th[int(np.argmax(t))] == pytest.approx(45.0, abs=0.2)


def test_induced_tilt_matches_finite_difference_of_bias():
    """Check the closed form against a direct simulation of a biased plane."""
    p = m.StereoParams()
    R, theta, dd = 0.8, math.radians(40.0), 0.3
    c = dd / (p.focal_px * p.baseline_m)
    s = np.linspace(-0.05, 0.05, 101)                 # along the table, in the incidence plane
    z = R + s * math.sin(theta)                       # depth along the (central) ray
    normal_bias = c * z * z * math.cos(theta)
    slope = np.polyfit(s, normal_bias, 1)[0]
    assert math.degrees(math.atan(slope)) == pytest.approx(float(m.induced_plane_tilt_deg(R, 40.0, dd, p)), rel=1e-3)


def test_dd_inverse_round_trips():
    dd = m.dd_needed_for_tilt(0.8, 45.0, 0.5)
    assert float(m.induced_plane_tilt_deg(0.8, 45.0, dd)) == pytest.approx(0.5, rel=1e-9)


def test_measured_tripod_tilt_is_not_explained_by_plausible_disparity_offset():
    """Finding: 4.6-4.9 deg needs a ~3.5 px disparity offset; plausible offsets (<= 0.5 px) give < 0.7 deg."""
    assert m.dd_needed_for_tilt(m.THIRD_RANGE_M, 45.0, 4.75) > 3.0
    assert float(m.induced_plane_tilt_deg(m.THIRD_RANGE_M, 45.0, 0.5)) < 0.7


def test_critical_radius_for_false_free():
    # 7.5 mm / tan(4.6 deg) = 93.2 mm: inside the +-160 mm ROI
    assert m.critical_radius_for_false_free(4.6) * 1e3 == pytest.approx(93.2, abs=0.2)
    assert m.critical_radius_for_false_free(4.6) < m.ROI_HALF_M
    # at the 'suspect' threshold 2.5 deg the radius is just outside the ROI half-width
    assert m.critical_radius_for_false_free(m.CAL_WARN_DEG) > m.ROI_HALF_M
    assert m.critical_radius_for_false_free(0.0) == math.inf
    # noise eats margin
    assert m.critical_radius_for_false_free(4.6, 0.002, 3.0) < m.critical_radius_for_false_free(4.6)


def test_false_free_probability_limits():
    assert m.false_free_probability_per_cell(0.0, 0.001) < 1e-10
    assert m.false_free_probability_per_cell(0.0075, 0.001) == pytest.approx(0.5)
    assert m.false_free_probability_per_cell(0.02, 0.0) == 1.0


# ------------------------------------------------------------------------------------------- model 4
def test_fk_home_matches_twin_kinematics():
    """eef at Home from the copied DH equals the twin's xarm_kin.fk_tcp(HOME_Q, 0) (0.1665, 0.0002, 0.5594)."""
    p = m.fk_eef(m.HOME_Q)[:3, 3]
    assert p == pytest.approx([0.1665, 0.0002, 0.5594], abs=2e-4)
    R = m.fk_eef(m.HOME_Q)[:3, :3]
    assert R.T @ R == pytest.approx(np.eye(3), abs=1e-9)
    assert R[2, 2] == pytest.approx(-1.0, abs=1e-3)    # tool z points down at Home


def test_dh_table_matches_twin_repo_if_present():
    twin = REPO.parent / "engr7001-digital-twin" / "ros" / "xarm_kin.py"
    if not twin.exists():
        pytest.skip("engr7001-digital-twin not checked out next to this repo")
    txt = twin.read_text(encoding="utf-8")
    for row in m.XARM6_DH:
        for v in row[1:3]:
            if v:
                assert f"{v}" in txt


def test_lever_arm_j1_equals_horizontal_radius():
    """J1 rotates about world z: |dp/dq1| = horizontal distance of the observed point from the base axis."""
    p = m.wrist_observed_point(m.HOME_Q)
    assert m.lever_arm_mm_per_mrad()[0] == pytest.approx(math.hypot(p[0], p[1]), rel=1e-4)


def test_fixed_board_shift_zero_at_home_and_linear_for_small_j1():
    assert m.fixed_board_wrist_shift_m(m.HOME_Q) == pytest.approx(0.0, abs=1e-12)
    s1 = m.fixed_board_wrist_shift_m(np.add(m.HOME_Q, [math.radians(1), 0, 0, 0, 0, 0]))
    s2 = m.fixed_board_wrist_shift_m(np.add(m.HOME_Q, [math.radians(2), 0, 0, 0, 0, 0]))
    assert s2 / s1 == pytest.approx(2.0, rel=1e-3)


def test_70mm_shift_needs_about_17_deg_of_j1():
    assert m._solve_dq1_for_shift(0.070) == pytest.approx(17.1, abs=0.3)


def test_timing_skew_scales_linearly():
    assert m.timing_skew_error_m(0.10) == pytest.approx(2 * m.timing_skew_error_m(0.05))


# ------------------------------------------------------------------------------------------- model 5/6
def test_board_projection():
    assert float(m.board_plane_projection_xy(0.006, 45.0)) == pytest.approx(0.006)
    assert float(m.board_plane_projection_xy(-0.003, 0.0)) == pytest.approx(0.0)


def test_yaw_quantisation_well_inside_requirement():
    s = m.sigma_yaw_deg()
    assert 0.1 < s < 0.5
    assert 3 * s < m.REQ_YAW_DEG


# ------------------------------------------------------------------------------------------- outputs
def test_budget_rss_and_board_thickness_effect():
    v = m.VIEWS[1]
    b0, b6 = m.build_budget(v), m.build_budget(v, dz_board_m=0.006)
    assert m.Budget.rss(b6.z_lines) > m.Budget.rss(b0.z_lines)
    assert m.Budget.rss(b6.z_lines) > m.REQ_Z_M * 1e3      # 6 mm uncompensated board alone breaks Z <= 2 mm
    assert m.Budget.rss(b6.xy_lines) > m.REQ_XY_M * 1e3    # and XY via the third-camera projection


def test_results_are_json_and_match_committed_file():
    res = m.results()
    js = json.dumps(res, indent=1) + "\n"
    committed = HERE / "error_budget_results.json"
    assert committed.exists()
    assert committed.read_text(encoding="utf-8") == js, "re-run error_budget_model.py and commit the JSON"


def test_figures_render(tmp_path):
    pytest.importorskip("matplotlib")
    written = m.make_figures(tmp_path)
    assert len(written) == 8
    for f in written:
        assert f.stat().st_size > 2000
        head = f.read_bytes()[:5]
        assert head in (b"%PDF-", b"<?xml")
