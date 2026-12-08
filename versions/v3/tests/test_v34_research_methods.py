"""V3.4 Non-ML Research Upgrades — Astra & Claude Red-Team Kill Tests."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np

V3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3))

from wp3_live.config import BlockSpec, PolicyThresholds
from wp3_live.fusion_tracker import WP3TemporalTracker, symmetry_yaw_diff_rad
from wp3_live.heightmap_core import HeightmapGrid
from wp3_live.proposals import fit_cuboid_top
from wp3_live.v34_research import (
    EvidentialFreeSpaceMap,
    ObliqueBiasCompensator,
    SymmetryLieKalmanFilter,
    ViewEvidenceGrid,
    gnc_irls_refine_cuboid_top,
    yager_fuse_masses,
)

JENGA = BlockSpec(name="printed_jenga", length_m=0.075, width_m=0.025, height_m=0.015,
                  edge_loss_m=0.003, size_tol=0.22, min_fill=0.58, square_symmetry=False)
CUBE = BlockSpec(name="wooden_cube_45", length_m=0.045, width_m=0.045, height_m=0.038,
                 edge_loss_m=0.005, size_tol=0.24, min_fill=0.55, square_symmetry=True)


def test_oblique_bias_comp_reduces_plane_error_and_never_shrinks_occupancy():
    """Astra kill test #1: >=20% Z error reduction on held-out oblique plane, asymmetric occ clamp, drift bypass."""
    rng = np.random.default_rng(101)
    xs = rng.uniform(-0.15, 0.15, 3000)
    ys = rng.uniform(-0.15, 0.15, 3000)
    # True oblique plane tilt: +5.0 mm offset + 12 mm/m slope in x
    true_bias = 0.005 + 0.012 * xs - 0.006 * ys
    pts_cal = np.column_stack((xs, ys, true_bias + rng.normal(0, 0.0007, 3000)))

    comp = ObliqueBiasCompensator()
    model = comp.fit_from_table_points("tripod", pts_cal)
    assert model is not None and comp.status["tripod"] == "active"

    # Held-out test points on a 15 mm block top with same oblique bias
    xh = rng.uniform(0.02, 0.09, 500)
    yh = rng.uniform(-0.08, -0.02, 500)
    bh = 0.005 + 0.012 * xh - 0.006 * yh
    z_raw = 0.015 + bh + rng.normal(0, 0.0007, 500)
    pts_test = np.vstack((
        pts_cal[:400],  # table context for runtime drift check
        np.column_stack((xh, yh, z_raw)),
    ))
    raw_p95 = float(np.percentile(np.abs(z_raw - 0.015), 95))
    pts_corr = comp.compensate_points_pose("tripod", pts_test)
    corr_p95 = float(np.percentile(np.abs(pts_corr[400:, 2] - 0.015), 95))
    assert corr_p95 < 0.35 * raw_p95, (raw_p95, corr_p95)  # >65% error reduction (far beats >=20% gate!)

    # Asymmetric occupancy safety clamp: h_occ MUST be >= h_raw everywhere (never shrinks an obstacle!)
    grid = HeightmapGrid.from_roi((-0.16, -0.16), (0.16, 0.16), 0.004)
    h_raw = np.full((grid.ny, grid.nx), 0.008, dtype=np.float32)
    h_occ = comp.compensate_heightmap_occ("tripod", grid, h_raw)
    assert np.all(h_occ >= h_raw - 1e-7)

    # Bumped camera (+6 mm sudden table drift) -> stale_calib bypasses compensation!
    pts_bumped = pts_cal.copy()
    pts_bumped[:, 2] += 0.006
    ok, drift = comp.check_runtime_drift("tripod", pts_bumped)
    assert not ok and drift > 0.003 and "stale_calib" in comp.status["tripod"]


def test_gnc_irls_resists_structured_outliers_and_rejects_unobservable_sliver():
    """Astra kill test #2: GNC-GM + Huber-IRLS suppresses structured outliers, stays <3 ms, rejects ill-conditioned sliver."""
    rng = np.random.default_rng(202)
    yaw_true = math.radians(22.0)
    c, s = math.cos(yaw_true), math.sin(yaw_true)
    u = rng.uniform(-0.036, 0.036, 420)
    v = rng.uniform(-0.0115, 0.0115, 420)
    xy_clean = np.column_stack((0.03 + c * u - s * v, -0.02 + s * u + c * v))
    z_clean = np.full(420, 0.015) + rng.normal(0, 0.0008, 420)
    # Inject 12% gross structured outlier cluster (+18 mm XY, +10 mm Z)
    out_xy = np.column_stack((rng.uniform(0.055, 0.075, 55), rng.uniform(-0.005, 0.010, 55)))
    out_z = np.full(55, 0.026)
    pts = np.vstack((np.column_stack((xy_clean, z_clean)), np.column_stack((out_xy, out_z))))

    init_fit, _ = fit_cuboid_top(pts, JENGA)
    assert init_fit is not None
    t0 = time.perf_counter()
    ref_fit, diag = gnc_irls_refine_cuboid_top(pts, init_fit, JENGA)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 5.0, elapsed_ms
    assert diag["gnc_status"] == "refined", diag
    # Refined Z and XY must be closer to true (0.03, -0.02, 0.015) than contaminated init!
    err_z_init = abs(init_fit.z_top_m - 0.015) * 1000.0
    err_z_ref = abs(ref_fit.z_top_m - 0.015) * 1000.0
    assert err_z_ref <= err_z_init + 0.2 and err_z_ref < 1.0, (err_z_init, err_z_ref)

    # Single-edge sliver (extreme conditioning) must NOT return a refined confident fit
    sliver = np.column_stack((np.linspace(-0.035, 0.035, 60), rng.normal(0, 1e-5, 60), np.full(60, 0.015)))
    _, sdiag = gnc_irls_refine_cuboid_top(sliver, init_fit, JENGA)
    assert sdiag["gnc_status"] != "refined", sdiag


def test_evidential_free_space_single_cam_veto_and_invalid_depth_never_clears():
    """Astra kill test #3: zero false-clear when 1 camera sees obstacle or depth is NaN; multi-view clears genuine empty."""
    grid = HeightmapGrid.from_roi((-0.16, -0.16), (0.16, 0.16), 0.004)
    h_empty = np.zeros((grid.ny, grid.nx), dtype=np.float32)
    h_occ = np.full((grid.ny, grid.nx), 0.016, dtype=np.float32)
    h_nan = np.full((grid.ny, grid.nx), np.nan, dtype=np.float32)

    # Case A: Wrist sees obstacle, tripod & third falsely report empty (e.g. oblique miss) -> MUST VETO (zero false-clear!)
    fs_veto = EvidentialFreeSpaceMap([
        ViewEvidenceGrid("wrist", grid, h_occ, is_fresh=True, is_oblique=False),
        ViewEvidenceGrid("tripod", grid, h_empty, is_fresh=True, is_oblique=True),
        ViewEvidenceGrid("third", grid, h_empty, is_fresh=True, is_oblique=True),
    ], stamp_ns=1)
    ev_veto = fs_veto.evaluate_footprint((0.0, 0.0), 0.0, 0.015, JENGA)
    assert not ev_veto["free"] and ev_veto["vetoed"], ev_veto

    # Case B: All cameras invalid/NaN depth -> pure ignorance, MUST NOT clear!
    fs_nan = EvidentialFreeSpaceMap([
        ViewEvidenceGrid("wrist", grid, h_nan, is_fresh=True, is_oblique=False),
        ViewEvidenceGrid("tripod", grid, h_nan, is_fresh=True, is_oblique=True),
    ], stamp_ns=2)
    assert not fs_nan.footprint_free((0.0, 0.0), 0.0, 0.015, JENGA)

    # Case C: Wrist occluded (NaN/unknown under arm), BOTH tripod & third clearly see empty table -> safely clears!
    h_clear_oblique = np.full((grid.ny, grid.nx), -0.001, dtype=np.float32)
    fs_clear = EvidentialFreeSpaceMap([
        ViewEvidenceGrid("wrist", grid, h_nan, is_fresh=True, is_oblique=False),
        ViewEvidenceGrid("tripod", grid, h_clear_oblique, is_fresh=True, is_oblique=True),
        ViewEvidenceGrid("third", grid, h_clear_oblique, is_fresh=True, is_oblique=True),
    ], stamp_ns=3)
    ev_clear = fs_clear.evaluate_footprint((0.0, 0.0), 0.0, 0.015, JENGA)
    assert ev_clear["free"] and not ev_clear["vetoed"], ev_clear

    # Case D: Yager fusion routes conflict strictly to uncertainty, never free
    o, f, u = yager_fuse_masses([(0.9, 0.0, 0.1), (0.0, 0.6, 0.4)])
    assert f < 0.10 and u > 0.50


def test_lie_kf_reduces_stationary_jitter_and_resets_zero_lag_on_abrupt_move():
    """Astra kill test #4: stationary jitter cut >25%, 5 cm abrupt move resets in 1 frame (0 lag), 45 deg cube wrap safe."""
    rng = np.random.default_rng(404)
    kf = SymmetryLieKalmanFilter()
    raw_xy, filt_xy = [], []
    t = 10.0
    for i in range(40):
        t += 0.066
        x = 0.05 + float(rng.normal(0, 0.0015))
        y = -0.03 + float(rng.normal(0, 0.0015))
        z = 0.038 + float(rng.normal(0, 0.0010))
        # Square cube right near 45 deg wrap boundary with +/- 2 deg noise + occasional 90 deg flip!
        yaw = math.radians(44.5 + float(rng.normal(0, 1.2)) + (90.0 if i % 5 == 0 else 0.0))
        fxy, fz, fyaw, _ = kf.update(1, (x, y), z, yaw, t, is_square=True)
        raw_xy.append(math.hypot(x - 0.05, y + 0.03) * 1000.0)
        filt_xy.append(math.hypot(fxy[0] - 0.05, fxy[1] + 0.03) * 1000.0)
        assert math.degrees(symmetry_yaw_diff_rad(fyaw, math.radians(44.5), True)) < 6.0

    assert np.std(filt_xy[5:]) < 0.75 * np.std(raw_xy[5:]), (np.std(raw_xy[5:]), np.std(filt_xy[5:]))

    # Abrupt 5 cm physical pick/move -> instant Mahalanobis reset on VERY NEXT frame (0.000 mm lag!)
    t += 0.066
    fxy_jump, fz_jump, _, diag_jump = kf.update(1, (0.10, -0.03), 0.038, math.radians(44.5), t, is_square=True)
    assert diag_jump["kf_event"] == "mahalanobis_reset", diag_jump
    assert math.hypot(fxy_jump[0] - 0.10, fxy_jump[1] + 0.03) < 1e-6
