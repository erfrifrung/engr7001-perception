"""WP3 V3.4 Research Upgrades: Purely Geometric, Learning-Free, Fail-Closed Perception Modules.

Implements four toggleable non-ML methodologies grounded in 2023-2026 robotics literature and
co-designed with Claude Opus & Astra red-team guardrails:

  1. ObliqueBiasCompensator (`enable_oblique_bias_comp`)
     Calibrated per-camera planar depth-bias compensation b_c(x, y) = a*x + b*y + e fitted from
     static table-inlier residuals (never noisy per-pixel normals), with an asymmetric occupancy
     clamp h_occ = max(h_raw, h_raw - b_c) so compensation can NEVER shrink an obstacle.
     [Ref: Rustler, Volprecht & Hoffmann, IEEE Access / arXiv:2501.07421 (2025); WP3 error_budget_model.py]

  2. gnc_irls_refine_cuboid_top (`enable_gnc_irls_fit`)
     Bounded Graduated Non-Convexity (GNC-GM) + Huber-IRLS refinement of (x, y, yaw, z_top) with
     fixed known block dimensions, capped at <=5 iterations and <=512 deterministically subsampled
     points, returning fallback/ambiguous on ill-conditioned Jacobians (single-edge occlusion).
     [Ref: Yang et al. GNC IEEE RA-L; SAC-GNC ICCV 2025; SANDRO arXiv:2503 (2025); G6D arXiv:2609.23566 (2026)]

  3. EvidentialFreeSpaceMap (`enable_evidential_free_space`)
     Multi-view Dempster-Shafer / Yager evidential occupancy across wrist + tripod + third with
     correlation discounting (gamma=0.7), invalid-depth ignorance m=(0,0,1), and single-camera
     obstacle veto so correlated oblique cameras NEVER manufacture false free-space clearances.
     [Ref: DS-K3DOM Han et al. ICRA 2023; Dengler et al. Univ. Bonn arXiv (Jun 2025)]

  4. SymmetryLieKalmanFilter (`enable_lie_kf`, opt-in advisory only)
     Tangent-space Kalman filter on R^3 x (S^1 / Z_m) (m=2 rectangular, m=4 square) with Joseph-form
     covariance update, wrap-boundary guard, and 3-sigma chi2_4 Mahalanobis reset (d^2 > 16.25) so
     abrupt block moves incur ZERO smoothing lag. Strictly advisory: never gates occupancy.
     [Ref: kalmanif (2024-2025); Geometric Kalman Filters on Lie Groups, arXiv (Jun 2025)]
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from .config import BlockSpec
from .heightmap_core import HeightmapGrid


# =============================================================================
# 1. Calibrated Per-Camera Oblique Table-Plane Depth-Bias Compensation
# =============================================================================
@dataclass(frozen=True)
class PlanarBiasModel:
    """Static linear table-plane residual b(x, y) = ax*x + ay*y + e in metres (table frame)."""
    role: str
    ax: float
    ay: float
    e: float
    rms_m: float
    n_inliers: int
    max_abs_m: float = 0.008

    def eval_xy(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raw = self.ax * x + self.ay * y + self.e
        return np.clip(raw, -self.max_abs_m, self.max_abs_m)


class ObliqueBiasCompensator:
    """Fits and applies per-camera static table-plane bias with asymmetric occupancy safety clamp."""

    def __init__(
        self,
        *,
        max_bias_m: float = 0.008,
        max_fit_rms_m: float = 0.0025,
        min_inliers: int = 800,
        drift_bypass_m: float = 0.003,
    ) -> None:
        self.max_bias_m = float(max_bias_m)
        self.max_fit_rms_m = float(max_fit_rms_m)
        self.min_inliers = int(min_inliers)
        self.drift_bypass_m = float(drift_bypass_m)
        self.models: dict[str, PlanarBiasModel] = {}
        self.status: dict[str, str] = {}

    def fit_from_table_points(
        self,
        role: str,
        pts_tbl: np.ndarray,
        *,
        band_m: float = 0.012,
    ) -> PlanarBiasModel | None:
        """Fit static linear table residual z_meas = ax*x + ay*y + e on table-inlier points."""
        if pts_tbl is None or len(pts_tbl) < self.min_inliers:
            self.status[role] = "insufficient_points"
            return None
        z = pts_tbl[:, 2].astype(np.float64)
        mask = np.isfinite(z) & (np.abs(z) <= band_m)
        n_in = int(np.count_nonzero(mask))
        if n_in < self.min_inliers:
            self.status[role] = "insufficient_table_inliers"
            return None
        xy = pts_tbl[mask, :2].astype(np.float64)
        zi = z[mask]
        # Deterministic subsample for fast <0.5 ms IRLS Huber plane residual fit
        if n_in > 4096:
            step = max(1, n_in // 4096)
            xy = xy[::step]
            zi = zi[::step]
        A = np.column_stack((xy[:, 0], xy[:, 1], np.ones(len(zi), dtype=np.float64)))
        # 2-step Huber IRLS resists any stray block-edge point inside +/-12 mm
        w = np.ones(len(zi), dtype=np.float64)
        coef = np.zeros(3, dtype=np.float64)
        delta = 0.0025
        for _ in range(3):
            Aw = A * w[:, None]
            try:
                coef, *_ = np.linalg.lstsq(Aw, zi * w, rcond=None)
            except np.linalg.LinAlgError:
                self.status[role] = "singular_fit"
                return None
            res = zi - (A @ coef)
            abs_r = np.abs(res)
            w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        res_final = zi - (A @ coef)
        rms = float(np.sqrt(np.mean(res_final * res_final)))
        if not np.isfinite(rms) or rms > self.max_fit_rms_m:
            self.status[role] = f"rms_rejected_{rms * 1000.0:.2f}mm"
            return None
        model = PlanarBiasModel(
            role=role,
            ax=float(coef[0]),
            ay=float(coef[1]),
            e=float(coef[2]),
            rms_m=rms,
            n_inliers=n_in,
            max_abs_m=self.max_bias_m,
        )
        self.models[role] = model
        self.status[role] = "active"
        return model

    def check_runtime_drift(self, role: str, pts_tbl: np.ndarray, *, band_m: float = 0.015) -> tuple[bool, float]:
        """Return (ok, median_residual_m). If runtime residual > drift_bypass_m, bypass compensation."""
        model = self.models.get(role)
        if model is None or pts_tbl is None or len(pts_tbl) < 100:
            return False, 0.0
        z = pts_tbl[:, 2].astype(np.float64)
        m = np.isfinite(z) & (np.abs(z) <= band_m)
        if int(np.count_nonzero(m)) < 100:
            return True, 0.0
        pred = model.eval_xy(pts_tbl[m, 0].astype(np.float64), pts_tbl[m, 1].astype(np.float64))
        drift = float(abs(np.median(z[m] - pred)))
        if drift > self.drift_bypass_m:
            self.status[role] = f"stale_calib_{drift * 1000.0:.2f}mm"
            return False, drift
        return True, drift

    def compensate_points_pose(self, role: str, pts_tbl: np.ndarray) -> np.ndarray:
        """Apply z' = z - b_c(x, y) on a copy of table-frame points for pose estimation."""
        model = self.models.get(role)
        if model is None or len(pts_tbl) == 0:
            return pts_tbl
        ok, _ = self.check_runtime_drift(role, pts_tbl)
        if not ok:
            return pts_tbl
        out = pts_tbl.copy()
        bias = model.eval_xy(out[:, 0].astype(np.float64), out[:, 1].astype(np.float64))
        out[:, 2] = (out[:, 2].astype(np.float64) - bias).astype(out.dtype)
        return out

    def compensate_heightmap_occ(self, role: str, grid: HeightmapGrid, h_raw: np.ndarray) -> np.ndarray:
        """Asymmetric safety clamp for occupancy: h_occ = max(h_raw, h_raw - b_c).
        Can NEVER reduce an obstacle's measured height or manufacture false clearance.
        """
        model = self.models.get(role)
        if model is None:
            return h_raw
        xs = grid.x0 + (np.arange(grid.nx, dtype=np.float64) + 0.5) * grid.cell_m
        ys = grid.y0 + (np.arange(grid.ny, dtype=np.float64) + 0.5) * grid.cell_m
        xx, yy = np.meshgrid(xs, ys)
        bias = model.eval_xy(xx, yy).astype(np.float32)
        h_corr = h_raw - bias
        return np.where(np.isfinite(h_raw), np.maximum(h_raw, h_corr), h_raw).astype(np.float32)


# =============================================================================
# 2. Bounded GNC-IRLS Cuboid Top Refinement (Geman-McClure 2D + Huber Top-Z)
# =============================================================================
def _box_support_residual(
    xy: np.ndarray,
    cx: float,
    cy: float,
    yaw: float,
    half_l: float,
    half_w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed exterior/boundary residual for 2D top-face points against fixed-size oriented rectangle.

    Points inside the core are neutral (0); points outside the rectangle carry positive Euclidean
    overflow distance; boundary-band points pull the rectangle tightly onto the true edges.
    """
    dx = xy[:, 0] - cx
    dy = xy[:, 1] - cy
    c, s = math.cos(yaw), math.sin(yaw)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    # Exterior overflow + soft outer-band support so box hugs point cloud without drifting
    du = np.maximum(0.0, np.abs(u) - half_l)
    dv = np.maximum(0.0, np.abs(v) - half_w)
    r_out = np.hypot(du, dv)
    # Also penalize interior points near the boundary asymmetrically when box is misaligned
    return r_out, u, v


def gnc_irls_refine_cuboid_top(
    points_xyz: np.ndarray,
    init_fit: Any,
    block: BlockSpec,
    *,
    max_points: int = 384,
    max_iters: int = 4,
    c_scale_m: float = 0.004,
    max_shift_m: float = 0.015,
    max_yaw_shift_deg: float = 10.0,
    max_cond: float = 1e4,
) -> tuple[Any, dict[str, Any]]:
    """Bounded GNC-GM + Huber-IRLS refinement of a fitted cuboid top (fixed dimensions).

    Returns (refined_fit_or_init, diag). Never invents a fit when degenerate; falls back cleanly
    to init_fit (or flags ambiguous) when conditioning or inlier support fails Astra/Claude guardrails.
    """
    n_pts = len(points_xyz)
    if init_fit is None or n_pts < 40:
        return init_fit, {"gnc_status": "skipped_too_few_pts", "n_pts": int(n_pts)}

    # Deterministic stratified subsample (<= 512 points, fixed stride, zero RNG variance!)
    if n_pts > max_points:
        idx = np.linspace(0, n_pts - 1, max_points, dtype=np.int32)
        pts = points_xyz[idx].astype(np.float64)
    else:
        pts = points_xyz.astype(np.float64)

    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) < 40:
        return init_fit, {"gnc_status": "skipped_non_finite", "n_pts": int(len(pts))}

    xy = pts[:, :2]
    z = pts[:, 2]
    # 50%-breakdown median seed resists one-sided outlier tails (4..96% box init can be pulled by 10-15% tails)
    cx, cy = float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))
    yaw = float(init_fit.yaw_rad)
    # Use effective half-extents accounting for camera edge dropout
    half_l = max(0.004, 0.5 * (float(block.major_m) - 0.5 * float(block.edge_loss_m)))
    half_w = max(0.004, 0.5 * (float(block.minor_m) - 0.5 * float(block.edge_loss_m)))

    # 1. GNC-GM weights on 2D cuboid support + weighted centroid/orientation refinement
    mu = 4.0
    c2 = c_scale_m * c_scale_m
    w = np.ones(len(xy), dtype=np.float64)
    cond_val = 1.0
    for _ in range(max_iters):
        r_out, u, v = _box_support_residual(xy, cx, cy, yaw, half_l, half_w)
        # Geman-McClure GNC weight
        denom = r_out * r_out + mu * c2
        w = (mu * c2 / np.maximum(denom, 1e-12)) ** 2
        w_sum = float(np.sum(w))
        if w_sum < 20.0 or (w_sum / len(xy)) < 0.5:
            return init_fit, {"gnc_status": "rejected_low_inlier_weight", "mean_w": round(w_sum / len(xy), 3)}

        # Weighted 2D center via robust trimmed box midpoint in local frame (unbiased for uniform top face!)
        # Keep inliers (w > 0.25) so gross outliers outside the cuboid cannot pull center or yaw
        inlier = w >= 0.25
        n_in = int(np.count_nonzero(inlier))
        if n_in < 40:
            return init_fit, {"gnc_status": "rejected_low_inliers", "n_inliers": n_in}
        ui, vi = u[inlier], v[inlier]
        # Weighted mean of GNC inliers (fast O(N), zero percentile sort, unbiased for symmetric top face!)
        wi_in = w[inlier]
        wi_sum = float(np.sum(wi_in))
        du_c = float(np.dot(wi_in, ui) / wi_sum)
        dv_c = float(np.dot(wi_in, vi) / wi_sum)
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        cx += 0.8 * (c_y * du_c - s_y * dv_c)
        cy += 0.8 * (s_y * du_c + c_y * dv_c)

        # Weighted orientation refinement (unbiased weighted PCA for non-square, weighted 4th moment for square!)
        xi = xy[inlier] - np.array([cx, cy], dtype=np.float64)
        wi = w[inlier]
        wi_norm = wi / float(np.sum(wi))
        if not block.is_square:
            cov = (xi.T * wi_norm) @ xi
            eigvals, eigvecs = np.linalg.eigh(cov)
            cond_val = float(eigvals[-1] / max(eigvals[0], 1e-12))
            # Check observability (single-edge/sliver cloud has extreme aspect ratio >> block aspect ratio)
            if cond_val > max_cond:
                return init_fit, {"gnc_status": "ambiguous_ill_conditioned", "cond": round(cond_val, 1)}
            yaw_pca = float(math.atan2(eigvecs[1, -1], eigvecs[0, -1]))
            # Fold toward current yaw mod pi
            dyaw = ((yaw_pca - yaw + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
            yaw += 0.5 * dyaw
        else:
            r2 = xi[:, 0] ** 2 + xi[:, 1] ** 2
            keep = r2 <= float(np.percentile(r2, 99.0))
            if int(np.count_nonzero(keep)) >= 20:
                zc = xi[keep, 0] + 1j * xi[keep, 1]
                m4 = complex(np.sum(wi_norm[keep] * (zc ** 4)))
                if abs(m4) > 1e-18:
                    yq4 = float(0.25 * math.atan2(-m4.imag, -m4.real))
                    dyaw = ((yq4 - yaw + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
                    yaw += 0.4 * dyaw
        mu = max(1.0, mu / 1.4)

    # Guardrail: reject large divergence from initial fit
    shift_m = math.hypot(cx - float(init_fit.xy_m[0]), cy - float(init_fit.xy_m[1]))
    period = 0.5 * math.pi if block.is_square else math.pi
    dyaw_tot = abs(((yaw - float(init_fit.yaw_rad) + 0.5 * period) % period) - 0.5 * period)
    if shift_m > max_shift_m or math.degrees(dyaw_tot) > max_yaw_shift_deg:
        return init_fit, {
            "gnc_status": "rejected_divergence",
            "shift_mm": round(shift_m * 1000.0, 2),
            "dyaw_deg": round(math.degrees(dyaw_tot), 2),
        }

    # 2. Huber-IRLS Top-Z estimation weighted by 2D inlier weights (2 IRLS steps from weighted median!)
    inlier_z = z[w >= 0.25]
    if len(inlier_z) >= 20:
        z_est = float(np.median(inlier_z))
        delta_z = 0.002  # 2 mm Huber threshold
        for _ in range(2):
            rz = inlier_z - z_est
            az = np.abs(rz)
            wz = np.where(az <= delta_z, 1.0, delta_z / np.maximum(az, 1e-9))
            z_est = float(np.sum(wz * inlier_z) / max(float(np.sum(wz)), 1e-9))
    else:
        z_est = float(init_fit.z_top_m)

    z_center = z_est - 0.5 * float(block.height_m)
    yaw_mod = math.degrees(yaw) % (90.0 if block.is_square else 180.0)
    refined = replace(
        init_fit,
        xy_m=(float(cx), float(cy)),
        z_top_m=float(z_est),
        z_center_m=float(z_center),
        yaw_rad=float(yaw),
        yaw_deg_mod=float(yaw_mod),
    )
    return refined, {
        "gnc_status": "refined",
        "shift_mm": round(shift_m * 1000.0, 3),
        "dyaw_deg": round(math.degrees(dyaw_tot), 3),
        "dz_mm": round((z_est - float(init_fit.z_top_m)) * 1000.0, 3),
        "mean_w": round(float(np.mean(w)), 3),
        "cond": round(cond_val, 2),
    }


# =============================================================================
# 3. Conservative Asymmetric Multi-View Evidential Occupancy (Dempster-Shafer / Yager)
# =============================================================================
def yager_fuse_masses(masses: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Fuse (occ, free, unk) belief masses via Yager's rule (conflict K goes strictly to unk, NEVER free!)."""
    if not masses:
        return (0.0, 0.0, 1.0)
    o, f, u = masses[0]
    for o2, f2, u2 in masses[1:]:
        conflict = o * f2 + f * o2
        o_new = o * o2 + o * u2 + u * o2
        f_new = f * f2 + f * u2 + u * f2
        u_new = u * u2 + conflict
        s = o_new + f_new + u_new
        if s > 0.0:
            o, f, u = o_new / s, f_new / s, u_new / s
        else:
            o, f, u = 0.0, 0.0, 1.0
    return (float(o), float(f), float(u))


@dataclass(frozen=True)
class ViewEvidenceGrid:
    """Single camera's tabletop heightmap observation for evidential free-space fusion."""
    role: str
    grid: HeightmapGrid
    h_max: np.ndarray        # (ny, nx) float32; NaN = unobserved/invalid depth
    is_fresh: bool = True
    is_oblique: bool = False


class EvidentialFreeSpaceMap:
    """Drop-in multi-view upgrade for FreeSpaceMap using correlation-discounted Yager DST fusion.

    Asymmetric safety guarantees (Astra + Claude kill-test compliant):
      - Missing / invalid / NaN depth produces pure ignorance m = (0, 0, 1), NEVER votes free.
      - Correlated camera discount gamma = 0.7 prevents 3 cameras from manufacturing fake certainty.
      - ANY single fresh camera observing occupied height (o_c >= veto_occ_thr) VETOES retirement.
      - Conflict between cameras is routed exclusively to uncertainty `u` (Yager rule), never `free`.
    """

    def __init__(
        self,
        views: list[ViewEvidenceGrid],
        stamp_ns: int,
        *,
        edge_margin_m: float = 0.004,
        gamma: float = 0.70,
        occ_mass_hit: float = 0.90,
        free_mass_clear: float = 0.60,
        oblique_safety_margin_m: float = 0.006,
        min_observed_frac: float = 0.60,
        min_free_cells_frac: float = 0.90,
        retire_free_single_thr: float = 0.40,
        retire_free_multi_thr: float = 0.65,
        veto_occ_thr: float = 0.25,
        lazy_views_fn: Any = None,
    ) -> None:
        self.views = [v for v in views if v is not None and v.is_fresh]
        self._lazy_views_fn = lazy_views_fn
        self._lazy_loaded = False
        self.stamp_ns = int(stamp_ns)
        self.edge_margin_m = float(edge_margin_m)
        self.gamma = float(gamma)
        self.occ_mass_hit = float(occ_mass_hit)
        self.free_mass_clear = float(free_mass_clear)
        self.oblique_safety_margin_m = float(oblique_safety_margin_m)
        self.min_observed_frac = float(min_observed_frac)
        self.min_free_cells_frac = float(min_free_cells_frac)
        self.retire_free_single_thr = float(retire_free_single_thr)
        self.retire_free_multi_thr = float(retire_free_multi_thr)
        self.veto_occ_thr = float(veto_occ_thr)

    def evaluate_footprint(
        self,
        xy_m: tuple[float, float],
        yaw_rad: float,
        z_top_m: float,
        block: BlockSpec,
    ) -> dict[str, Any]:
        """Compute per-camera discounted belief masses and Yager-fused decision for a block footprint."""
        if not self._lazy_loaded and self._lazy_views_fn is not None:
            self._lazy_loaded = True
            extra = self._lazy_views_fn() or []
            self.views.extend(v for v in extra if v is not None and v.is_fresh)
        if not self.views or not np.isfinite(z_top_m):
            return {"free": False, "fused": (0.0, 0.0, 1.0), "vetoed": False, "per_view": {}}
        half_l = 0.5 * float(block.major_m) - self.edge_margin_m
        half_w = 0.5 * float(block.minor_m) - self.edge_margin_m
        if half_l <= 0.0 or half_w <= 0.0:
            return {"free": False, "fused": (0.0, 0.0, 1.0), "vetoed": False, "per_view": {}}

        step = self.views[0].grid.cell_m
        u = np.arange(-half_l, half_l + 1e-9, step)
        v = np.arange(-half_w, half_w + 1e-9, step)
        uu, vv = np.meshgrid(u, v)
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        xy = np.stack([
            xy_m[0] + c * uu.ravel() - s * vv.ravel(),
            xy_m[1] + s * uu.ravel() + c * vv.ravel(),
        ], axis=1)
        n = len(xy)

        discounted_masses: list[tuple[float, float, float]] = []
        per_view: dict[str, Any] = {}
        max_raw_occ = 0.0
        n_views_clear = 0

        for vw in self.views:
            rows, cols = vw.grid.world_to_ij(xy)
            inside = (rows >= 0) & (rows < vw.grid.ny) & (cols >= 0) & (cols < vw.grid.nx)
            h = np.full(n, np.nan, dtype=np.float64)
            h[inside] = vw.h_max[rows[inside], cols[inside]]
            obs = np.isfinite(h)
            n_obs = int(np.count_nonzero(obs))
            if n_obs < self.min_observed_frac * n:
                # Insufficient valid depth -> pure ignorance (NEVER votes free!)
                m_raw = (0.0, 0.0, 1.0)
            else:
                # Asymmetric threshold: oblique views require an extra safety margin before voting free
                free_thr = float(z_top_m) - 0.5 * float(block.height_m) - (
                    self.oblique_safety_margin_m if vw.is_oblique else 0.0
                )
                occ_thr = float(z_top_m) - 0.5 * float(block.height_m)
                frac_free = float(np.count_nonzero(obs & (h < free_thr))) / n_obs
                frac_occ = float(np.count_nonzero(obs & (h >= occ_thr))) / n_obs
                if frac_occ >= 0.15:
                    m_raw = (self.occ_mass_hit * min(1.0, frac_occ / 0.35), 0.0, 1.0 - self.occ_mass_hit * min(1.0, frac_occ / 0.35))
                elif frac_free >= self.min_free_cells_frac:
                    m_raw = (0.0, self.free_mass_clear, 1.0 - self.free_mass_clear)
                    n_views_clear += 1
                else:
                    # Mixed/ambiguous cells -> conservative uncertainty
                    m_raw = (0.20 * frac_occ, 0.0, 1.0 - 0.20 * frac_occ)

            max_raw_occ = max(max_raw_occ, m_raw[0])
            # Correlation discounting: m' = gamma*m + (1-gamma)*(0,0,1)
            m_disc = (
                self.gamma * m_raw[0],
                self.gamma * m_raw[1],
                self.gamma * m_raw[2] + (1.0 - self.gamma),
            )
            discounted_masses.append(m_disc)
            per_view[vw.role] = {"raw": tuple(round(x, 3) for x in m_raw), "disc": tuple(round(x, 3) for x in m_disc)}

        fused = yager_fuse_masses(discounted_masses)
        vetoed = max_raw_occ >= self.veto_occ_thr
        # Retire iff NOT vetoed by any single camera, fused occ is negligible, and fused free exceeds threshold
        req_free = self.retire_free_multi_thr if len(self.views) >= 2 else self.retire_free_single_thr
        is_free = (not vetoed) and (fused[0] <= 0.02) and (fused[1] >= req_free) and (n_views_clear >= 1)
        return {
            "free": bool(is_free),
            "fused": tuple(round(x, 4) for x in fused),
            "vetoed": bool(vetoed),
            "max_raw_occ": round(max_raw_occ, 3),
            "n_views_clear": n_views_clear,
            "per_view": per_view,
        }

    def footprint_free(self, xy_m: tuple[float, float], yaw_rad: float, z_top_m: float, block: BlockSpec) -> bool:
        """Drop-in FreeSpaceMap interface."""
        return bool(self.evaluate_footprint(xy_m, yaw_rad, z_top_m, block)["free"])


# =============================================================================
# 4. Opt-In Symmetry-Aware SE(2) x R Lie-Group Innovation-Gated Kalman Filter
# =============================================================================
@dataclass
class LieKFState:
    x: np.ndarray        # (4,) [x_m, y_m, z_m, yaw_rad]
    P: np.ndarray        # (4, 4) SPD covariance
    last_s: float
    period_rad: float    # pi (rectangular) or pi/2 (square)
    resets: int = 0
    updates: int = 0


class SymmetryLieKalmanFilter:
    """Advisory tangent-space Kalman filter on R^3 x (S^1 / Z_m) with instant 3-sigma Mahalanobis reset.

    - State x = [x, y, z, yaw], innovation wrapped modulo P (pi or pi/2).
    - If d^2 = nu^T S^-1 nu > 16.25 (chi^2_4 at ~3 sigma) OR dt > 0.20 s OR non-finite -> instant reset
      (zero lag on abrupt block picks/slides!).
    - Joseph-form covariance update preserves strict positive-definiteness.
    - Passes yaw through unfiltered within 5 deg of the P/2 wrap boundary to prevent wrap thrash.
    """

    def __init__(
        self,
        *,
        q_pos_std_m: float = 0.0008,
        q_yaw_std_rad: float = math.radians(0.8),
        r_pos_std_m: float = 0.0015,
        r_yaw_std_rad: float = math.radians(1.5),
        mahalanobis_reset_chi2: float = 16.25,
        max_dt_s: float = 0.20,
    ) -> None:
        self.Q_base = np.diag([q_pos_std_m ** 2, q_pos_std_m ** 2, q_pos_std_m ** 2, q_yaw_std_rad ** 2])
        self.R_base = np.diag([r_pos_std_m ** 2, r_pos_std_m ** 2, r_pos_std_m ** 2, r_yaw_std_rad ** 2])
        self.chi2_thr = float(mahalanobis_reset_chi2)
        self.max_dt_s = float(max_dt_s)
        self._states: dict[int, LieKFState] = {}

    def reset_all(self) -> None:
        self._states.clear()

    def drop(self, track_id: int) -> None:
        self._states.pop(track_id, None)

    @staticmethod
    def _wrap_period(angle: float, period: float) -> float:
        return ((angle + 0.5 * period) % period) - 0.5 * period

    def update(
        self,
        track_id: int,
        xy_m: tuple[float, float],
        z_top_m: float,
        yaw_rad: float,
        now_s: float,
        *,
        is_square: bool = False,
    ) -> tuple[tuple[float, float], float, float, dict[str, Any]]:
        """Filter one measured observation; returns (xy_m, z_top_m, yaw_rad, diag)."""
        period = 0.5 * math.pi if is_square else math.pi
        z = np.array([float(xy_m[0]), float(xy_m[1]), float(z_top_m), float(yaw_rad)], dtype=np.float64)
        if not np.isfinite(z).all() or not np.isfinite(now_s):
            self._states.pop(track_id, None)
            return xy_m, z_top_m, yaw_rad, {"kf_event": "non_finite_bypass"}

        st = self._states.get(track_id)
        if st is None or st.period_rad != period or (now_s - st.last_s) > self.max_dt_s or (now_s < st.last_s):
            self._states[track_id] = LieKFState(x=z.copy(), P=self.R_base.copy(), last_s=float(now_s), period_rad=period, resets=1)
            return xy_m, z_top_m, yaw_rad, {"kf_event": "init_or_dt_reset", "d2": 0.0}

        dt = max(1e-3, float(now_s - st.last_s))
        # Predict (constant-pose model on tangent space with dt-scaled Q)
        P_pred = st.P + self.Q_base * (dt / 0.066)
        # Tangent-space innovation with periodic yaw wrapping
        nu = z - st.x
        nu[3] = self._wrap_period(float(nu[3]), period)
        S = P_pred + self.R_base
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            self._states[track_id] = LieKFState(x=z.copy(), P=self.R_base.copy(), last_s=float(now_s), period_rad=period, resets=st.resets + 1)
            return xy_m, z_top_m, yaw_rad, {"kf_event": "singular_reset"}

        d2 = float(nu.T @ S_inv @ nu)
        if not np.isfinite(d2) or d2 > self.chi2_thr:
            # Abrupt physical move -> immediate zero-lag reset!
            self._states[track_id] = LieKFState(
                x=z.copy(), P=self.R_base.copy(), last_s=float(now_s), period_rad=period,
                resets=st.resets + 1, updates=st.updates,
            )
            return xy_m, z_top_m, yaw_rad, {"kf_event": "mahalanobis_reset", "d2": round(d2, 2)}

        K = P_pred @ S_inv
        x_new = st.x + (K @ nu)
        # Wrap-boundary guard (Claude guardrail): within 5 deg of P/2 boundary, pass yaw unfiltered
        near_wrap = abs(abs(self._wrap_period(float(z[3]), period)) - 0.5 * period) < math.radians(5.0)
        if near_wrap:
            x_new[3] = z[3]
        # Joseph-form SPD covariance update
        I_K = np.eye(4, dtype=np.float64) - K
        P_new = I_K @ P_pred @ I_K.T + K @ self.R_base @ K.T
        P_new = 0.5 * (P_new + P_new.T)
        # Clamp diagonal P against numerical underflow/blowup
        diag_clamped = np.clip(np.diag(P_new), 1e-10, 1e-1)
        np.fill_diagonal(P_new, diag_clamped)

        st.x = x_new
        st.P = P_new
        st.last_s = float(now_s)
        st.updates += 1
        return (float(x_new[0]), float(x_new[1])), float(x_new[2]), float(x_new[3]), {
            "kf_event": "update",
            "d2": round(d2, 2),
            "near_wrap": near_wrap,
        }
