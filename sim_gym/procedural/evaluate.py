"""Render a scene through the P2 D435 model, run the unmodified WP3 epoch, and score it against ground truth.

Pipeline per frame:  scene -> render_d435_rgbd (true camera poses) -> photometric perturbation
-> ViewInput with *perturbed* T_table_cam (calibration error) -> run_perception_epoch -> match to ground truth.

Thresholds marked ASSUMED are placeholders until grasp tolerance is measured (see the MuJoCo grasp notebook).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from ._paths import STUDY_DIR, ensure_paths
from .rigs import build_rig
from .scene_gen import state_at

ensure_paths()
from sensor_model_p2 import FittedD435Parameters, render_d435_rgbd  # noqa: E402
from wp3_live import ViewInput, preset_config, run_perception_epoch  # noqa: E402
from wp3_live.config import config_hash  # noqa: E402
from wp3_live.dwell_gate import DwellStatus  # noqa: E402
from wp3_live.temporal_cache import EpochTemporalCache  # noqa: E402

P2_FIT_PATH = STUDY_DIR / "results" / "p2_fit_12nov.json"
WP3_PRESET = "printed_jenga"
WP3_POLICY = "merged_corroborated"
MATCH_GATE_M = 0.025          # prediction further than this (XY) from every GT centre = false positive
MATCH_GATE_Z_M = 0.0075       # ... or with top height off by more than half a Jenga block height
XY_OK_MM = 5.0                # ASSUMED grasp-usable XY error
YAW_OK_DEG = 5.0              # ASSUMED grasp-usable yaw error
ZTOP_OK_MM = 5.0              # ASSUMED
VIS_DETECTABLE = 0.5          # a GT block counts as "should be detected" if >= 50 % of its top face is seen by >= 1 cam
FREE_TOP_DETECTABLE = 0.9     # ... and >= 90 % of its top face has no block above it (WP3 reports exposed tops only)
DWELL_OK = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")   # same as build_sheet_chain


def load_p2_params(path: Path = P2_FIT_PATH) -> FittedD435Parameters:
    fp = json.loads(Path(path).read_text(encoding="utf-8"))["fitted_parameters"]
    return FittedD435Parameters(**{f.name: fp[f.name] for f in fields(FittedD435Parameters) if f.name in fp})


def sensor_variant(base: FittedD435Parameters, beta: str, noise_scale: float) -> FittedD435Parameters:
    p = base
    if beta == "zero":
        p = replace(p, beta_oblique_optical=0.0)
    if noise_scale != 1.0:
        p = replace(p, sigma_sub_ref_px=p.sigma_sub_ref_px * noise_scale,
                    sigma_sub_const_px=p.sigma_sub_const_px * noise_scale)
    return p


def perturb_extrinsic(T: np.ndarray, rot_deg: float, trans_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Calibration error: T_est = T_true @ dT, dT with RMS rotation rot_deg and RMS translation trans_mm."""
    if rot_deg <= 0 and trans_mm <= 0:
        return T.copy()
    dT = np.eye(4)
    dT[:3, :3] = Rotation.from_rotvec(rng.normal(0.0, math.radians(rot_deg) / math.sqrt(3), 3)).as_matrix()
    dT[:3, 3] = rng.normal(0.0, trans_mm / 1000.0 / math.sqrt(3), 3)
    return T @ dT


def photometric(rgb: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "none":
        return rgb
    x = rgb.astype(np.float32)
    if mode == "dim":
        x = 255.0 * (x / 255.0) ** 1.4 * rng.uniform(0.45, 0.7)
    elif mode == "bright":
        x = 255.0 * (x / 255.0) ** 0.7 * rng.uniform(1.1, 1.4)
    elif mode == "colour_cast":
        x = x * rng.uniform(0.75, 1.25, size=3)[None, None, :]
    elif mode == "noisy":
        x = x + rng.normal(0.0, rng.uniform(4.0, 10.0), size=x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def top_face_visibility(cm, T_table_cam: np.ndarray, depth_clean_u16: np.ndarray, blocks: list[dict[str, Any]],
                        n: int = 5, tol_m: float = 0.003) -> np.ndarray:
    """Fraction of an n x n grid on each block's top face that this camera sees (clean depth agrees within tol)."""
    H, W = depth_clean_u16.shape
    T_ct = np.linalg.inv(T_table_cam)
    K = cm.K_f64
    g = (np.arange(n) + 0.5) / n - 0.5
    gu, gv = np.meshgrid(g * 0.9, g * 0.9)
    out = np.zeros(len(blocks))
    for i, b in enumerate(blocks):
        c, s = math.cos(b["yaw_rad"]), math.sin(b["yaw_rad"])
        lx, ly = gu.ravel() * b["L"], gv.ravel() * b["W"]
        P = np.stack([b["cx"] + c * lx - s * ly, b["cy"] + s * lx + c * ly, np.full(lx.shape, b["z1"])], axis=1)
        Pc = P @ T_ct[:3, :3].T + T_ct[:3, 3]
        ok = Pc[:, 2] > 0.05
        uvw = Pc @ K.T
        u = np.round(uvw[:, 0] / np.maximum(uvw[:, 2], 1e-9)).astype(int)
        v = np.round(uvw[:, 1] / np.maximum(uvw[:, 2], 1e-9)).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = np.zeros(len(P))
        d[ok] = depth_clean_u16[v[ok], u[ok]] * 0.001
        ok &= np.abs(d - Pc[:, 2]) < tol_m
        out[i] = ok.mean()
    return out


def free_top_fraction(blocks: list[dict[str, Any]], n: int = 5) -> np.ndarray:
    """Plan-view fraction of each block's top face not covered by any block resting above it (or higher)."""
    g = (np.arange(n) + 0.5) / n - 0.5
    gu, gv = np.meshgrid(g * 0.9, g * 0.9)
    out = np.ones(len(blocks))
    for i, b in enumerate(blocks):
        c, s_ = math.cos(b["yaw_rad"]), math.sin(b["yaw_rad"])
        lx, ly = gu.ravel() * b["L"], gv.ravel() * b["W"]
        px, py = b["cx"] + c * lx - s_ * ly, b["cy"] + s_ * lx + c * ly
        covered = np.zeros(len(px), dtype=bool)
        for j, o in enumerate(blocks):
            if j == i or o["z0"] < b["z1"] - 1e-4:
                continue
            co, so = math.cos(o["yaw_rad"]), math.sin(o["yaw_rad"])
            qx, qy = px - o["cx"], py - o["cy"]
            covered |= (np.abs(co * qx + so * qy) <= o["L"] / 2) & (np.abs(-so * qx + co * qy) <= o["W"] / 2)
        out[i] = 1.0 - covered.mean()
    return out


def _in_ambiguous(b: dict[str, Any], clusters) -> bool:
    for cl in clusters:
        r = max(cl.span_mm) / 2000.0 + 0.010
        if math.hypot(b["cx"] - cl.xy_m[0], b["cy"] - cl.xy_m[1]) <= r:
            return True
    return False


def yaw_err_deg(a: float, b: float, period_deg: float) -> float:
    d = (math.degrees(a - b)) % period_deg
    return min(d, period_deg - d)


def score_frame(res, gt_blocks: list[dict[str, Any]], vis_top: np.ndarray) -> dict[str, Any]:
    preds = list(res.poses)
    detectable = (vis_top >= VIS_DETECTABLE) & (free_top_fraction(gt_blocks) >= FREE_TOP_DETECTABLE)
    n_gt, n_pred = len(gt_blocks), len(preds)
    xy_err, yaw_err, z_err = [], [], []
    matched_gt = np.zeros(n_gt, dtype=bool)
    n_fp = n_pred
    if n_gt and n_pred:
        # Match in XY *and* top height: tower layers 1, 3, 5 ... share the same XY, so XY alone is ambiguous.
        G = np.array([[b["cx"], b["cy"], b["z1"]] for b in gt_blocks])
        P = np.array([[p.xy_m[0], p.xy_m[1], float(p.z_top_m)] for p in preds])
        D = np.linalg.norm(G[:, None, :2] - P[None, :, :2], axis=2)
        DZ = np.abs(G[:, None, 2] - P[None, :, 2])
        gated = (D <= MATCH_GATE_M) & (DZ <= MATCH_GATE_Z_M)
        cost = np.where(gated, D + DZ, 1e3)
        r, c = linear_sum_assignment(cost)
        keep = gated[r, c]
        r, c = r[keep], c[keep]
        matched_gt[r] = True
        n_fp = n_pred - len(c)
        for gi, pi in zip(r, c):
            b, p = gt_blocks[gi], preds[pi]
            period = 90.0 if abs(b["L"] - b["W"]) < 0.002 else 180.0
            xy_err.append(D[gi, pi] * 1000.0)
            yaw_err.append(yaw_err_deg(p.yaw_rad, b["yaw_rad"], period))
            z_err.append(abs(float(p.z_top_m) - b["z1"]) * 1000.0)
    unmatched_det = np.nonzero(detectable & ~matched_gt)[0]
    fn_det = len(unmatched_det)
    fn_abst = sum(_in_ambiguous(gt_blocks[i], res.ambiguous_clusters) for i in unmatched_det)
    fn_silent = fn_det - fn_abst
    xy_max = max(xy_err) if xy_err else 0.0
    yaw_max = max(yaw_err) if yaw_err else 0.0
    z_max = max(z_err) if z_err else 0.0
    usable = (fn_det == 0 and n_fp == 0 and xy_max <= XY_OK_MM and yaw_max <= YAW_OK_DEG and z_max <= ZTOP_OK_MM)
    if n_fp:
        mode = "phantom"          # reported a block that is not there
    elif fn_silent:
        mode = "miss"             # detectable block neither reported nor flagged
    elif fn_abst:
        mode = "abstain"          # detectable block not posed but inside a flagged ambiguous cluster
    elif xy_max > XY_OK_MM:
        mode = "xy"
    elif yaw_max > YAW_OK_DEG:
        mode = "yaw"
    elif z_max > ZTOP_OK_MM:
        mode = "ztop"
    else:
        mode = "ok"
    return {
        "status": res.status, "fallback_mode": res.fallback_mode, "n_gt": n_gt,
        "n_detectable": int(detectable.sum()), "n_pred": n_pred, "tp": int(matched_gt.sum()),
        "fn_detectable": fn_det, "fn_silent": int(fn_silent), "fn_abstained": int(fn_abst), "fp": int(n_fp), "n_ambiguous": len(res.ambiguous_clusters),
        "xy_err_mean_mm": round(float(np.mean(xy_err)), 3) if xy_err else None, "xy_err_max_mm": round(xy_max, 3),
        "yaw_err_mean_deg": round(float(np.mean(yaw_err)), 3) if yaw_err else None, "yaw_err_max_deg": round(yaw_max, 3),
        "ztop_err_max_mm": round(z_max, 3), "scene_ok": bool(usable), "fail_mode": mode,
    }


class Evaluator:
    """Holds per-process caches (camera models, WP3 config). One per worker process."""

    def __init__(self) -> None:
        self.base_params = load_p2_params()
        self.cfg = preset_config(WP3_PRESET)
        self.cfg_hash = config_hash(self.cfg)
        self._rigs: dict[tuple, Any] = {}

    def rig(self, f: dict[str, Any]):
        key = (f["rig"], f["res"], round(float(f["wrist_z_m"]), 4))
        if key not in self._rigs:
            if len(self._rigs) > 64:
                self._rigs.clear()
            self._rigs[key] = build_rig(f["rig"], f["res"], wrist_z_m=f["wrist_z_m"])
        return self._rigs[key]

    def _views(self, scene, f, cams, params, rng, t_base_s, keep_images=False):
        use = {"all3": ("wrist", "tripod", "third"), "no_third": ("wrist", "tripod"),
               "wrist_only": ("wrist",), "side_only": ("tripod", "third")}[f["cameras"]]
        offsets = scene.get("cam_offsets_s", {})
        views, diags, imgs = {}, {}, {}
        gt_blocks = None
        vis = None
        t_render = 0.0
        for role in ("wrist", "tripod", "third"):
            if role not in use:
                continue
            cm, intr, T_true = cams[role]
            t_cam = t_base_s + float(offsets.get(role, 0.0))
            blocks, occ = state_at(scene, t_cam)
            if gt_blocks is None:
                gt_blocks, _ = state_at(scene, t_base_s)
                vis = np.zeros(len(gt_blocks))
            t0 = time.perf_counter()
            rgb, dep, dg = render_d435_rgbd(cm, intr, T_true, blocks, params, rng, occluders=occ)
            _, dep_clean, _ = render_d435_rgbd(cm, intr, T_true, gt_blocks, params, rng, occluders=occ,
                                               enable_physics=False)
            t_render += time.perf_counter() - t0
            vis = np.maximum(vis, top_face_visibility(cm, T_true, dep_clean, gt_blocks))
            rgb = photometric(rgb, f["photometric"], rng)
            T_est = perturb_extrinsic(T_true, float(f["calib_rot_deg"]), float(f["calib_trans_mm"]), rng)
            ns = int(round(t_cam * 1e9)) + 1_000_000_000
            views[role] = ViewInput(role, cm, rgb, dep, T_est, ns, ns)
            diags[role] = {"valid_frac": dg.get("valid_frac"), "shadow_px": dg.get("stereo_shadow_px")}
            if keep_images:
                imgs[role] = {"rgb": rgb, "depth_u16": dep, "depth_clean_u16": dep_clean}
        return views, diags, gt_blocks, vis, t_render, imgs

    def run_scene(self, scene: dict[str, Any], keep_images: bool = False) -> list[dict[str, Any]]:
        f = scene["factors"]
        rng = np.random.default_rng(scene["seed"] + 1)
        cams = self.rig(f)
        params = sensor_variant(self.base_params, f["sensor_beta"], float(f["noise_scale"]))
        n_frames = int(scene.get("n_frames", 1))
        fps = float(f.get("fps", 30))
        tcache = EpochTemporalCache() if scene["kind"] == "sequence" else None
        rows = []
        for k in range(n_frames):
            t_base = k / fps if scene["kind"] == "sequence" else 0.0
            views, diags, gt, vis, t_render, imgs = self._views(scene, f, cams, params, rng, t_base, keep_images)
            t0 = time.perf_counter()
            res = run_perception_epoch(wrist=views.get("wrist"), side=views.get("tripod"), third=views.get("third"),
                                       config=self.cfg, policy=WP3_POLICY, dwell=DWELL_OK,
                                       epoch_id=k, temporal_cache=tcache)
            t_wp3 = time.perf_counter() - t0
            sc = score_frame(res, gt, vis)
            row = {"scene_id": scene["scene_id"], "kind": scene["kind"], "family": scene["family"], "frame": k,
                   **{f"f_{kk}": vv for kk, vv in f.items()}, **sc,
                   "render_s": round(t_render, 3), "wp3_s": round(t_wp3, 3),
                   "valid_frac_min": min((d["valid_frac"] or 0.0) for d in diags.values()),
                   "wp3_cfg_hash": self.cfg_hash}
            if keep_images:
                row["_images"] = imgs
                row["_poses"] = [(float(p.xy_m[0]), float(p.xy_m[1]), float(p.z_top_m), float(p.yaw_rad))
                                 for p in res.poses]
                row["_gt"] = gt
            rows.append(row)
        return rows
