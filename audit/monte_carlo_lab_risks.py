#!/usr/bin/env python3
"""Pre-lab Monte Carlo: three lab risks quantified against the REAL WP3 code (no re-implementation where it matters).

  (a) dz_board    Uncompensated checkerboard / backing-board thickness (1-6 mm) shifts jenga_table z=0 up by dz.
                  Drives the real `wp3_live.calib_check.TablePlaneCheck.check` on ray-cast synthetic depth (ideal
                  and with the oblique-camera plane tilt seen on 12/26 Nov), then propagates dz into the
                  `Z <= 2 mm` requirement, the twin's grasp fingertip-to-table clearance and place-on-block press-in.
  (b) wrist_only  Arm occlusion leaves only the wrist view. Drives the real `proposals._evaluate_depth_cues_only`
                  on synthetic seam height profiles to get P(depth_step_ok) for a flush pair, which is the only way
                  `merged_corroborated` can still split it with no side view (policies.py:272-282,
                  proposals.py:597). Then simulates the tracker timeline (occlusion_hold_s -> STALE, retire after
                  hidden_retire_max_s) over sampled occlusion durations.
  (c) yaw_flip    Real `proposals.fold_yaw_rad` and `fusion_tracker.symmetry_yaw_diff_rad` near the +-90 deg fold
                  boundary (a Jenga layer laid across the row axis sits exactly on it). Counts successive-read jumps
                  in the commanded wrist yaw of the twin's fold (pick_place_sim.py:325) and false slot misalignment
                  for 45 mm cubes under the twin's 180-deg-only `target_slots.yaw_diff_180_deg`.

Everything that is an assumption (noise levels, occlusion durations) is a CLI parameter, recorded in the output JSON.

  python3 audit/monte_carlo_lab_risks.py                      # full run -> audit/mc_results/
  python3 audit/monte_carlo_lab_risks.py --quick              # ~10 s smoke run
  python3 audit/monte_carlo_lab_risks.py --wp3 <engr7001-perception>/versions/v3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_WP3 = HERE.parent / 'versions' / 'v3'


def load_wp3(wp3_dir: Path | str | None = None):
    """Import the real WP3 modules from versions/v3 (pure Python + NumPy + OpenCV, no ROS)."""
    root = Path(wp3_dir or os.environ.get('WP3_V3_DIR') or DEFAULT_WP3).resolve()
    if not (root / 'wp3_live' / 'calib_check.py').is_file():
        raise FileNotFoundError(f'WP3 versions/v3 not found at {root}')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from wp3_live import calib_check, config, fusion_tracker, proposals  # noqa: E402
    return {'root': root, 'calib_check': calib_check, 'config': config, 'fusion_tracker': fusion_tracker,
            'proposals': proposals}


# --------------------------------------------------------------------------------------------- shared models
@dataclass
class StereoModel:
    """D435/D435i-class active stereo: sigma_z = z^2 * subpix / (f * b)."""
    fx_px: float = 425.0      # 848x480 depth stream
    baseline_m: float = 0.050
    subpixel: float = 0.08

    def sigma_z(self, z_m):
        z = np.asarray(z_m, dtype=np.float64)
        return z * z * self.subpixel / (self.fx_px * self.baseline_m)


def look_at_T_table_cam(cam_xyz, target_xyz=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 camera(optical: x right, y down, z forward) -> table transform for a camera looking at target."""
    c = np.asarray(cam_xyz, dtype=np.float64)
    z = np.asarray(target_xyz, dtype=np.float64) - c
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = c
    return T


def rays_grid(w: int, h: int, fx: float, fy: float) -> np.ndarray:
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return np.stack([(u - w / 2.0) / fx, (v - h / 2.0) / fy, np.ones_like(u)], axis=-1).astype(np.float32)


def rotation_about(axis, angle_rad) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1 - math.cos(angle_rad)) * K @ K


# --------------------------------------------------------------------------------------- (a) dz_board
@dataclass
class DzBoardParams:
    dz_mm: tuple = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    trials: int = 120
    img_w: int = 848
    img_h: int = 480
    cam_dist_m: tuple = (0.55, 0.95)          # tripod / third range to the workspace reference point
    cam_elev_deg: tuple = (30.0, 60.0)        # oblique cameras
    oblique_tilt_deg: tuple = (0.0, 5.0)      # lab_oblique scenario: 12 Nov tripod plane tilt 4.6-4.9 deg
    wp3_z_sigma_mm: float = 1.0               # per-block z noise of a WP3 fit (assumption)
    block_h_mm: float = 15.0                  # printed block height (config.BlockSpec.height_m)
    grasp_z_offset_mm: float = 5.0            # twin pick_place_sim.py:51 GRASP_Z_OFFSET
    place_margin_mm: float = 1.0              # twin pick_place_sim.py:63 (+ bs.Z_MARGIN 1 mm)
    min_clearance_mm: float = 1.5             # twin etee_hold.py MIN_CLEARANCE
    z_req_mm: float = 2.0                     # requirement Z <= 2 mm


def synth_table_depth(T_true: np.ndarray, rays: np.ndarray, stereo: StereoModel, rng, tilt_rad: float,
                      tilt_axis, ref_xyz=(0.0, 0.0, 0.0)) -> np.ndarray:
    """uint16 depth (mm) of the TRUE table plane z=0, with stereo noise and an optional plane tilt about ref."""
    R, t = T_true[:3, :3], T_true[:3, 3]
    n_cam = R[2, :]                                 # table normal expressed in camera coords
    d_cam = t[2]                                    # camera height above table
    denom = rays.reshape(-1, 3).astype(np.float64) @ n_cam
    with np.errstate(divide='ignore', invalid='ignore'):
        z = -d_cam / denom
    z[~np.isfinite(z) | (z <= 0)] = 0.0
    if tilt_rad:
        # Oblique-camera bias: the observed plane is the true plane tilted about the reference point.
        Rt = rotation_about(tilt_axis, tilt_rad)
        ref = np.asarray(ref_xyz, dtype=np.float64)
        n_tilt = Rt @ np.array([0.0, 0.0, 1.0])
        # intersect each ray with the tilted plane through ref
        o = t
        dirs = rays.reshape(-1, 3).astype(np.float64) @ R.T
        with np.errstate(divide='ignore', invalid='ignore'):
            s = ((ref - o) @ n_tilt) / (dirs @ n_tilt)
        s[~np.isfinite(s) | (s <= 0)] = 0.0
        z = s                                        # rays have z=1, so the ray parameter is the depth
    noise = rng.normal(0.0, 1.0, z.shape) * stereo.sigma_z(z)
    z_meas = np.where(z > 0, z + noise, 0.0)
    return np.clip(np.rint(z_meas * 1000.0), 0, 65535).astype(np.uint16).reshape(rays.shape[:2])


def run_dz_board(wp3, p: DzBoardParams, rng, stereo: StereoModel) -> dict:
    check = wp3['calib_check'].TablePlaneCheck()
    rays = rays_grid(p.img_w, p.img_h, stereo.fx_px, stereo.fx_px)
    out = {'params': asdict(p), 'stereo': asdict(stereo),
           'table_plane_check': {'max_offset_mm': check.max_offset_mm, 'warn_offset_mm': check.warn_offset_mm,
                                 'max_angle_deg': check.max_angle_deg, 'warn_angle_deg': check.warn_angle_deg},
           'scenarios': {}}
    for scen, tilt_rng in (('ideal', (0.0, 0.0)), ('lab_oblique', p.oblique_tilt_deg)):
        rows = []
        for dz in p.dz_mm:
            counts = {'ok': 0, 'suspect': 0, 'mismatch': 0, 'unverified': 0}
            offs, angs = [], []
            for _ in range(p.trials):
                dist = rng.uniform(*p.cam_dist_m)
                el = math.radians(rng.uniform(*p.cam_elev_deg))
                az = rng.uniform(0, 2 * math.pi)
                cam = (dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el))
                T_true = look_at_T_table_cam(cam)
                tilt = math.radians(rng.uniform(*tilt_rng))
                axis = (math.cos(rng.uniform(0, math.pi)), math.sin(rng.uniform(0, math.pi)), 0.0)
                depth = synth_table_depth(T_true, rays, stereo, rng, tilt, axis)
                # Uncompensated board: the calibration's z=0 is the board top, dz ABOVE the real table.
                T_cal = T_true.copy()
                T_cal[2, 3] -= dz / 1000.0
                res = check.check(depth, rays, 0.001, T_cal)
                counts[res.status] += 1
                if np.isfinite(res.offset_mm):
                    offs.append(res.offset_mm)
                if np.isfinite(res.angle_deg):
                    angs.append(res.angle_deg)
            n = float(p.trials)
            rows.append({
                'dz_mm': dz,
                'p_ok': counts['ok'] / n, 'p_suspect': counts['suspect'] / n, 'p_mismatch': counts['mismatch'] / n,
                'p_unverified': counts['unverified'] / n,
                'p_flagged_any': (counts['suspect'] + counts['mismatch']) / n,
                'offset_mm_p50': float(np.median(offs)) if offs else None,
                'offset_mm_p95': float(np.percentile(offs, 95)) if offs else None,
                'angle_deg_p50': float(np.median(angs)) if angs else None,
            })
        out['scenarios'][scen] = rows

    # Downstream z effects (closed form + sampled WP3 z noise)
    n = max(20000, p.trials * 200)
    zrows = []
    for dz in p.dz_mm:
        e = -dz + rng.normal(0.0, p.wp3_z_sigma_mm, n)              # reported - true block z (mm)
        grasp_clear = p.block_h_mm / 2.0 + p.grasp_z_offset_mm + e    # closed fingertip height above real table
        press_in = -(p.place_margin_mm + e)                           # >0: held block pushed into the support
        zrows.append({
            'dz_mm': dz,
            'z_error_mm_p50': float(np.median(np.abs(e))),
            'p_violates_Z_req': float(np.mean(np.abs(e) > p.z_req_mm)),
            'grasp_fingertip_clearance_mm_p05': float(np.percentile(grasp_clear, 5)),
            'p_grasp_below_min_clearance': float(np.mean(grasp_clear < p.min_clearance_mm)),
            'p_place_press_in': float(np.mean(press_in > 0.0)),
            'place_press_in_mm_p95': float(max(0.0, np.percentile(press_in, 95))),
        })
    out['z_effects'] = zrows
    return out


# ------------------------------------------------------------------------------------ (b) wrist_only
@dataclass
class WristOnlyParams:
    dh_mm: tuple = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
    wrist_range_m: tuple = (0.25, 0.45)
    seam_len_m: float = 0.025                 # flush long edges of two 75x25 blocks side by side share 75 mm,
    cell_m: float = 0.002                     # but WP3 samples cut flanks on its 2 mm grid; use one block width
    trials: int = 400
    block_height_sigma_mm: float = 0.15       # printed-block height scatter within one layer (assumption)
    occl_median_s: float = 4.0                # arm-occlusion duration, lognormal (assumption: teleop reach-in)
    occl_sigma_log: float = 0.9
    occl_samples: int = 50000
    same_layer_fraction: float = 0.8          # flush pairs that are same-layer neighbours (assumption)


def seam_heights(rng, th, dh_m: float, sigma_z: float, p: WristOnlyParams):
    """Synthetic top-surface heights across a flush seam on WP3's 2 mm grid (signed distance to the cut)."""
    xs = np.arange(-th.flank_outer_m - 0.004, th.flank_outer_m + 0.004 + 1e-9, p.cell_m)
    ys = np.arange(0.0, p.seam_len_m, p.cell_m)
    D, _ = np.meshgrid(xs, ys)
    dist = D.ravel()
    h_left = 0.015 + rng.normal(0.0, p.block_height_sigma_mm / 1000.0)
    h_right = h_left + dh_m
    heights = np.where(dist < 0.0, h_left, h_right) + rng.normal(0.0, sigma_z, dist.shape)
    return heights.astype(np.float64), dist.astype(np.float64)


def run_wrist_only(wp3, p: WristOnlyParams, rng, stereo: StereoModel) -> dict:
    cfgmod, prop = wp3['config'], wp3['proposals']
    th = cfgmod.PolicyThresholds()
    rc = cfgmod.RuntimeConfig()
    rows = []
    for dh in p.dh_mm:
        ok = 0
        for _ in range(p.trials):
            z = rng.uniform(*p.wrist_range_m)
            sz = float(stereo.sigma_z(z))
            heights, dist = seam_heights(rng, th, dh / 1000.0, sz, p)
            _, _, _, step_ok, _ = prop._evaluate_depth_cues_only(heights, dist, th)
            ok += bool(step_ok)
        rows.append({'dh_mm': dh, 'p_depth_step_ok': ok / p.trials})
    p_split_same_layer = rows[0]['p_depth_step_ok']
    # Tracker timeline for the blocks of an unresolved pair: no matching detection while occluded.
    dur = rng.lognormal(math.log(p.occl_median_s), p.occl_sigma_log, p.occl_samples)
    hold = th.occlusion_hold_s
    retire = rc.hidden_retire_max_s if rc.retire_on_observed_free else th.retire_s
    p_unresolved = p.same_layer_fraction * (1.0 - p_split_same_layer)
    timeline = {
        'occlusion_hold_s': hold, 'retire_after_s': retire,
        'retire_on_observed_free': rc.retire_on_observed_free,
        'occlusion_s_p50': float(np.median(dur)), 'occlusion_s_p95': float(np.percentile(dur, 95)),
        'p_pair_unresolved_wrist_only': p_unresolved,
        'p_track_STALE': float(p_unresolved * np.mean(dur > hold)),
        'p_track_STALE_ge_10s': float(p_unresolved * np.mean(dur > 10.0)),
        'p_track_retired': float(p_unresolved * np.mean(dur > retire)),
        'expected_stale_seconds_per_occlusion': float(p_unresolved * np.mean(np.clip(dur - hold, 0, None))),
    }
    return {'params': asdict(p), 'thresholds': {'depth_step_min_m': th.depth_step_min_m,
                                                'face_step_min_m': th.face_step_min_m,
                                                'flank_inner_m': th.flank_inner_m,
                                                'flank_outer_m': th.flank_outer_m},
            'depth_step_vs_dh': rows, 'tracker': timeline}


# --------------------------------------------------------------------------------------- (c) yaw_flip
@dataclass
class YawFlipParams:
    delta_deg: tuple = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)   # true yaw distance from the fold boundary
    sigma_deg: tuple = (0.5, 1.0, 2.0)                        # per-epoch WP3 yaw noise
    reads: int = 4000
    assoc_gate_deg: float = 30.0                              # config.PolicyThresholds.assoc_gate_yaw_deg
    slot_tol_deg: float = 2.0                                 # target_slots.check_slot_alignment yaw_tol_deg


def twin_pick_fold_deg(yaw_deg):
    """Twin pick_place_sim.py:325: `byaw = ((byaw + 90.0) % 180.0) - 90.0`."""
    return ((np.asarray(yaw_deg, dtype=np.float64) + 90.0) % 180.0) - 90.0


def twin_yaw_diff_180_deg(a, b):
    """Twin target_slots.py:14-15 `yaw_diff_180_deg` (vectorised copy, checked against the source in the tests)."""
    return np.abs(((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) + 90.0) % 180.0) - 90.0)


def run_yaw_flip(wp3, p: YawFlipParams, rng) -> dict:
    prop, ft = wp3['proposals'], wp3['fusion_tracker']
    fold = np.vectorize(lambda y: prop.fold_yaw_rad(float(y), 0.0, False))
    fold_sq = np.vectorize(lambda y: prop.fold_yaw_rad(float(y), 0.0, True))
    symdiff = np.vectorize(lambda a, b: ft.symmetry_yaw_diff_rad(float(a), float(b), False))
    rows = []
    for sig in p.sigma_deg:
        for dl in p.delta_deg:
            true_deg = 90.0 - dl                        # a Jenga block laid across the row axis: delta = 0
            meas = np.radians(true_deg + rng.normal(0.0, sig, p.reads))
            wp3_yaw = np.degrees(fold(meas))           # what /wp3_live publishes in yaw_rad
            cmd = twin_pick_fold_deg(wp3_yaw)          # twin's commanded block yaw
            jump = np.abs(np.diff(cmd))
            naive = np.abs(np.diff(wp3_yaw))
            sym = np.degrees(symdiff(np.radians(wp3_yaw[1:]), np.radians(wp3_yaw[:-1])))
            rows.append({
                'sigma_deg': sig, 'delta_from_boundary_deg': dl,
                'p_wp3_yaw_sign_flip_between_reads': float(np.mean(naive > 90.0)),
                'p_twin_cmd_yaw_jump_gt_90deg': float(np.mean(jump > 90.0)),
                'twin_cmd_yaw_jump_deg_max': float(jump.max()),
                'p_tracker_assoc_rejects_on_yaw': float(np.mean(sym > p.assoc_gate_deg)),
            })
    # 45 mm cubes (square symmetry): WP3 folds at 90 deg, the twin's slot check only knows 180 deg.
    cube = []
    for sig in p.sigma_deg:
        for true_deg in (0.0, 44.0, 45.0, 90.0):
            meas = np.radians(true_deg + rng.normal(0.0, sig, p.reads))
            wp3_yaw = np.degrees(fold_sq(meas))
            mis = twin_yaw_diff_180_deg(wp3_yaw, 0.0) > p.slot_tol_deg
            # the cube is physically aligned with a 0-deg slot when true yaw is a multiple of 90 deg
            physically_aligned = abs(((true_deg + 45.0) % 90.0) - 45.0) <= p.slot_tol_deg
            cube.append({'sigma_deg': sig, 'true_yaw_deg': true_deg, 'physically_aligned': physically_aligned,
                         'p_twin_slot_reports_misaligned': float(np.mean(mis))})
    return {'params': asdict(p), 'rect_block_near_fold': rows, 'cube_slot_alignment': cube}


# ------------------------------------------------------------------------------------------------ runner
def git_sha(path: Path) -> str | None:
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def run_all(wp3_dir=None, *, seed: int = 7001, quick: bool = False) -> dict:
    wp3 = load_wp3(wp3_dir)
    stereo = StereoModel()
    rng = np.random.default_rng(seed)
    pa, pb, pc = DzBoardParams(), WristOnlyParams(), YawFlipParams()
    if quick:
        pa.trials, pa.dz_mm = 12, (0.0, 3.0, 6.0, 15.0)
        pb.trials, pb.dh_mm, pb.occl_samples = 60, (0.0, 1.0, 3.0), 5000
        pc.reads, pc.delta_deg = 600, (0.0, 2.0, 10.0)
    t0 = time.perf_counter()
    res = {
        'meta': {'seed': seed, 'quick': quick, 'wp3_root': str(wp3['root']), 'wp3_commit': git_sha(wp3['root']),
                 'python': platform.python_version(), 'numpy': np.__version__},
        'dz_board': run_dz_board(wp3, pa, rng, stereo),
        'wrist_only': run_wrist_only(wp3, pb, rng, stereo),
        'yaw_flip': run_yaw_flip(wp3, pc, rng),
    }
    res['meta']['runtime_s'] = round(time.perf_counter() - t0, 2)
    return res


def _pct(v):
    return '-' if v is None else f'{100.0 * v:.1f} %'


def summary_markdown(r: dict) -> str:
    L = [f"# Monte Carlo lab-risk results (seed {r['meta']['seed']}, WP3 `{r['meta']['wp3_commit']}`)", '',
         'Generated by `audit/monte_carlo_lab_risks.py`. Raw numbers: `monte_carlo_lab_risks.json`.', '',
         '## (a) Uncompensated board thickness `dz_board`', '',
         '`TablePlaneCheck.check` (real code) on ray-cast depth of the true table, calibration z=0 raised by dz.', '']
    for scen, rows in r['dz_board']['scenarios'].items():
        L += [f'**{scen}**', '', '| dz (mm) | ok | suspect | mismatch | offset p50 (mm) | angle p50 (deg) |',
              '|---|---|---|---|---|---|']
        for x in rows:
            L.append(f"| {x['dz_mm']:g} | {_pct(x['p_ok'])} | {_pct(x['p_suspect'])} | {_pct(x['p_mismatch'])} | "
                     f"{x['offset_mm_p50']:.2f} | {x['angle_deg_p50']:.2f} |")
        L.append('')
    L += ['Downstream z effects (WP3 block z noise sigma '
          f"{r['dz_board']['params']['wp3_z_sigma_mm']} mm):", '',
          '| dz (mm) | P(abs z err > 2 mm) | grasp clearance p05 (mm) | P(grasp < 1.5 mm) | P(place press-in) | press-in p95 (mm) |',
          '|---|---|---|---|---|---|']
    for x in r['dz_board']['z_effects']:
        L.append(f"| {x['dz_mm']:g} | {_pct(x['p_violates_Z_req'])} | {x['grasp_fingertip_clearance_mm_p05']:.2f} | "
                 f"{_pct(x['p_grasp_below_min_clearance'])} | {_pct(x['p_place_press_in'])} | "
                 f"{x['place_press_in_mm_p95']:.2f} |")
    w = r['wrist_only']
    L += ['', '## (b) `merged_corroborated` with only the wrist view', '',
          'P(depth_step_ok) from the real `_evaluate_depth_cues_only` across a flush seam (wrist range '
          f"{w['params']['wrist_range_m'][0]}-{w['params']['wrist_range_m'][1]} m):", '',
          '| height step (mm) | P(split allowed) |', '|---|---|']
    for x in w['depth_step_vs_dh']:
        L.append(f"| {x['dh_mm']:g} | {_pct(x['p_depth_step_ok'])} |")
    t = w['tracker']
    L += ['', f"Tracker (occlusion lognormal p50 {t['occlusion_s_p50']:.1f} s, p95 {t['occlusion_s_p95']:.1f} s; "
          f"STALE after {t['occlusion_hold_s']} s, retire after {t['retire_after_s']} s):", '',
          f"- P(pair unresolved, wrist only): {_pct(t['p_pair_unresolved_wrist_only'])}",
          f"- P(track goes STALE): {_pct(t['p_track_STALE'])}; STALE >= 10 s: {_pct(t['p_track_STALE_ge_10s'])}",
          f"- P(track retired during the occlusion): {_pct(t['p_track_retired'])}",
          f"- Expected STALE seconds per occlusion: {t['expected_stale_seconds_per_occlusion']:.2f} s", '',
          '## (c) 180-deg yaw fold near the boundary', '',
          '| sigma (deg) | dist. to fold (deg) | P(WP3 yaw sign flip) | P(twin cmd jump > 90 deg) | max jump (deg) | P(tracker assoc reject) |',
          '|---|---|---|---|---|---|']
    for x in r['yaw_flip']['rect_block_near_fold']:
        L.append(f"| {x['sigma_deg']:g} | {x['delta_from_boundary_deg']:g} | "
                 f"{_pct(x['p_wp3_yaw_sign_flip_between_reads'])} | {_pct(x['p_twin_cmd_yaw_jump_gt_90deg'])} | "
                 f"{x['twin_cmd_yaw_jump_deg_max']:.1f} | {_pct(x['p_tracker_assoc_rejects_on_yaw'])} |")
    L += ['', '45 mm cubes vs a 0-deg slot (twin `yaw_diff_180_deg`):', '',
          '| sigma (deg) | true yaw (deg) | physically aligned | P(slot says misaligned) |', '|---|---|---|---|']
    for x in r['yaw_flip']['cube_slot_alignment']:
        L.append(f"| {x['sigma_deg']:g} | {x['true_yaw_deg']:g} | {x['physically_aligned']} | "
                 f"{_pct(x['p_twin_slot_reports_misaligned'])} |")
    L += ['', f"Runtime {r['meta']['runtime_s']} s, Python {r['meta']['python']}, NumPy {r['meta']['numpy']}.", '']
    return '\n'.join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wp3', default=None, help='engr7001-perception versions/v3 (default: this repo)')
    ap.add_argument('--seed', type=int, default=7001)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=str(HERE / 'mc_results'))
    a = ap.parse_args(argv)
    r = run_all(a.wp3, seed=a.seed, quick=a.quick)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'monte_carlo_lab_risks.json').write_text(json.dumps(r, indent=1) + '\n')
    (out / 'MONTE_CARLO_RESULTS.md').write_text(summary_markdown(r))
    print(summary_markdown(r))
    return 0


if __name__ == '__main__':
    sys.exit(main())
