#!/usr/bin/env python3
"""P3 v2: Thursday 10 Dec build-sheet chain, frozen WP3 predictions and QR sheets.

30-step one-edit chain (6 -> 12 -> 18 layers) plus 6 anchor towers re-captured at a low and a high wrist
height: 42 bursts. For every burst the simulator renders the three D435 views (P2 sensor model) and runs the
unmodified WP3 epoch; the WP3 output is reduced to per-slot claims by `p3_scoring.extract_claims`, the same
function that will read Thursday's real `/wp3_live/scene_observation` messages.

What changed from v1 (Carbon), and why:
  * v1 copied slot labels from the ground truth ("OBSERVED_EMPTY" when truth said absent, "DISPLACED" when
    truth said pushed) and ignored `slot_occupancies`. Its predictions could not disagree with reality.
    v2 predictions come only from WP3 outputs.
  * WP3 reports facade slots for layers 1-4 only and the top layer from poses. Most v1 edits were on layers
    5-17, where WP3 says nothing. v2 puts most edits on layers 1-4 and the top layer, keeps a few deliberately
    outside coverage, and scores those as NOT_COVERED instead of hiding them.
  * v1 changed the WP3 config (block dims, ROI) for the simulation only. v2 runs `preset_config("printed_jenga")`
    unchanged, as the live run does; measured block dims go into the renderer (the truth) only.
  * v1 parked the wrist camera at 0.34 m above 12- and 18-layer towers. The gripper TCP is 172 mm below the
    flange, so that drives the fingers into the tower. v2 derives every wrist height from a measured
    camera-to-fingertip distance, a clearance, and the wrist MinZ, and refuses unsafe heights.
  * v1 QR codes were about 60 mm wide (about 1.4 px per module at the tripod camera). v2 prints 120 mm vector
    QR codes and checks they decode in a simulated tripod image at the stated holding distance.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PatchCollection
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parent
V3_ROOT = REPO_ROOT / "versions" / "v3"
for _p in (str(STUDY_DIR), str(V3_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wp3_live import ViewInput, configure_single_thread_libs, preset_config, run_perception_epoch  # noqa: E402
from wp3_live.config import config_hash  # noqa: E402
from wp3_live.dwell_gate import DwellStatus  # noqa: E402

from p3_scoring import FACADE_LAYERS, SCORER_VERSION, TowerGeometry, extract_claims, score_claims  # noqa: E402
from qr_iso18004 import encode_qr_matrix, render_and_verify_qr_image  # noqa: E402
from seed_manager import MANIFEST_PATH, generate_and_lock_seeds  # noqa: E402
from sensor_model_p2 import FittedD435Parameters, make_lab_calibrated_cameras, render_d435_rgbd  # noqa: E402

configure_single_thread_libs()

SCHEMA = "ukrmw2027_p3_chain_v2"
D435_BASELINE_M = 0.050
D435_MAX_DISPARITY_PX = 126.0
STACK_CLEARANCE_M = 0.0002
ANCHOR_CHAIN_IDS = ("C01", "C10", "C11", "C20", "C21", "C30")
QR_SIZE_MM = 120.0
QR_HOLD_DISTANCE_M = 0.45
WP3_PRESET = "printed_jenga"
# Link -> optical rotation for a RealSense camera_link (x forward, y left, z up) to an optical frame
# (z forward, x right, y down).
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


# --------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class CaliperBatchStats:
    csv_path: str
    csv_sha256: str
    n_measured_blocks: int
    mean_length_mm: float
    std_length_mm: float
    mean_width_mm: float
    std_width_mm: float
    mean_height_mm: float
    std_height_mm: float
    is_nominal_placeholder: bool


def load_caliper_csv(csv_path: str | Path | None, allow_nominal: bool = False) -> CaliperBatchStats:
    """Parse blocks_caliper.csv (L1,L2,W1,W2,H1,H2 in mm, two repeats per block)."""
    nominal = dict(mean_length_mm=75.0, std_length_mm=0.0, mean_width_mm=25.0, std_width_mm=0.0,
                   mean_height_mm=15.0, std_height_mm=0.0, is_nominal_placeholder=True)
    if csv_path is None:
        if not allow_nominal:
            raise ValueError("--caliper-csv is required to freeze.")
        return CaliperBatchStats(csv_path="NOMINAL_75x25x15", csv_sha256="UNMEASURED", n_measured_blocks=0, **nominal)
    p = Path(csv_path)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    Ls, Ws, Hs = [], [], []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                vals = [float(row[k]) for k in ("L1_mm", "L2_mm", "W1_mm", "W2_mm", "H1_mm", "H2_mm")]
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(v) and v > 5.0 for v in vals):
                Ls.append(0.5 * (vals[0] + vals[1]))
                Ws.append(0.5 * (vals[2] + vals[3]))
                Hs.append(0.5 * (vals[4] + vals[5]))
    if len(Ls) < 15:
        if not allow_nominal:
            raise RuntimeError(f"REFUSED: {p} has {len(Ls)} fully measured blocks; need >= 15 to freeze.")
        return CaliperBatchStats(csv_path=str(p), csv_sha256=sha, n_measured_blocks=len(Ls), **nominal)
    stats = CaliperBatchStats(
        csv_path=str(p), csv_sha256=sha, n_measured_blocks=len(Ls),
        mean_length_mm=round(float(np.mean(Ls)), 3), std_length_mm=round(float(np.std(Ls, ddof=1)), 3),
        mean_width_mm=round(float(np.mean(Ws)), 3), std_width_mm=round(float(np.std(Ws, ddof=1)), 3),
        mean_height_mm=round(float(np.mean(Hs)), 3), std_height_mm=round(float(np.std(Hs, ddof=1)), 3),
        is_nominal_placeholder=False,
    )
    # Unit / column-swap guard: a cm entry or swapped column would silently move every prediction.
    for name, v, lo, hi in (("length", stats.mean_length_mm, 70, 80), ("width", stats.mean_width_mm, 22, 28),
                            ("height", stats.mean_height_mm, 13, 17)):
        if not lo <= v <= hi:
            raise RuntimeError(f"REFUSED: mean block {name} {v:.2f} mm is outside {lo}-{hi} mm; check units/columns.")
    return stats


@dataclass(frozen=True)
class RigLimits:
    """Wrist-height rules. Every field marked in `assumed` is a placeholder that must be measured to freeze."""
    cam_to_fingertip_m: float          # wrist camera depth origin down to the lowest gripper point, vertical
    wrist_depth_fx_px: float           # native depth (IR) fx at the wrist depth resolution, from <cam>/depth/camera_info
    wrist_depth_res: tuple[int, int]
    side_res: tuple[int, int]
    fingertip_clearance_m: float = 0.050
    minz_margin_m: float = 0.050       # primary bursts stay at least this far beyond MinZ
    low_anchor_minz_margin_m: float = 0.010
    primary_floor_m: float = 0.50
    max_wrist_z_m: float = 0.68
    assumed: tuple[str, ...] = ()

    @property
    def wrist_minz_m(self) -> float:
        return self.wrist_depth_fx_px * D435_BASELINE_M / D435_MAX_DISPARITY_PX

    @property
    def gripper_gap_m(self) -> float:
        return self.cam_to_fingertip_m + self.fingertip_clearance_m


def _ceil10mm(z_m: float) -> float:
    return math.ceil(round(z_m * 100.0, 6)) / 100.0


def primary_wrist_z(top_m: float, rig: RigLimits) -> float:
    return _ceil10mm(max(rig.primary_floor_m, top_m + rig.gripper_gap_m, top_m + rig.wrist_minz_m + rig.minz_margin_m))


def low_anchor_wrist_z(top_m: float, rig: RigLimits) -> float:
    return _ceil10mm(max(top_m + rig.gripper_gap_m, top_m + rig.wrist_minz_m + rig.low_anchor_minz_margin_m))


def load_board_tf(path: str | Path | None) -> dict[str, np.ndarray] | None:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("parent") != "jenga_table":
        raise RuntimeError(f"{path}: parent frame is {raw.get('parent')!r}, expected 'jenga_table'.")
    out = {}
    for role in ("wrist", "tripod", "third"):
        T_link = np.asarray(raw["transforms"][f"{role}_link"], dtype=np.float64)
        T_opt = T_link.copy()
        T_opt[:3, :3] = T_link[:3, :3] @ R_LINK_OPTICAL
        out[role] = T_opt
    return out


# --------------------------------------------------------------------------------------------- chain
SLOT_NAMES_ODD = ("tripod side", "centre", "far side")        # odd layers: blocks along X, slots along Y
SLOT_NAMES_EVEN = ("third-cam side", "centre", "far side")   # even layers: blocks along Y, slots along X

# (action, layer, slot, signed push mm). Push sign: + along the block's long axis (table +X on odd layers,
# table +Y on even layers). On even layers -Y is TOWARD the tripod camera, so a negative push sticks out of
# the tripod-facing facade (WP3: DISPLACED) and a positive push sinks into it (WP3: RECESSED if >= 8 mm).
# Coverage tag for the reader: F = facade layers 1-4, T = top layer, N = not reported by WP3.
CHAIN_EDITS: dict[int, list[tuple[str, int, int, float]]] = {
    6: [
        ("INIT", 6, -1, 0.0),
        ("PUSH_TO", 2, 1, -10.0),   # F  even L2 centre sticks out 10 mm toward tripod
        ("PUSH_TO", 6, 0, 10.0),    # T  top block shifted 10 mm
        ("REMOVE", 1, 0, 0.0),      # F  odd L1 tripod-side block removed
        ("PUSH_TO", 4, 2, 10.0),    # F  even L4 far block sinks 10 mm into the facade
        ("PUSH_TO", 5, 1, 10.0),    # N  layer 5 is not reported
        ("PUSH_TO", 4, 0, -5.0),    # F  threshold case: 5 mm protrusion = DISPLACED threshold
        ("REMOVE", 6, 2, 0.0),      # T  top block removed
        ("REMOVE", 4, 1, 0.0),      # F  even L4 centre removed (edges carry the tower)
        ("PUSH_TO", 3, 0, 10.0),    # F  odd L3 tripod-side block slid 10 mm sideways (+X): facade blind case
    ],
    12: [
        ("UP", 12, -1, 0.0),        # L6 back to three flush blocks, then layers 7-12
        ("PUSH_TO", 12, 1, 10.0),   # T
        ("PUSH_TO", 2, 1, 0.0),     # F  L2 centre pushed back flush
        ("REMOVE", 2, 0, 0.0),      # F
        ("PUSH_TO", 9, 2, 10.0),    # N
        ("REMOVE", 12, 0, 0.0),     # T
        ("PUSH_TO", 4, 0, -15.0),   # F  protrusion 5 -> 15 mm
        ("REMOVE", 3, 2, 0.0),      # F  odd far-side block: hidden from the tripod (expect UNKNOWN)
        ("PUSH_TO", 12, 2, -10.0),  # T
        ("PUSH_TO", 1, 2, 10.0),    # F  odd far-side block slid sideways (hidden)
    ],
    18: [
        ("UP", 18, -1, 0.0),        # L12 back to three flush blocks, then layers 13-18
        ("PUSH_TO", 18, 0, 10.0),   # T
        ("PUSH_TO", 2, 2, 10.0),    # F  sinks 10 mm
        ("PUSH_TO", 15, 1, 10.0),   # N
        ("REMOVE", 18, 1, 0.0),     # T
        ("PUSH_TO", 4, 0, 0.0),     # F  pushed back flush
        ("REMOVE", 3, 0, 0.0),      # F  odd L3 now centre-only
        ("PUSH_TO", 18, 2, -15.0),  # T
        ("PUSH_TO", 2, 1, -10.0),   # F  sticks out again
        ("REMOVE", 16, 0, 0.0),     # N
    ],
}


def _full_layers(a: int, b: int) -> dict[int, dict[int, dict[str, Any]]]:
    return {lay: {s: {"present": True, "push_mm": 0.0} for s in (0, 1, 2)} for lay in range(a, b + 1)}


def tower_to_3d_blocks(layers_state: dict[int, dict[int, dict[str, Any]]], cal: CaliperBatchStats) -> list[dict[str, Any]]:
    """Ground-truth boxes in the jenga_table frame. Tower centred on the origin; odd layers along +X."""
    L, W, H = cal.mean_length_mm / 1000.0, cal.mean_width_mm / 1000.0, cal.mean_height_mm / 1000.0
    pitch = W + STACK_CLEARANCE_M
    blocks = []
    for lay in sorted(layers_state):
        odd = lay % 2 == 1
        for slot in (0, 1, 2):
            st = layers_state[lay][slot]
            if not st["present"]:
                continue
            lat, push = (slot - 1) * pitch, float(st["push_mm"]) / 1000.0
            cx, cy = (push, lat) if odd else (lat, push)
            blocks.append({"layer": lay, "slot": slot, "push_mm": float(st["push_mm"]),
                           "cx": round(cx, 6), "cy": round(cy, 6),
                           "z0": round((lay - 1) * H, 6), "z1": round(lay * H, 6),
                           "L": L, "W": W, "H": H, "yaw_rad": 0.0 if odd else math.pi / 2.0})
    return blocks


def verify_tower_stability(layers_state, cal, min_com_margin_mm: float = 6.0) -> tuple[bool, float, str]:
    """Centre-or-both-edges rule below the top, then CoM of everything above each layer inside its footprint."""
    top = max(layers_state)
    for lay in range(1, top):
        s = [layers_state[lay][k]["present"] for k in (0, 1, 2)]
        if not (s[1] or (s[0] and s[2])):
            return False, -999.0, f"layer {lay} needs its centre block or both edge blocks"
    blocks = tower_to_3d_blocks(layers_state, cal)
    worst = 999.0
    for k in range(1, top):
        sup = [b for b in blocks if b["layer"] == k]
        above = [b for b in blocks if b["layer"] > k]
        if not above:
            continue
        xs0, xs1, ys0, ys1 = [], [], [], []
        for b in sup:
            odd = b["layer"] % 2 == 1
            hx, hy = (b["L"] / 2, b["W"] / 2) if odd else (b["W"] / 2, b["L"] / 2)
            xs0.append(b["cx"] - hx); xs1.append(b["cx"] + hx); ys0.append(b["cy"] - hy); ys1.append(b["cy"] + hy)
        cx = float(np.mean([b["cx"] for b in above])); cy = float(np.mean([b["cy"] for b in above]))
        m = 1000.0 * min(cx - min(xs0), max(xs1) - cx, cy - min(ys0), max(ys1) - cy)
        worst = min(worst, m)
        if m < min_com_margin_mm:
            return False, worst, f"CoM margin {m:.1f} mm above layer {k}"
    return True, round(worst, 2), "ok"


def _coverage(layer: int, n_layers: int) -> str:
    if layer == n_layers:
        return "TOP"
    return "FACADE" if layer <= FACADE_LAYERS else "NOT_COVERED"


def _push_instruction(layer: int, slot: int, push_mm: float, prev_mm: float) -> str:
    odd = layer % 2 == 1
    name = (SLOT_NAMES_ODD if odd else SLOT_NAMES_EVEN)[slot]
    if abs(push_mm) < 1e-9:
        return (f"Push L{layer} slot {slot} ({name}) back FLUSH (was {prev_mm:+.0f} mm). "
                f"Depth rod reads 0.0 mm at both ends.")
    if odd:
        where = "+X (away from the third camera)" if push_mm > 0 else "-X (toward the third camera)"
    else:
        where = "+Y: its tripod-facing end SINKS into the facade" if push_mm > 0 else \
                "-Y: its tripod-facing end STICKS OUT toward the tripod"
    return (f"Set L{layer} slot {slot} ({name}) to {abs(push_mm):.0f} mm along {where} "
            f"(was {prev_mm:+.0f} mm). Check with the caliper depth rod against the neighbouring block, +/-0.5 mm.")


def build_chain(cal: CaliperBatchStats, rig: RigLimits) -> list[dict[str, Any]]:
    H = cal.mean_height_mm / 1000.0
    state = _full_layers(1, 6)
    configs: list[dict[str, Any]] = []
    n = 0
    for band in (6, 12, 18):
        for act, lay, slot, push in CHAIN_EDITS[band]:
            n += 1
            cid = f"C{n:02d}"
            if act == "INIT":
                state = _full_layers(1, 6)
                instr, code, cov = "Build an intact 6-layer tower centred on the jenga_table origin mark, layer 1 along +X.", "INIT6", "NONE"
            elif act == "UP":
                prev_top = max(state)
                for s in (0, 1, 2):
                    state[prev_top][s] = {"present": True, "push_mm": 0.0}
                state.update(_full_layers(prev_top + 1, band))
                instr = (f"Make L{prev_top} three flush blocks again (re-place / push back as needed), then stack intact "
                         f"layers {prev_top + 1}-{band}. Do not touch layers 1-{prev_top - 1}.")
                code, cov = f"UP{band}", "NONE"
            elif act == "REMOVE":
                assert state[lay][slot]["present"], f"{cid}: L{lay}S{slot} already absent"
                state[lay][slot] = {"present": False, "push_mm": 0.0}
                name = (SLOT_NAMES_ODD if lay % 2 else SLOT_NAMES_EVEN)[slot]
                instr = f"REMOVE L{lay} slot {slot} ({name}). Put it aside, not back in the tower."
                code, cov = f"REM_L{lay}S{slot}", _coverage(lay, band)
            elif act == "PUSH_TO":
                assert state[lay][slot]["present"], f"{cid}: L{lay}S{slot} absent"
                prev = float(state[lay][slot]["push_mm"])
                assert abs(prev - push) > 1e-9, f"{cid}: no-op push"
                state[lay][slot]["push_mm"] = float(push)
                instr = _push_instruction(lay, slot, push, prev)
                code, cov = f"PSH_L{lay}S{slot}_{int(push):+d}", _coverage(lay, band)
            else:
                raise ValueError(act)
            ok, margin, why = verify_tower_stability(state, cal)
            if not ok:
                raise RuntimeError(f"{cid} unstable: {why}")
            snap = copy.deepcopy(state)
            configs.append({"chain_id": cid, "n_layers": band, "action": act, "edit_layer": lay, "edit_slot": slot,
                            "edit_push_mm": push, "edit_code": code, "edit_coverage": cov, "instruction": instr,
                            "min_com_margin_mm": margin,
                            "layers_state": {str(k): {str(s): v for s, v in d.items()} for k, d in snap.items()},
                            "true_blocks": tower_to_3d_blocks(snap, cal)})

    bursts: list[dict[str, Any]] = []
    for cfg in configs:
        top = cfg["n_layers"] * H
        heights = [("PRIMARY", primary_wrist_z(top, rig))]
        if cfg["chain_id"] in ANCHOR_CHAIN_IDS:
            heights += [("ANCHOR_LOW", low_anchor_wrist_z(top, rig)), ("ANCHOR_HIGH", rig.max_wrist_z_m)]
        for role, z in heights:
            gap = z - top
            if gap + 1e-9 < rig.gripper_gap_m:
                raise RuntimeError(f"{cfg['chain_id']} {role}: fingertip clearance {1000 * (gap - rig.cam_to_fingertip_m):.0f} mm")
            if z > rig.max_wrist_z_m + 1e-9:
                raise RuntimeError(f"{cfg['chain_id']} {role}: wrist z {z:.2f} m above max {rig.max_wrist_z_m:.2f} m")
            idx = len(bursts) + 1
            bursts.append({
                "burst_id": f"B{idx:02d}", "burst_index": idx, "chain_id": cfg["chain_id"], "burst_role": role,
                "n_layers": cfg["n_layers"], "wrist_z_m": round(z, 3), "tower_top_z_m": round(top, 5),
                "wrist_to_top_range_m": round(gap, 5),
                "fingertip_clearance_mm": round(1000 * (gap - rig.cam_to_fingertip_m), 1),
                "wrist_range_minus_minz_mm": round(1000 * (gap - rig.wrist_minz_m), 1),
                "edit_code": cfg["edit_code"], "edit_coverage": cfg["edit_coverage"],
                "instruction": cfg["instruction"] if role == "PRIMARY" else
                f"Do not touch the tower ({cfg['chain_id']}). Move only the wrist camera to z = {z:.2f} m, same XY and orientation.",
                "min_com_margin_mm": cfg["min_com_margin_mm"],
                "layers_state": cfg["layers_state"], "true_blocks": cfg["true_blocks"],
            })
    assert len(bursts) == 42, len(bursts)
    return bursts


# --------------------------------------------------------------------------------------------- simulation
def build_cameras(wrist_z: float, rig: RigLimits, board_tf: dict[str, np.ndarray] | None):
    cams = make_lab_calibrated_cameras(wrist_height_m=wrist_z, wrist_res=rig.wrist_depth_res,
                                       side_res=rig.side_res, include_third=True)
    out = {}
    for role, (cm, intr, T) in cams.items():
        if board_tf is not None:
            T = board_tf[role].copy()
            if role == "wrist":
                T[2, 3] = wrist_z   # park pose = calibration pose with only the height changed
        if role == "wrist":
            intr = replace(intr, fx_ir=float(rig.wrist_depth_fx_px), ir_focal_source="cli_wrist_depth_fx")
        out[role] = (cm, intr, T)
    return out


def epoch_to_observation(res) -> dict[str, Any]:
    """Same field names as wp3_scene_observation_v2.1, so extract_claims reads sim and real alike."""
    return {
        "status": res.status,
        "tracks": [{"state": "MEASURED", "pose_table_m": [float(f.xy_m[0]), float(f.xy_m[1]), float(f.z_center_m)],
                    "z_top_table_rel_m": float(f.z_top_m), "yaw_rad": float(f.yaw_rad)} for f in res.poses],
        "ambiguous_clusters": [{"envelope_xy_m": [float(c.xy_m[0]), float(c.xy_m[1])], "span_mm": list(c.span_mm),
                                "top_z_m": float(c.top_z_m), "reason": c.reason} for c in res.ambiguous_clusters],
        "slot_occupancies": [{"layer": int(s.layer), "slot": int(s.slot), "state": str(s.state),
                              "visibility_ratio_r": s.visibility_ratio_r,
                              "median_depth_delta_mm": s.median_depth_delta_mm} for s in res.slot_occupancies],
    }


def _majority(values: list[str]) -> tuple[str, float]:
    best = max(sorted(set(values)), key=values.count)
    return best, round(values.count(best) / len(values), 3)


def simulate_predictions(bursts, cal, rig, board_tf, params: FittedD435Parameters, base_seed: int, n_seeds: int):
    cfg = preset_config(WP3_PRESET)          # unchanged: the live run uses this preset
    geom = TowerGeometry(block_l_m=cal.mean_length_mm / 1000.0, block_w_m=cal.mean_width_mm / 1000.0,
                         block_h_m=cal.mean_height_mm / 1000.0, pitch_m=cal.mean_width_mm / 1000.0 + STACK_CLEARANCE_M)
    dwell_ok = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")
    cam_cache: dict[float, Any] = {}
    preds = []
    for b in bursts:
        z = float(b["wrist_z_m"])
        if z not in cam_cache:
            cam_cache[z] = build_cameras(z, rig, board_tf)
        cams = cam_cache[z]
        n = int(b["n_layers"])
        runs = []
        for k in range(n_seeds):
            seed = base_seed + int(b["burst_index"]) * 1009 + k * 7919
            rng = np.random.default_rng(seed)
            ts = int(b["burst_index"]) * 1_000_000_000 + k
            views, diags = {}, {}
            for role, (cm, intr, T) in cams.items():
                rgb, dep, dg = render_d435_rgbd(cm, intr, T, b["true_blocks"], params, rng)
                views[role] = ViewInput(role, cm, rgb, dep, T, ts, ts)
                diags[role] = {k2: dg[k2] for k2 in ("min_z_m", "valid_frac") if k2 in dg}
            res = run_perception_epoch(wrist=views["wrist"], side=views["tripod"], third=views["third"], config=cfg,
                                       policy="merged_corroborated", dwell=dwell_ok, epoch_id=int(b["burst_index"]) * 100 + k)
            obs = epoch_to_observation(res)
            claims = extract_claims(obs, n, geom)
            sc = score_claims(claims, b["layers_state"], n)
            runs.append({"seed": seed, "status": res.status, "n_poses": len(res.poses),
                         "n_ambiguous": len(res.ambiguous_clusters), "claims": claims, "score": sc, "diag": diags})
        slots = {}
        for key in runs[0]["score"]["per_slot"]:
            outs = [r["score"]["per_slot"][key] for r in runs]
            claim, c_frac = _majority([str(o.get("claim")) for o in outs])
            outcome, o_frac = _majority([o["outcome"] for o in outs])
            slots[key] = {"truth": outs[0]["truth"], "region": outs[0]["region"], "pred_claim": claim,
                          "pred_claim_agreement": c_frac, "pred_outcome": outcome, "pred_outcome_agreement": o_frac,
                          "wp3_raw": [o.get("wp3_raw") for o in outs] if outs[0]["region"] == "FACADE" else None}
        counts = {}
        for v in slots.values():
            counts[v["pred_outcome"]] = counts.get(v["pred_outcome"], 0) + 1
        preds.append({"burst_id": b["burst_id"], "chain_id": b["chain_id"], "burst_role": b["burst_role"],
                      "n_layers": n, "wrist_z_m": z, "wrist_range_minus_minz_mm": b["wrist_range_minus_minz_mm"],
                      "statuses": [r["status"] for r in runs], "n_poses": [r["n_poses"] for r in runs],
                      "n_ambiguous": [r["n_ambiguous"] for r in runs], "sensor_diag_seed0": runs[0]["diag"],
                      "pred_outcome_counts": counts, "slots": slots})
    return preds, cfg


# --------------------------------------------------------------------------------------------- QR + PDF
def qr_payload(b: dict[str, Any], tag: str) -> str:
    return f"D2P20|{b['burst_id']}|{b['chain_id']}|Z{int(round(b['wrist_z_m'] * 1000))}|{tag}"


def qr_decodes_in_camera(text: str, qr_mm: float, dist_m: float, fx_px: float, rng: np.random.Generator) -> bool:
    """Render the printed QR as a camera would see it (area-resampled, blurred, low contrast, noisy) and decode."""
    import cv2
    mat = encode_qr_matrix(text, quiet_zone=4)
    n = mat.shape[0]
    target = int(round(fx_px * (qr_mm / 1000.0) / dist_m))
    big = np.kron(((1 - mat) * 255).astype(np.uint8), np.ones((12, 12), dtype=np.uint8))
    small = cv2.resize(big, (target, target), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 0.7)
    small = 45.0 + small * (205.0 - 45.0) / 255.0
    canvas = np.full((target + 120, target + 120), 120.0, dtype=np.float32)
    canvas[60:60 + target, 60:60 + target] = small
    canvas += rng.normal(0.0, 5.0, canvas.shape)
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    return decoded == text


def check_qr_readability(payloads: list[str], fx_px: float, seed: int, frames: int = 5) -> dict[str, Any]:
    """Per-frame decode rate, and whether each sheet decodes in at least one of `frames` frames.

    A ~1 s flash at 15 fps gives ~15 frames, so requiring a hit within 5 simulated frames is conservative.
    """
    rng = np.random.default_rng(seed)
    table = {}
    for d in (0.30, 0.45, 0.60, 0.80):
        hits, tries, sheets_ok = 0, 0, 0
        for p in payloads:
            got = False
            for _ in range(frames):
                tries += 1
                if qr_decodes_in_camera(p, QR_SIZE_MM, d, fx_px, rng):
                    hits += 1
                    got = True
            sheets_ok += got
        table[f"{d:.2f}"] = {"per_frame_rate": round(hits / tries, 3), f"sheets_decoded_within_{frames}_frames": sheets_ok}
    at_hold = table[f"{QR_HOLD_DISTANCE_M:.2f}"]
    if at_hold[f"sheets_decoded_within_{frames}_frames"] != len(payloads) or at_hold["per_frame_rate"] < 0.5:
        raise RuntimeError(f"QR not reliably readable at the stated {QR_HOLD_DISTANCE_M} m hold distance: {table}")
    return {"qr_size_mm": QR_SIZE_MM, "fx_px": round(fx_px, 1), "n_sheets": len(payloads), "by_distance_m": table}


def _draw_qr(ax, text: str) -> None:
    render_and_verify_qr_image(text, module_px=8, quiet_zone=4)   # raises if the encoder output does not decode
    mat = encode_qr_matrix(text, quiet_zone=4)
    n = mat.shape[0]
    rects = [mpatches.Rectangle((c, n - 1 - r), 1, 1) for r in range(n) for c in range(n) if mat[r, c]]
    ax.add_collection(PatchCollection(rects, facecolor="black", edgecolor="none", linewidth=0))
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal"); ax.axis("off")


def _setup_page(pdf, cal, rig, meta) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    lines = [
        "THURSDAY 10 DEC - P3 BUILD-SHEET CHAIN (42 bursts)",
        "",
        f"Status: {meta['status']}    Frozen file sha256: {meta['frozen_sha256'][:16]}",
        f"Code commit: {meta['git_commit'][:10]}    Block mean L x W x H: {cal.mean_length_mm:.2f} x {cal.mean_width_mm:.2f} x {cal.mean_height_mm:.2f} mm",
        "",
        "BEFORE THE FIRST BURST",
        "1. Tower base: centre on the jenga_table origin mark taped during Wednesday's calibration.",
        "   Layer 1 blocks run along table +X. WP3 assumes origin (0,0) and yaw 0; an off-centre tower",
        "   invalidates the facade predictions (exclusion rule E1: top-layer centroid > 5 mm off).",
        "2. Do not move the tripod or third camera after Wednesday's calibration. If either moves, stop.",
        "3. Wrist heights on each sheet are the CAMERA depth-origin height. Fingertip height = camera z - "
        f"{1000 * rig.cam_to_fingertip_m:.0f} mm.",
        f"   Every height keeps >= {1000 * rig.fingertip_clearance_m:.0f} mm between fingertips and the tower top.",
        "4. Arm moves only via /twin/motion_request, with a supervisor present and the e-stop in reach.",
        "",
        "EACH BURST",
        "a. Apply the ONE edit on the sheet. Check pushes with the caliper depth rod (+/-0.5 mm).",
        "b. Hands out of all three views. Arm stationary.",
        f"c. Hold the sheet's QR about {100 * QR_HOLD_DISTANCE_M:.0f} cm in front of the TRIPOD camera for ~1 s, then take it away.",
        "d. Record 3 s. The first ~1 s (QR in view) is excluded by rule; the clean 2 s is scored.",
        "e. Phone photo of the tower from the tripod side. Tick the sheet.",
        "",
        "If a block falls or the tower shifts: stop the chain, photo, note the burst ID. Do not rebuild",
        "silently; the remaining bursts are reported as not run.",
        "",
        f"Assumed (not measured) inputs in this pack: {', '.join(rig.assumed) if rig.assumed else 'none'}",
    ]
    y = 0.95
    for i, ln in enumerate(lines):
        fig.text(0.07, y, ln, fontsize=11 if i == 0 else 9, fontweight="bold" if i in (0, 5, 14) else "normal",
                 family="monospace" if i else None, va="top")
        y -= 0.028
    pdf.savefig(fig); plt.close(fig)


def render_build_sheet_pdf(bursts, cal, rig, pdf_path: Path, meta: dict[str, Any], payloads: dict[str, str]) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(pdf_path)) as pdf:
        _setup_page(pdf, cal, rig, meta)
        for b in bursts:
            fig = plt.figure(figsize=(8.27, 11.69))
            col = {"PRIMARY": "#0f172a", "ANCHOR_LOW": "#7c2d12", "ANCHOR_HIGH": "#1e3a8a"}[b["burst_role"]]
            fig.patches.append(mpatches.Rectangle((0.04, 0.935), 0.92, 0.05, transform=fig.transFigure,
                                                  facecolor=col, edgecolor="none"))
            fig.text(0.06, 0.968, f"{b['burst_id']} of B42   {b['chain_id']}   {b['n_layers']} layers   {b['burst_role']}",
                     color="white", fontsize=14, fontweight="bold", va="center")
            fig.text(0.06, 0.946, f"{meta['status']}   wrist camera z = {1000 * b['wrist_z_m']:.0f} mm   "
                     f"fingertips at {1000 * (b['wrist_z_m'] - rig.cam_to_fingertip_m):.0f} mm   tower top {1000 * b['tower_top_z_m']:.0f} mm",
                     color="#e2e8f0", fontsize=8.5, va="center")
            ax_qr = fig.add_axes([45 / 210, 150 / 297, QR_SIZE_MM / 210, QR_SIZE_MM / 297])
            _draw_qr(ax_qr, payloads[b["burst_id"]])
            fig.text(0.5, 146 / 297, payloads[b["burst_id"]], ha="center", fontsize=7, family="monospace", color="#334155")
            wrapped = textwrap.fill(b["instruction"], 92)
            fig.text(0.06, 136 / 297, "ACTION", fontsize=10, fontweight="bold", va="top")
            fig.text(0.06, 130 / 297, wrapped, fontsize=9.5, va="top", family="monospace")

            ax = fig.add_axes([0.10, 0.05, 0.48, 0.31])
            n = int(b["n_layers"])
            ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.4, n + 0.6)
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["slot 0", "slot 1", "slot 2"], fontsize=7)
            ax.set_yticks(range(1, n + 1))
            ax.set_yticklabels([f"L{i}{' F' if i <= FACADE_LAYERS else (' T' if i == n else '')}" for i in range(1, n + 1)],
                               fontsize=6 if n > 12 else 7)
            ax.set_title("Tower state after this step (F = facade layers WP3 reports, T = top)", fontsize=7.5)
            for lay in range(1, n + 1):
                for s in (0, 1, 2):
                    st = b["layers_state"][str(lay)][str(s)]
                    if not st["present"]:
                        ax.add_patch(mpatches.Rectangle((s - 0.42, lay - 0.4), 0.84, 0.8, fill=False, ec="#dc2626", ls="--"))
                        ax.text(s, lay, "OUT", ha="center", va="center", fontsize=6, color="#dc2626")
                    else:
                        pm = float(st["push_mm"])
                        ax.add_patch(mpatches.Rectangle((s - 0.42, lay - 0.4), 0.84, 0.8,
                                                        fc="#fde68a" if pm == 0 else "#7dd3fc", ec="#475569", lw=0.6))
                        if pm:
                            ax.text(s, lay, f"{pm:+.0f}", ha="center", va="center", fontsize=6, fontweight="bold")
            chk = [
                "CHECKS",
                f"[ ] edit applied ({b['edit_code']})",
                "[ ] pushes checked with depth rod",
                "[ ] arm stationary, hands out",
                "[ ] QR shown to tripod ~1 s",
                "[ ] 3 s recorded",
                "[ ] phone photo",
                "",
                f"fingertip clearance {b['fingertip_clearance_mm']:.0f} mm",
                f"wrist range - MinZ {b['wrist_range_minus_minz_mm']:.0f} mm",
                f"CoM margin {b['min_com_margin_mm']:.1f} mm",
                "",
                "bag name / notes:",
                "______________________",
                "______________________",
            ]
            for i, ln in enumerate(chk):
                fig.text(0.63, 0.355 - i * 0.021, ln, fontsize=8.5, fontweight="bold" if i == 0 else "normal", va="top")
            fig.text(0.06, 0.02, f"UKRMW 2027 D2-P20 P3 chain - page {b['burst_index'] + 1} of 43 - frozen sha {meta['frozen_sha256'][:12]}",
                     fontsize=7, color="#64748b")
            pdf.savefig(fig); plt.close(fig)


# --------------------------------------------------------------------------------------------- main
def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True).strip()
    except Exception:
        return "unknown"


ANALYSIS_PLAN = {
    "unit": "slot x burst, over the 30 PRIMARY bursts; anchors are analysed separately as a height series",
    "real_claims": ("per burst: take every /wp3_live/scene_observation in the window [t_qr_last + 0.5 s, t_qr_last + 2.5 s], "
                    "where t_qr_last is the last tripod frame in which this burst's QR decodes; run p3_scoring.extract_claims "
                    "on each; the burst claim per slot is the majority, ties -> abstain."),
    "primary_endpoint": ("simulator fidelity, per variant: fraction of claimed slots where the predicted claim equals the "
                         "real claim (FACADE and TOP), Wilson 95% CI. Both variants are reported; the variant comparison is a "
                         "paired McNemar test on per-slot agreement. Neither variant is chosen before the data."),
    "secondary": ["real outcome counts (correct/abstain/push_error/phantom/dangerous/not_covered) vs predicted counts",
                  "per-region agreement (FACADE, TOP)", "cluster bootstrap over bursts (slots in a burst are not independent)",
                  "Cohen's kappa on claims"],
    "expectation": "agreement >= 0.70; below 0.50 the simulator is not fit to predict WP3 facade/top behaviour",
    "exclusions": {
        "E1": "tower centre > 5 mm from the jenga_table origin (top-layer pose centroid or photo) -> facade claims excluded, reported",
        "E2": "arm moving or dwell not stationary in the window -> burst excluded, reported",
        "E3": "any camera unhealthy in the window -> burst excluded, reported",
        "E4": "tower collapse -> that and later bursts reported as not run",
    },
    "no_change_after_freeze": "scoring code (p3_scoring.py), WP3 code and config, and this plan are fixed at the commit recorded here",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caliper-csv")
    ap.add_argument("--board-tf", help="current_board_tf.json from Wednesday's register_board run")
    ap.add_argument("--wrist-depth-fx", type=float, help="native depth fx (px) from <wrist>/depth/camera_info at the wrist depth resolution")
    ap.add_argument("--cam-to-fingertip-mm", type=float, help="measured vertical distance, wrist camera glass to lowest gripper point, plus 4 mm")
    ap.add_argument("--wrist-res", default="1280x720")
    ap.add_argument("--side-res", default="640x480")
    ap.add_argument("--max-wrist-z", type=float, default=0.68)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--dry-run-preview", action="store_true")
    ap.add_argument("--preview-dir", default="/tmp/preview_thursday_chain_v2")
    ap.add_argument("--limit-bursts", type=int, default=0, help="preview only: simulate the first N bursts")
    args = ap.parse_args()
    if args.freeze == args.dry_run_preview:
        ap.error("give exactly one of --freeze or --dry-run-preview")

    res_w = tuple(int(v) for v in args.wrist_res.split("x"))
    res_s = tuple(int(v) for v in args.side_res.split("x"))
    assumed = []
    if args.freeze:
        missing = [n for n, v in (("--caliper-csv", args.caliper_csv), ("--board-tf", args.board_tf),
                                  ("--wrist-depth-fx", args.wrist_depth_fx), ("--cam-to-fingertip-mm", args.cam_to_fingertip_mm)) if v is None]
        if missing:
            ap.error(f"freeze needs measured inputs: {', '.join(missing)}")
        dirty = _git("status", "--porcelain", "--", "study")
        dirty = "\n".join(l for l in dirty.splitlines() if "results/" not in l and "frozen_chain" not in l)
        if dirty:
            raise SystemExit(f"REFUSED: commit study/ code before freezing, so the predictions are tied to a commit:\n{dirty}")
        if (STUDY_DIR / "frozen_chain_predictions.json").exists():
            raise SystemExit("REFUSED: study/frozen_chain_predictions.json exists. Freezing twice is not allowed.")
    if args.wrist_depth_fx is None:
        args.wrist_depth_fx = {1280: 640.0, 848: 424.0, 640: 384.0, 424: 212.0}.get(res_w[0], 640.0)
        assumed.append(f"wrist_depth_fx={args.wrist_depth_fx:.0f}px (typical)")
    if args.cam_to_fingertip_mm is None:
        args.cam_to_fingertip_mm = 220.0
        assumed.append("cam_to_fingertip=220mm (guess)")
    if args.board_tf is None:
        assumed.append("camera poses = v1 look-at approximations")
    rig = RigLimits(cam_to_fingertip_m=args.cam_to_fingertip_mm / 1000.0, wrist_depth_fx_px=args.wrist_depth_fx,
                    wrist_depth_res=res_w, side_res=res_s, max_wrist_z_m=args.max_wrist_z, assumed=tuple(assumed))

    cal = load_caliper_csv(args.caliper_csv, allow_nominal=not args.freeze)
    if cal.is_nominal_placeholder:
        rig = replace(rig, assumed=rig.assumed + ("block dims nominal 75x25x15",))
    board_tf = load_board_tf(args.board_tf)
    seeds = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else generate_and_lock_seeds()
    chain_seed = int(seeds["p3_thursday_chain"]["seed"])
    fit = json.loads((STUDY_DIR / "results" / "p2_fit_12nov.json").read_text(encoding="utf-8"))
    params = FittedD435Parameters(**fit["fitted_parameters"])

    bursts = build_chain(cal, rig)
    sim_bursts = bursts[: args.limit_bursts] if (args.dry_run_preview and args.limit_bursts) else bursts
    # Two simulator variants, both frozen. The P2 oblique-incidence depth bias uses a hard-coded beta (not fitted on
    # any bag) and alone decides whether flush facade faces read as OCCUPIED or OBSERVED_EMPTY. Thursday's real
    # facade claims decide between the variants; neither is privileged before the data.
    variants = {"P2_as_built": params, "P2_beta0": replace(params, beta_oblique_optical=0.0)}
    t0 = time.perf_counter()
    preds_by_variant, cfg = {}, None
    for vname, vparams in variants.items():
        preds_by_variant[vname], cfg = simulate_predictions(sim_bursts, cal, rig, board_tf, vparams, chain_seed, args.n_seeds)
    sim_s = time.perf_counter() - t0

    tripod_fx = float(build_cameras(0.5, rig, board_tf)["tripod"][0].K_f64[0, 0])
    status = "FROZEN PRE-REGISTERED" if args.freeze else "PREVIEW - NOT FROZEN"
    totals: dict[str, dict[str, dict[str, int]]] = {}
    for vname, preds in preds_by_variant.items():
        tv = totals.setdefault(vname, {})
        for p in preds:
            if p["burst_role"] != "PRIMARY":
                continue
            for v in p["slots"].values():
                r = tv.setdefault(v["region"], {})
                r[v["pred_outcome"]] = r.get(v["pred_outcome"], 0) + 1
    payload = {
        "schema": SCHEMA, "status": status, "frozen": bool(args.freeze),
        "label": "[SYNTHETIC] predictions of WP3 behaviour, to be compared with [REAL] Thursday bursts",
        "git_commit": _git("rev-parse", "HEAD"), "scorer_version": SCORER_VERSION,
        "wp3_preset": WP3_PRESET, "wp3_config_hash": config_hash(cfg),
        "caliper_stats": asdict(cal), "rig_limits": {**asdict(rig), "wrist_minz_m": round(rig.wrist_minz_m, 4)},
        "board_tf": args.board_tf, "p2_fitted_parameters": asdict(params), "p3_chain_seed": chain_seed,
        "n_seeds_per_burst": args.n_seeds, "simulation_seconds": round(sim_s, 1),
        "simulator_variants": {k: {"beta_oblique_optical": v.beta_oblique_optical} for k, v in variants.items()},
        "predicted_outcomes_primary_by_region": totals, "analysis_plan": ANALYSIS_PLAN,
        "bursts": [{k: v for k, v in b.items() if k != "true_blocks"} for b in bursts],
        "predictions": preds_by_variant,
    }
    blob = (json.dumps(payload, indent=1, sort_keys=False) + "\n").encode("utf-8")
    frozen_sha = hashlib.sha256(blob).hexdigest()
    tag = frozen_sha[:8]
    payloads = {b["burst_id"]: qr_payload(b, tag) for b in bursts}
    qr_check = check_qr_readability(list(payloads.values()), tripod_fx, chain_seed)
    meta = {"status": status, "frozen_sha256": frozen_sha, "git_commit": payload["git_commit"]}

    if args.freeze:
        out_json = STUDY_DIR / "frozen_chain_predictions.json"
        out_pdf = STUDY_DIR / "results" / "thursday_10dec_build_sheet_chain_QR.pdf"
    else:
        d = Path(args.preview_dir); d.mkdir(parents=True, exist_ok=True)
        out_json = d / "preview_chain_predictions.json"
        out_pdf = d / "preview_thursday_chain_QR.pdf"
    out_json.write_bytes(blob)
    (out_json.parent / (out_json.name + ".sha256")).write_text(f"{frozen_sha}  {out_json.name}\n", encoding="utf-8")
    render_build_sheet_pdf(bursts, cal, rig, out_pdf, meta, payloads)
    summary = {"status": status, "json": str(out_json), "sha256": frozen_sha, "pdf": str(out_pdf),
               "simulated_bursts": len(sim_bursts), "simulation_seconds": round(sim_s, 1), "qr_check": qr_check,
               "assumed": list(rig.assumed), "wrist_minz_m": round(rig.wrist_minz_m, 4),
               "wrist_heights": sorted({(b["burst_role"], b["n_layers"], b["wrist_z_m"]) for b in bursts}),
               "predicted_outcomes_primary_by_region": totals}
    (out_json.parent / "p3_chain_run_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
