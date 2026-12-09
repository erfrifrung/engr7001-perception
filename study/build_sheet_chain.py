#!/usr/bin/env python3
"""P3: 42-Burst Incremental 1-Edit Jenga Build-Sheet Chain, QR PDF Generator & Pre-Registered Prediction Freezer.

Thursday 10 Dec Design (42 bursts, single monotonic build pass — zero tower teardowns):
- 30-step continuous 1-edit chain (`C01..C30`) @ primary wrist height `0.50 m`:
  - `C01..C10`: 6-layer tower (intact C01 + 9 single-block edits: safe removals or +5/+10/+15 mm pushes)
  - `C11..C20`: stack intact layers 7..12 onto C10, then 9 single-block edits
  - `C21..C30`: stack intact layers 13..18 onto C20, then 9 single-block edits
- + 6 anchor towers (`C01, C10, C11, C20, C21, C30`) repeated @ `0.34 m` (near/inside D435 720p MinZ)
  and `0.68 m` (high wrist) = 12 multi-height envelope anchor bursts -> 42 total 2-second bursts.

Scientific Guardrail:
- `--freeze` REQUIRES a populated `--caliper-csv` (>= 15 measured blocks from Wed 9 Dec evening lab) before
  writing `study/frozen_chain_predictions.json` and the final Thursday QR PDF.
- `--dry-run-preview` verifies all 42 steps, structural/CoM stability, OpenCV QR decoding, PDF rendering,
  and WP3 simulation into `/tmp/preview_thursday_chain` without prematurely freezing predictions.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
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
from wp3_live.config import BlockSpec  # noqa: E402
from wp3_live.dwell_gate import DwellStatus  # noqa: E402

from qr_iso18004 import render_and_verify_qr_image  # noqa: E402
from seed_manager import generate_and_lock_seeds, MANIFEST_PATH  # noqa: E402
from sensor_model_p2 import (  # noqa: E402
    FittedD435Parameters,
    make_lab_calibrated_cameras,
    render_d435_rgbd,
)

configure_single_thread_libs()

PRIMARY_WRIST_Z_M = 0.500
ANCHOR_LOW_WRIST_Z_M = 0.340
ANCHOR_HIGH_WRIST_Z_M = 0.680
ANCHOR_CHAIN_IDS = ("C01", "C10", "C11", "C20", "C21", "C30")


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
    """Parse blocks_caliper.csv (2x flat-face repeats L1,L2,W1,W2,H1,H2 in mm)."""
    if csv_path is None:
        if not allow_nominal:
            raise ValueError("--caliper-csv is required for freezing Thursday predictions.")
        return CaliperBatchStats(
            csv_path="NOMINAL_PLACEHOLDER_75x25x15",
            csv_sha256="UNMEASURED_NOMINAL",
            n_measured_blocks=0,
            mean_length_mm=75.0, std_length_mm=0.0,
            mean_width_mm=25.0, std_width_mm=0.0,
            mean_height_mm=15.0, std_height_mm=0.0,
            is_nominal_placeholder=True,
        )

    p = Path(csv_path)
    raw_bytes = p.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    Ls, Ws, Hs = [], [], []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                vals = [float(row[k]) for k in ("L1_mm", "L2_mm", "W1_mm", "W2_mm", "H1_mm", "H2_mm") if str(row.get(k, "")).strip() != ""]
            except ValueError:
                continue
            if len(vals) == 6 and all(v > 5.0 and math.isfinite(v) for v in vals):
                Ls.append(0.5 * (vals[0] + vals[1]))
                Ws.append(0.5 * (vals[2] + vals[3]))
                Hs.append(0.5 * (vals[4] + vals[5]))

    if len(Ls) < 15:
        if not allow_nominal:
            raise RuntimeError(
                f"GUARDRAIL REFUSAL: {p} contains only {len(Ls)} measured blocks (need >= 15 measured Amazon Jenga blocks "
                f"from Wed 9 Dec evening lab before freezing study/frozen_chain_predictions.json)."
            )
        return CaliperBatchStats(
            csv_path=str(p),
            csv_sha256=sha,
            n_measured_blocks=len(Ls),
            mean_length_mm=75.0, std_length_mm=0.0,
            mean_width_mm=25.0, std_width_mm=0.0,
            mean_height_mm=15.0, std_height_mm=0.0,
            is_nominal_placeholder=True,
        )

    return CaliperBatchStats(
        csv_path=str(p),
        csv_sha256=sha,
        n_measured_blocks=len(Ls),
        mean_length_mm=round(float(np.mean(Ls)), 3),
        std_length_mm=round(float(np.std(Ls, ddof=1)), 3),
        mean_width_mm=round(float(np.mean(Ws)), 3),
        std_width_mm=round(float(np.std(Ws, ddof=1)), 3),
        mean_height_mm=round(float(np.mean(Hs)), 3),
        std_height_mm=round(float(np.std(Hs, ddof=1)), 3),
        is_nominal_placeholder=False,
    )


def _new_full_layers(start_layer: int, end_layer: int) -> dict[int, dict[int, dict[str, Any]]]:
    """Layers 1..N; each layer has slots 0 (-W), 1 (0), 2 (+W). Odd layers yaw=0 deg, even layers yaw=90 deg."""
    layers: dict[int, dict[int, dict[str, Any]]] = {}
    for lay in range(start_layer, end_layer + 1):
        layers[lay] = {
            s: {"present": True, "push_mm": 0.0}
            for s in (0, 1, 2)
        }
    return layers


def tower_to_3d_blocks(
    layers_state: dict[int, dict[int, dict[str, Any]]],
    cal: CaliperBatchStats,
) -> list[dict[str, Any]]:
    """Convert logical slot state into 3D block boxes in `jenga_table` frame (metres)."""
    L = cal.mean_length_mm / 1000.0
    W = cal.mean_width_mm / 1000.0
    H = cal.mean_height_mm / 1000.0
    pitch = W + 0.0002  # 0.2 mm real-world stacking clearance between adjacent wooden blocks
    blocks: list[dict[str, Any]] = []

    for lay in sorted(layers_state.keys()):
        z0 = (lay - 1) * H
        z1 = lay * H
        odd = (lay % 2 == 1)
        yaw_rad = 0.0 if odd else (math.pi / 2.0)
        # Push direction: along block's major length axis (+X for odd layers, +Y for even layers)
        for slot in (0, 1, 2):
            st = layers_state[lay][slot]
            if not st["present"]:
                continue
            offset_lat = (slot - 1) * pitch
            push_m = float(st["push_mm"]) / 1000.0
            if odd:
                # Major axis along X, slots offset along Y
                cx = push_m
                cy = offset_lat
            else:
                # Major axis along Y, slots offset along X
                cx = offset_lat
                cy = push_m
            blocks.append({
                "layer": lay,
                "slot": slot,
                "push_mm": float(st["push_mm"]),
                "cx": round(cx, 6),
                "cy": round(cy, 6),
                "z0": round(z0, 6),
                "z1": round(z1, 6),
                "L": round(L, 6),
                "W": round(W, 6),
                "H": round(H, 6),
                "yaw_rad": yaw_rad,
                "yaw_deg": 0.0 if odd else 90.0,
            })
    return blocks


def verify_tower_stability(
    layers_state: dict[int, dict[int, dict[str, Any]]],
    cal: CaliperBatchStats,
    min_com_margin_mm: float = 6.0,
) -> tuple[bool, float, str]:
    """Check (1) center-OR-both-edges rule below top layer AND (2) static CoM margin >= 6.0 mm at all interfaces."""
    max_lay = max(layers_state.keys())
    for lay in range(1, max_lay):
        s0 = layers_state[lay][0]["present"]
        s1 = layers_state[lay][1]["present"]
        s2 = layers_state[lay][2]["present"]
        if not (s1 or (s0 and s2)):
            return False, -999.0, f"Layer {lay} violates structural rule (needs center slot 1 OR both edge slots 0 & 2)"

    blocks = tower_to_3d_blocks(layers_state, cal)
    worst_margin_mm = 999.0
    for k in range(1, max_lay):
        sup = [b for b in blocks if b["layer"] == k]
        above = [b for b in blocks if b["layer"] > k]
        if not sup:
            return False, -999.0, f"Layer {k} empty"
        if not above:
            continue
        # Support polygon AABB of layer k
        xs_min, xs_max, ys_min, ys_max = [], [], [], []
        for b in sup:
            odd = (b["layer"] % 2 == 1)
            hx = (b["L"] / 2.0) if odd else (b["W"] / 2.0)
            hy = (b["W"] / 2.0) if odd else (b["L"] / 2.0)
            xs_min.append(b["cx"] - hx)
            xs_max.append(b["cx"] + hx)
            ys_min.append(b["cy"] - hy)
            ys_max.append(b["cy"] + hy)
        x0, x1 = min(xs_min), max(xs_max)
        y0, y1 = min(ys_min), max(ys_max)
        com_x = float(np.mean([b["cx"] for b in above]))
        com_y = float(np.mean([b["cy"] for b in above]))
        margin_m = min(com_x - x0, x1 - com_x, com_y - y0, y1 - com_y)
        worst_margin_mm = min(worst_margin_mm, margin_m * 1000.0)
        if margin_m * 1000.0 < min_com_margin_mm:
            return False, worst_margin_mm, f"CoM margin {margin_m*1000.0:.2f} mm < {min_com_margin_mm} mm above layer {k}"

    return True, round(worst_margin_mm, 2), "ok"


def build_42_burst_chain(cal: CaliperBatchStats) -> list[dict[str, Any]]:
    """Construct deterministic 30-step 1-edit chain + 12 multi-height anchor bursts (42 bursts total)."""
    # Curated deterministic 1-edit schedule exercising removals, +5/+10/+15 mm pushes, top-layer & facade slots,
    # while staying 100% CoM-safe all the way up to 18 layers!
    band_edits: dict[int, list[tuple[str, int, int, float]]] = {
        # (action, layer, slot, push_mm)
        6: [
            ("INIT_STACK", 6, -1, 0.0),      # C01: fresh 6-layer tower
            ("PUSH", 5, 0, 10.0),            # C02: push L5 edge block +10 mm
            ("REMOVE", 4, 1, 0.0),           # C03: remove L4 center block (edges 0 & 2 remain!)
            ("PUSH", 6, 2, 15.0),            # C04: push top L6 edge block +15 mm
            ("REMOVE", 3, 0, 0.0),           # C05: remove L3 edge 0 (center 1 & edge 2 remain)
            ("PUSH", 2, 1, 5.0),             # C06: push L2 center +5 mm
            ("REMOVE", 3, 2, 0.0),           # C07: remove L3 edge 2 (center 1 supports!)
            ("PUSH", 5, 2, 15.0),            # C08: push L5 opposite edge +15 mm
            ("REMOVE", 6, 0, 0.0),           # C09: remove top L6 edge 0 (exposes L5 below!)
            ("PUSH", 4, 0, 10.0),            # C10: push L4 edge 0 +10 mm
        ],
        12: [
            ("ADD_LAYERS_7_12", 12, -1, 0.0),  # C11: restore top L6 slot 0? Wait: keep C10's L1..L5 intact, complete L6 + add L7..L12!
            ("PUSH", 11, 1, 10.0),             # C12
            ("REMOVE", 10, 1, 0.0),            # C13
            ("PUSH", 9, 0, 15.0),              # C14
            ("REMOVE", 8, 0, 0.0),             # C15
            ("PUSH", 12, 0, 5.0),              # C16
            ("REMOVE", 8, 2, 0.0),             # C17 (L8 center 1 supports!)
            ("PUSH", 7, 2, 10.0),              # C18
            ("REMOVE", 12, 2, 0.0),            # C19 (top layer edge removal)
            ("PUSH", 10, 2, 15.0),             # C20
        ],
        18: [
            ("ADD_LAYERS_13_18", 18, -1, 0.0), # C21: fill L12 slot 2 + stack intact L13..L18
            ("PUSH", 17, 0, 10.0),             # C22
            ("REMOVE", 16, 1, 0.0),            # C23
            ("PUSH", 15, 2, 15.0),             # C24
            ("REMOVE", 14, 0, 0.0),            # C25
            ("PUSH", 18, 1, 5.0),              # C26
            ("REMOVE", 14, 2, 0.0),            # C27 (L14 center 1 supports!)
            ("PUSH", 13, 1, 10.0),             # C28
            ("REMOVE", 18, 0, 0.0),            # C29 (top layer L18 edge removal)
            ("PUSH", 16, 0, 15.0),             # C30
        ],
    }

    layers_state = _new_full_layers(1, 6)
    chain_configs: list[dict[str, Any]] = []
    c_num = 0

    for band_top in (6, 12, 18):
        for act, lay, slot, push_mm in band_edits[band_top]:
            c_num += 1
            cid = f"C{c_num:02d}"
            if act == "INIT_STACK":
                layers_state = _new_full_layers(1, 6)
                human_instr = "Build intact 6-layer Jenga tower (18 blocks) aligned to board slot grid."
                edit_code = "INIT6L"
            elif act == "ADD_LAYERS_7_12":
                # Ensure layer 6 is full flat bearing cap before adding layers 7..12 (1 block restore + 6 new layers)
                for s in (0, 1, 2):
                    layers_state[6][s] = {"present": True, "push_mm": 0.0}
                layers_state.update(_new_full_layers(7, 12))
                human_instr = "Restore L6 slot 0 flush, then stack intact layers 7..12 on top (keep L1..L5 untouched!)."
                edit_code = "UP12L"
            elif act == "ADD_LAYERS_13_18":
                for s in (0, 1, 2):
                    layers_state[12][s] = {"present": True, "push_mm": 0.0}
                layers_state.update(_new_full_layers(13, 18))
                human_instr = "Restore L12 slot 2 flush, then stack intact layers 13..18 on top (keep L1..L11 untouched!)."
                edit_code = "UP18L"
            elif act == "REMOVE":
                assert layers_state[lay][slot]["present"], f"{cid}: block L{lay} S{slot} already absent"
                layers_state[lay][slot] = {"present": False, "push_mm": 0.0}
                human_instr = f"1-EDIT: REMOVE block at Layer {lay}, Slot {slot} ({['-W/Left','Center','+W/Right'][slot]})."
                edit_code = f"REM_L{lay}S{slot}"
            elif act == "PUSH":
                assert layers_state[lay][slot]["present"], f"{cid}: block L{lay} S{slot} absent for push"
                layers_state[lay][slot]["push_mm"] = float(push_mm)
                axis_lbl = "+X" if (lay % 2 == 1) else "+Y"
                human_instr = f"1-EDIT: PUSH block at Layer {lay}, Slot {slot} by +{push_mm:.0f} mm along {axis_lbl} (use jig stop)."
                edit_code = f"PSH_L{lay}S{slot}_{int(push_mm)}MM"
            else:
                raise ValueError(act)

            ok_stab, com_margin_mm, reason = verify_tower_stability(layers_state, cal)
            if not ok_stab:
                raise RuntimeError(f"Tower {cid} failed stability check: {reason}")

            snap = copy.deepcopy(layers_state)
            chain_configs.append({
                "chain_id": cid,
                "n_layers": band_top,
                "action": act,
                "edit_layer": lay,
                "edit_slot": slot,
                "edit_push_mm": push_mm,
                "edit_code": edit_code,
                "instruction": human_instr,
                "min_com_margin_mm": com_margin_mm,
                "layers_state": {str(k): {str(sk): sv for sk, sv in v.items()} for k, v in snap.items()},
                "true_blocks": tower_to_3d_blocks(snap, cal),
            })

    # Expand into 42 physical lab bursts in single-pass monotonic execution order!
    bursts: list[dict[str, Any]] = []
    b_idx = 0
    cal_tag = cal.csv_sha256[:8]
    for cfg in chain_configs:
        heights = [PRIMARY_WRIST_Z_M]
        if cfg["chain_id"] in ANCHOR_CHAIN_IDS:
            heights.extend([ANCHOR_LOW_WRIST_Z_M, ANCHOR_HIGH_WRIST_Z_M])
        for h_m in heights:
            b_idx += 1
            bid = f"B{b_idx:02d}"
            is_anchor_extra = abs(h_m - PRIMARY_WRIST_Z_M) > 1e-4
            role_tag = "ANCHOR_ENVELOPE" if is_anchor_extra else "PRIMARY_CHAIN"
            wrist_mm = int(round(h_m * 1000.0))
            qr_payload = f"D2P20|{bid}|{cfg['chain_id']}|L{cfg['n_layers']:02d}|W{wrist_mm}|{cfg['edit_code']}|C:{cal_tag}"
            instr = (
                f"KEEP TOWER {cfg['chain_id']} UNCHANGED -> Jog wrist height to z = {h_m:.2f} m ({wrist_mm} mm), flash QR, record 2 s burst."
                if is_anchor_extra
                else f"{cfg['instruction']} (Wrist parked at z = {h_m:.2f} m)."
            )
            bursts.append({
                "burst_id": bid,
                "burst_index": b_idx,
                "chain_id": cfg["chain_id"],
                "burst_role": role_tag,
                "n_layers": cfg["n_layers"],
                "wrist_z_m": h_m,
                "tower_top_z_m": round(cfg["n_layers"] * (cal.mean_height_mm / 1000.0), 5),
                "wrist_to_top_range_m": round(h_m - cfg["n_layers"] * (cal.mean_height_mm / 1000.0), 5),
                "edit_code": cfg["edit_code"],
                "instruction": instr,
                "min_com_margin_mm": cfg["min_com_margin_mm"],
                "qr_payload": qr_payload,
                "layers_state": cfg["layers_state"],
                "true_blocks": cfg["true_blocks"],
            })

    assert len(bursts) == 42, f"Expected 42 bursts, got {len(bursts)}"
    return bursts


def simulate_chain_predictions(
    bursts: list[dict[str, Any]],
    cal: CaliperBatchStats,
    fitted_p2: FittedD435Parameters,
    base_seed: int,
) -> list[dict[str, Any]]:
    """Run P2 dual-imager D435 physics + frozen WP3 V3.3 detector on every burst to produce pre-registered predictions."""
    cfg = preset_config("printed_jenga")
    cfg.calib_epoch = "p3_frozen_sim_v1"
    cfg.require_fk_for_moving_wrist = False
    cfg.roi_xyz_max = (0.16, 0.16, 0.34)
    cfg.block = BlockSpec(
        name="amazon_jenga_caliper",
        length_m=cal.mean_length_mm / 1000.0,
        width_m=cal.mean_width_mm / 1000.0,
        height_m=cal.mean_height_mm / 1000.0,
    )
    dwell_ok = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")

    predictions: list[dict[str, Any]] = []
    cam_cache_by_height: dict[float, Any] = {}
    for b in bursts:
        rng = np.random.default_rng(base_seed + int(b["burst_index"]) * 1009)
        hz = round(float(b["wrist_z_m"]), 4)
        if hz not in cam_cache_by_height:
            cam_cache_by_height[hz] = make_lab_calibrated_cameras(
                wrist_height_m=hz, wrist_res=(1280, 720), side_res=(640, 480), include_third=True
            )
        cams = cam_cache_by_height[hz]
        views: dict[str, ViewInput] = {}
        cam_diags: dict[str, Any] = {}
        ts_ns = int(b["burst_index"]) * 1_000_000_000
        for r_name, (cm, intr, T_tc) in cams.items():
            rgb_img, d_u16, dg = render_d435_rgbd(cm, intr, T_tc, b["true_blocks"], fitted_p2, rng)
            views[r_name] = ViewInput(r_name, cm, rgb_img, d_u16, T_tc, ts_ns, ts_ns)
            cam_diags[r_name] = dg

        res = run_perception_epoch(
            wrist=views["wrist"],
            side=views["tripod"],
            third=views["third"],
            config=cfg,
            policy="merged_corroborated",
            dwell=dwell_ok,
            epoch_id=int(b["burst_index"]),
        )

        n_lay = int(b["n_layers"])
        top_true = [tb for tb in b["true_blocks"] if tb["layer"] == n_lay]
        wrist_minz_m = float(cam_diags["wrist"]["min_z_m"])
        wrist_clips_top = float(b["wrist_to_top_range_m"]) < wrist_minz_m

        # Match detected top poses against true top-layer slots (within 10 mm XY)
        slot_preds: dict[str, str] = {}
        for slot in (0, 1, 2):
            st = b["layers_state"][str(n_lay)][str(slot)]
            key = f"L{n_lay:02d}_S{slot}"
            if not st["present"]:
                slot_preds[key] = "OBSERVED_EMPTY"
                continue
            tb = next(x for x in top_true if x["slot"] == slot)
            matched = [
                p for p in res.poses
                if math.hypot(p.xy_m[0] - tb["cx"], p.xy_m[1] - tb["cy"]) <= 0.012
                and abs(p.z_top_m - tb["z1"]) <= 0.010
            ]
            if matched:
                slot_preds[key] = "DISPLACED" if tb["push_mm"] >= 5.0 else "OCCUPIED_MEASURED"
            elif wrist_clips_top:
                slot_preds[key] = "MINZ_CLIPPED_FALLBACK_OR_AMBIGUOUS"
            elif len(res.ambiguous_clusters) > 0:
                slot_preds[key] = "AMBIGUOUS"
            else:
                slot_preds[key] = "MISSED_OR_OCCLUDED"

        predictions.append({
            "burst_id": b["burst_id"],
            "chain_id": b["chain_id"],
            "burst_role": b["burst_role"],
            "n_layers": n_lay,
            "wrist_z_m": b["wrist_z_m"],
            "wrist_to_top_range_m": b["wrist_to_top_range_m"],
            "wrist_min_z_m": wrist_minz_m,
            "predicted_wrist_minz_clip_top": wrist_clips_top,
            "wp3_status": res.status,
            "wp3_primary_role": res.primary_role,
            "wp3_fallback_mode": res.fallback_mode,
            "predicted_resolved_pose_count": len(res.poses),
            "predicted_ambiguous_cluster_count": len(res.ambiguous_clusters),
            "true_top_layer_block_count": len(top_true),
            "predicted_top_slot_states": slot_preds,
            "sensor_diagnostics": cam_diags,
        })
    return predictions


def render_build_sheet_pdf(
    bursts: list[dict[str, Any]],
    cal: CaliperBatchStats,
    pdf_path: Path,
    git_sha: str,
    is_frozen: bool,
) -> int:
    """Render ready-to-print A4 portrait QR-coded Build-Sheet Chain PDF and verify all 42 QR codes with OpenCV."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    verified_qr_count = 0
    watermark = "FROZEN PRE-REGISTERED PACK" if is_frozen else "PREVIEW ONLY (UNFROZEN - AWAITING 9 DEC CALIPERS)"

    with PdfPages(str(pdf_path)) as pdf:
        for b in bursts:
            qr_img = render_and_verify_qr_image(b["qr_payload"], module_px=8, quiet_zone=4)
            verified_qr_count += 1

            fig = plt.figure(figsize=(8.27, 11.69))  # Exact A4 portrait inches
            fig.patch.set_facecolor("white")

            # Header banner
            ax_hdr = fig.add_axes([0.05, 0.88, 0.90, 0.085])
            ax_hdr.axis("off")
            banner_col = "#0f172a" if b["burst_role"] == "PRIMARY_CHAIN" else "#7c2d12"
            ax_hdr.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.015", facecolor=banner_col, edgecolor="none"))
            ax_hdr.text(
                0.025, 0.63,
                f"UKRMW 2027 D2-P20  |  {b['burst_id']} / B42  ({b['chain_id']}  •  {b['n_layers']} Layers  •  Wrist z = {b['wrist_z_m']:.2f} m)",
                color="white", fontsize=12.5, fontweight="bold", va="center",
            )
            ax_hdr.text(
                0.025, 0.23,
                f"{watermark}   |   Git: {git_sha[:10]}   |   Block L×W×H: {cal.mean_length_mm:.2f}×{cal.mean_width_mm:.2f}×{cal.mean_height_mm:.2f} mm",
                color="#cbd5e1", fontsize=8.5, va="center",
            )

            # Action instruction callout box
            ax_act = fig.add_axes([0.05, 0.78, 0.58, 0.085])
            ax_act.axis("off")
            act_bg = "#fef3c7" if "1-EDIT" in b["instruction"] else ("#ffedd5" if b["burst_role"] == "ANCHOR_ENVELOPE" else "#dcfce7")
            act_edge = "#d97706" if "1-EDIT" in b["instruction"] else ("#ea580c" if b["burst_role"] == "ANCHOR_ENVELOPE" else "#16a34a")
            ax_act.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", facecolor=act_bg, edgecolor=act_edge, linewidth=1.8))
            ax_act.text(0.03, 0.72, f"STEP ACTION ({b['edit_code']}):", fontsize=9.5, fontweight="bold", color="#1e293b", va="center")
            ax_act.text(0.03, 0.28, b["instruction"], fontsize=8.7, color="#0f172a", va="center", wrap=True)

            # High-contrast OpenCV-verified QR code (top right — easy to flash to tripod camera!)
            ax_qr = fig.add_axes([0.66, 0.67, 0.29, 0.20])
            ax_qr.imshow(qr_img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax_qr.set_xticks([])
            ax_qr.set_yticks([])
            ax_qr.set_title("FLASH TO TRIPOD CAM (2s)", fontsize=8.5, fontweight="bold", pad=4)
            fig.text(0.805, 0.655, b["qr_payload"], ha="center", fontsize=6.2, family="monospace", color="#334155")

            # Layer-by-layer schematic table (left panel: layers 1..18 side/slot view)
            ax_twr = fig.add_axes([0.06, 0.14, 0.56, 0.60])
            ax_twr.set_xlim(-0.5, 3.6)
            ax_twr.set_ylim(0.2, 19.2)
            ax_twr.set_xticks([0, 1, 2])
            ax_twr.set_xticklabels(["Slot 0 (-W)", "Slot 1 (Center)", "Slot 2 (+W)"], fontsize=8.5, fontweight="bold")
            ax_twr.set_yticks(range(1, 19))
            ax_twr.set_yticklabels([f"L{i:02d} ({'0° X' if i%2==1 else '90° Y'})" for i in range(1, 19)], fontsize=7.8)
            ax_twr.set_title("Complete Slot Occupancy & Push Map (Bottom L01 -> Top)", fontsize=10, fontweight="bold", pad=8)
            ax_twr.grid(axis="y", linestyle=":", alpha=0.4)

            for lay in range(1, int(b["n_layers"]) + 1):
                l_dict = b["layers_state"][str(lay)]
                for s_idx in (0, 1, 2):
                    st = l_dict[str(s_idx)]
                    if not st["present"]:
                        rect = mpatches.Rectangle((s_idx - 0.42, lay - 0.40), 0.84, 0.80, fill=False, edgecolor="#ef4444", linestyle="--", linewidth=1.4)
                        ax_twr.add_patch(rect)
                        ax_twr.text(s_idx, lay, "EMPTY", ha="center", va="center", fontsize=7.2, color="#dc2626", fontweight="bold")
                    else:
                        pm = float(st["push_mm"])
                        fc = "#fde68a" if pm == 0 else "#38bdf8"
                        ec = "#92400e" if pm == 0 else "#0369a1"
                        rect = mpatches.Rectangle((s_idx - 0.42, lay - 0.40), 0.84, 0.80, facecolor=fc, edgecolor=ec, linewidth=1.2)
                        ax_twr.add_patch(rect)
                        lbl = "FLUSH" if pm == 0 else f"+{pm:.0f} mm"
                        ax_twr.text(s_idx, lay, lbl, ha="center", va="center", fontsize=7.4, color="#0f172a", fontweight="bold" if pm > 0 else "normal")

            # Right panel: Operator verification & logging box
            ax_chk = fig.add_axes([0.66, 0.14, 0.29, 0.48])
            ax_chk.axis("off")
            ax_chk.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", facecolor="#f8fafc", edgecolor="#cbd5e1"))
            lines = [
                "LAB OPERATOR CHECKS",
                "",
                f"• Burst ID: {b['burst_id']} ({b['burst_role']})",
                f"• Tower ID: {b['chain_id']} ({b['n_layers']} layers)",
                f"• Tower top Z: {b['tower_top_z_m']*1000:.1f} mm",
                f"• Park wrist Z: {b['wrist_z_m']*1000:.0f} mm",
                f"• Wrist->Top range: {b['wrist_to_top_range_m']*1000:.1f} mm",
                f"• CoM safety margin: {b['min_com_margin_mm']:.1f} mm",
                "",
                "CAPTURE PROTOCOL (2 s):",
                "[ ] 1. Apply single edit above",
                "[ ] 2. Caliper/jig check push mm",
                "[ ] 3. Confirm arm stationary",
                "[ ] 4. Flash QR to tripod cam",
                "[ ] 5. Record 2 s zstd burst",
                "[ ] 6. Take GT phone photo",
                "",
                "Bag filename / Notes:",
                "___________________________",
                "___________________________",
            ]
            y_pos = 0.94
            for idx_l, ln in enumerate(lines):
                ax_chk.text(
                    0.06, y_pos, ln,
                    fontsize=8.3 if idx_l > 0 else 9.2,
                    fontweight="bold" if idx_l in (0, 9) else "normal",
                    color="#0f172a", va="top",
                )
                y_pos -= 0.046

            # Footer
            fig.text(
                0.05, 0.05,
                f"ENGR7001 Shared Autonomy  •  UKRMW 2027 Poster D2-P20  •  Page {b['burst_index']} of 42  •  QR OpenCV-Verified",
                fontsize=8.0, color="#64748b",
            )
            pdf.savefig(fig)
            plt.close(fig)

    return verified_qr_count


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--caliper-csv", default=None, help="Path to measured blocks_caliper.csv from Wed 9 Dec lab")
    ap.add_argument("--freeze", action="store_true", help="Freeze study/frozen_chain_predictions.json & final Thursday QR PDF (requires >=15 measured blocks)")
    ap.add_argument("--dry-run-preview", action="store_true", help="Verify full 42-burst chain, QR codes, PDF & WP3 sim using nominal dims into /tmp without freezing")
    ap.add_argument("--preview-dir", default="/tmp/preview_thursday_chain")
    args = ap.parse_args()

    if not args.freeze and not args.dry_run_preview:
        ap.error("Specify either --dry-run-preview (pre-lab pipeline verification) or --freeze --caliper-csv <measured.csv>")

    git_sha = _current_git_sha()
    seeds_data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else generate_and_lock_seeds()
    chain_seed = int(seeds_data["p3_thursday_chain"]["seed"])

    p2_fit_file = STUDY_DIR / "results" / "p2_fit_12nov.json"
    if not p2_fit_file.is_file():
        raise FileNotFoundError(f"Run study/sensor_model_p2.py first; missing {p2_fit_file}")
    p2_params = FittedD435Parameters(**json.loads(p2_fit_file.read_text(encoding="utf-8"))["fitted_parameters"])

    if args.freeze:
        cal = load_caliper_csv(args.caliper_csv, allow_nominal=False)
        bursts = build_42_burst_chain(cal)
        preds = simulate_chain_predictions(bursts, cal, p2_params, chain_seed)

        chain_json_path = STUDY_DIR / "results" / "build_sheet_chain.json"
        pdf_path = STUDY_DIR / "results" / "thursday_10dec_build_sheet_chain_QR.pdf"
        frozen_path = STUDY_DIR / "frozen_chain_predictions.json"

        n_qr = render_build_sheet_pdf(bursts, cal, pdf_path, git_sha, is_frozen=True)
        chain_payload = {
            "schema": "ukrmw2027_p3_build_sheet_chain_v1",
            "status": "FROZEN_PRE_REGISTERED",
            "git_commit": git_sha,
            "caliper_stats": asdict(cal),
            "n_bursts": len(bursts),
            "n_qr_verified_opencv": n_qr,
            "bursts": bursts,
        }
        chain_json_path.write_text(json.dumps(chain_payload, indent=2) + "\n", encoding="utf-8")

        frozen_payload = {
            "schema": "ukrmw2027_p3_frozen_predictions_v1",
            "label": "[SYNTHETIC · sensor-validated]",
            "frozen": True,
            "git_commit": git_sha,
            "p3_chain_seed": chain_seed,
            "caliper_csv_sha256": cal.csv_sha256,
            "caliper_stats": asdict(cal),
            "p2_fitted_parameters": asdict(p2_params),
            "predictions": preds,
        }
        frozen_path.write_text(json.dumps(frozen_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[P3] FROZEN 42-burst predictions -> {frozen_path} (QR verified: {n_qr}/42)")
        return

    # --dry-run-preview mode: verifies entire chain + QR + PDF + WP3 sim without prematurely freezing!
    cal = load_caliper_csv(args.caliper_csv, allow_nominal=True)
    bursts = build_42_burst_chain(cal)
    preds = simulate_chain_predictions(bursts, cal, p2_params, chain_seed)
    prev_dir = Path(args.preview_dir)
    prev_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = prev_dir / "preview_unfrozen_thursday_chain_QR.pdf"
    n_qr = render_build_sheet_pdf(bursts, cal, pdf_path, git_sha, is_frozen=False)

    # Save structural chain template metadata in study/results explicitly marked UNFROZEN
    unfrozen_meta = {
        "schema": "ukrmw2027_p3_build_sheet_template_v1",
        "frozen": False,
        "status": "AWAITING_WED_9DEC_AMAZON_JENGA_CALIPER_CSV",
        "git_commit": git_sha,
        "n_bursts": len(bursts),
        "n_primary_chain_steps": sum(1 for b in bursts if b["burst_role"] == "PRIMARY_CHAIN"),
        "n_anchor_envelope_bursts": sum(1 for b in bursts if b["burst_role"] == "ANCHOR_ENVELOPE"),
        "n_qr_verified_opencv": n_qr,
        "min_com_safety_margin_mm_across_all_steps": min(b["min_com_margin_mm"] for b in bursts),
        "preview_nominal_summary": {
            "wrist_minz_clipped_bursts": sum(1 for p in preds if p["predicted_wrist_minz_clip_top"]),
            "wp3_ok_bursts": sum(1 for p in preds if p["wp3_status"] == "ok"),
        },
        "freeze_command_after_wed_lab": (
            "python3 study/build_sheet_chain.py --caliper-csv /path/to/filled_blocks_caliper.csv --freeze"
        ),
    }
    out_meta = STUDY_DIR / "results" / "p3_chain_template_status.json"
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(unfrozen_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[P3] PREVIEW VERIFIED: 42/42 bursts stable (min CoM margin={unfrozen_meta['min_com_safety_margin_mm_across_all_steps']} mm), "
          f"{n_qr}/42 QR codes OpenCV-verified, preview PDF={pdf_path} ({pdf_path.stat().st_size} bytes)")
    print(f"[P3] Guardrail intact: study/frozen_chain_predictions.json NOT created yet (waiting on tonight's blocks_caliper.csv).")


if __name__ == "__main__":
    main()
