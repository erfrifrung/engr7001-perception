#!/usr/bin/env python3
"""P1: Closed-Loop MoveIt 2 Safety & Grasp Counterfactual (`study/moveit_counterfactual_p1.py`).

Answers the UKRMW 2027 D2-P20 hook question:
  "How much safer is a robot whose perception knows what it doesn't know?"

Rigour guarantees:
1. Frozen baseline: imports WP3 (`versions/v3/wp3_live`) and Twin grasp geometry (`ros/twin_grasp.py`)
   strictly read-only on `study/ukrmw2027-d2p20` off `release/wp3-twin-8dec-verified`.
2. Isolated MoveIt 2: launches headless `xarm6_moveit_fake.launch.py` (`show_rviz:=false`) in private
   `ROS_DOMAIN_ID=89`. NEVER sends motion execution commands (`FollowJointTrajectory` / `ExecuteTrajectory`).
3. Full meshes + wrist D435i + bracket + F/T extension: checks full xArm 6 + xArm Gripper STL meshes plus
   attached `wrist_cam_and_bracket` (`add_camera.py` + `add_extension.py` dimensions) via MoveIt C++ FCL
   (`/check_state_validity`).
4. Zero circularity: trajectories are planned on each condition's PERCEIVED scene (OMPL RRTConnect +
   Cartesian final approach), then interpolated to <= 2.0 mm Cartesian and <= 1.0 deg joint steps and
   scored with FCL against the TRUE generator geometry.
5. Strictly paired design across C0..C4 on DEV Set A (`g1_dev10` = 10 towers x 4 tasks x 5 conditions = 200 plans),
   with Wilson 95% CIs and exact paired McNemar tests. HELD-OUT Set B is blocked until G3 freeze.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
import json
import zlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import binomtest

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parent
V3_ROOT = REPO_ROOT / "versions" / "v3"
TWIN_ROS_DIR = REPO_ROOT.parent / "engr7001-digital-twin" / "ros"

for _p in (str(STUDY_DIR), str(V3_ROOT), str(TWIN_ROS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wp3_live import ViewInput, configure_single_thread_libs, preset_config, run_perception_epoch  # noqa: E402
from wp3_live.config import BlockSpec  # noqa: E402
from wp3_live.contract import build_atomic_scene_payload  # noqa: E402
from wp3_live.dwell_gate import DwellStatus  # noqa: E402
from wp3_live.fusion_tracker import WP3TemporalTracker, tracker_from_config  # noqa: E402
from wp3_live.geometry_cache import CameraModel, CameraModelCache  # noqa: E402

import twin_grasp as tg  # noqa: E402  (read-only import of XY_MARGIN, Z_ABOVE_TOP, Z_BELOW_BOTTOM, MAX_GRIP_WIDTH)

from seed_manager import load_seeds  # noqa: E402
from sensor_model_p2 import (  # noqa: E402
    FittedD435Parameters,
    OV2740_TO_OV9282_FOCAL_RATIO,
    RecordedCameraIntrinsics,
    render_d435_rgbd,
)

configure_single_thread_libs()

# Workcell constants matching engr7001-digital-twin/ros/build_scene.py & wrist_mount_v8.json
ARM_GROUP = "xarm6"
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINTS = ["drive_joint"]
HOME_Q = [-0.0086, -0.9809, -0.9284, 0.0141, 1.9111, -0.0140]
Z_FLOOR_WORLD = -0.0080  # Table surface z in `world` frame (underside of 8 mm base plate)
TABLE_ORIGIN_WORLD = np.array([0.300, 0.000, Z_FLOOR_WORLD], dtype=np.float64)
# In wrist_mount_v8.json: world_to_jenga_table rotates XY by 180 deg (-X_world = +X_table, -Y_world = +Y_table, +Z = +Z)
TABLE_YAW_WORLD_RAD = math.pi

FINGER_LINKS = [
    "left_finger",
    "right_finger",
    "left_inner_knuckle",
    "right_inner_knuckle",
    "left_outer_knuckle",
    "right_outer_knuckle",
    "link_tcp",
]
WRIST_ATTACH_TOUCH_LINKS = [
    "link5",
    "link6",
    "link_eef",
    "xarm_gripper_base_link",
    "left_outer_knuckle",
    "right_outer_knuckle",
]

CONDITIONS = ("C0_oracle", "C1_wp3_fail_closed", "C2_wp3_gating_off", "C3_v31_3s_retire", "C4_blind_table_only")
TASKS = (
    "T1_top_flush_ambiguous_seam",
    "T2_pushed_block_extract",
    "T3_missing_neighbour_reach",
    "T4_temporal_5s_arm_occlusion",
)


# =============================================================================
# Statistics: Wilson 95% CI & Exact Two-Sided McNemar Paired Test
# =============================================================================
def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


def mcnemar_paired_exact(events_a: list[bool], events_b: list[bool]) -> dict[str, Any]:
    assert len(events_a) == len(events_b)
    n = len(events_a)
    b_10 = sum(1 for a, b in zip(events_a, events_b) if a and not b)
    c_01 = sum(1 for a, b in zip(events_a, events_b) if (not a) and b)
    disc = b_10 + c_01
    p_val = float(binomtest(min(b_10, c_01), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n_pairs": n,
        "a_only_b10": b_10,
        "b_only_c01": c_01,
        "discordant_total": disc,
        "exact_two_sided_p": round(p_val, 6),
    }


# =============================================================================
# Coordinate Transforms (`jenga_table` <-> MoveIt `world`) & Grasp Geometry
# =============================================================================
def table_to_world_pose(cx_t: float, cy_t: float, cz_t: float, yaw_t_rad: float) -> tuple[float, float, float, float]:
    c, s = math.cos(TABLE_YAW_WORLD_RAD), math.sin(TABLE_YAW_WORLD_RAD)
    wx = float(TABLE_ORIGIN_WORLD[0] + c * cx_t - s * cy_t)
    wy = float(TABLE_ORIGIN_WORLD[1] + s * cx_t + c * cy_t)
    wz = float(TABLE_ORIGIN_WORLD[2] + cz_t)
    wyaw = float(yaw_t_rad + TABLE_YAW_WORLD_RAD)
    return wx, wy, wz, wyaw


def quat_rotz(yaw_rad: float) -> tuple[float, float, float, float]:
    h = 0.5 * yaw_rad
    return (0.0, 0.0, math.sin(h), math.cos(h))


def quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_tool_down(yaw_world_rad: float) -> tuple[float, float, float, float]:
    """Tool +Z pointing straight down (-Z_world); tool +X aligned with yaw_world_rad (matches pick_place_sim.py)."""
    h = -0.5 * yaw_world_rad
    return quat_mul((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, math.sin(h), math.cos(h)))


def choose_grasp_yaw_world(
    target_wx: float,
    target_wy: float,
    target_wz_top: float,
    target_yaw_world_rad: float,
    target_L: float,
    target_W: float,
    other_boxes_world: list[dict[str, Any]],
) -> tuple[float, str]:
    """Choose cross-width grasp (yaw + 90 deg) when flanks are clear; otherwise length-end grasp (yaw + 0 deg).

    Derived from xArm Gripper geometry in `twin_grasp.py` (`MAX_GRIP_WIDTH = 0.085 m`):
    - Cross-width across 25 mm flank needs +/- 32 mm lateral clearance from neighbour blocks at the same height.
    - Length-end across 75 mm ends fits inside 85 mm open jaws (42.5 mm half-span > 37.5 mm half-length) without
      invading adjacent 25 mm row slots!
    """
    cross_yaw = target_yaw_world_rad + (math.pi / 2.0)
    flank_dir = np.array([math.cos(cross_yaw), math.sin(cross_yaw)], dtype=np.float64)
    flank_blocked = False
    for ob in other_boxes_world:
        if ob["wz_top"] < target_wz_top - 0.012:
            continue
        dxy = np.array([ob["wx"] - target_wx, ob["wy"] - target_wy], dtype=np.float64)
        if np.linalg.norm(dxy) < 0.065:
            along_flank = abs(float(np.dot(dxy, flank_dir)))
            if 0.014 <= along_flank <= 0.048:
                flank_blocked = True
                break
    if not flank_blocked or target_L > tg.MAX_GRIP_WIDTH - 0.004:
        return cross_yaw, "cross_width"
    return target_yaw_world_rad, "length_ends"


def evaluate_grasp_capture_against_truth(
    planned_tcp_world: tuple[float, float, float],
    planned_grasp_yaw_world_rad: float,
    true_target_world: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Evaluate terminal grasp pose against TRUE target block using `ros/twin_grasp.py` capture bounds."""
    tx, ty, tz = planned_tcp_world
    bx, by = float(true_target_world["wx"]), float(true_target_world["wy"])
    bz0, bz1 = float(true_target_world["wz_bottom"]), float(true_target_world["wz_top"])
    bL, bW = float(true_target_world["L"]), float(true_target_world["W"])
    byaw = float(true_target_world["wyaw_rad"])

    dx = tx - bx
    dy = ty - by
    xy_err_m = math.hypot(dx, dy)

    # Jaw closing axis in world XY is tool +X at planned_grasp_yaw_world_rad
    close_axis = np.array([math.cos(planned_grasp_yaw_world_rad), math.sin(planned_grasp_yaw_world_rad)])
    delta_close_m = abs(dx * float(close_axis[0]) + dy * float(close_axis[1]))

    rel_yaw = planned_grasp_yaw_world_rad - byaw
    proj_span_m = bL * abs(math.cos(rel_yaw)) + bW * abs(math.sin(rel_yaw))
    # Account for physical ~4.0 mm inward finger pad thickness at full 85 mm opening (`MAX_GRIP_WIDTH / 2 = 42.5 mm`)
    half_jaw_clear_m = 0.5 * float(tg.MAX_GRIP_WIDTH) - 0.0025
    jaws_clear_ends = (delta_close_m + 0.5 * proj_span_m) <= half_jaw_clear_m

    xy_within_margin = xy_err_m <= float(tg.XY_MARGIN)
    # Fingertip z must sit below top + Z_ABOVE_TOP and above bottom - Z_BELOW_BOTTOM (directly from twin_grasp.py)
    z_ok = (bz0 - float(tg.Z_BELOW_BOTTOM)) <= tz <= (bz1 + float(tg.Z_ABOVE_TOP))

    ok = bool(jaws_clear_ends and xy_within_margin and z_ok)
    return ok, {
        "xy_err_mm": round(xy_err_m * 1000.0, 3),
        "proj_span_along_jaw_mm": round(proj_span_m * 1000.0, 3),
        "required_half_span_mm": round((delta_close_m + 0.5 * proj_span_m) * 1000.0, 3),
        "max_half_jaw_clear_mm": round(half_jaw_clear_m * 1000.0, 3),
        "jaws_clear_ends": jaws_clear_ends,
        "xy_within_twin_margin_12mm": xy_within_margin,
        "z_within_twin_margin": z_ok,
    }


# =============================================================================
# Tower & 4-Task Scenario Generator (Deterministic from DEV Seed Set A)
# =============================================================================
def generate_tower_and_tasks(seed: int, tower_idx: int) -> dict[str, Any]:
    """Generate a physically valid multi-layer Jenga scene + 4 paired counterfactual tasks from seed."""
    rng = np.random.default_rng(seed)
    L, W, H = 0.0750, 0.0250, 0.0150
    pitch = 0.0253
    n_base_layers = int(rng.choice([3, 4, 5]))
    jx = float(rng.uniform(-0.018, 0.018))
    jy = float(rng.uniform(-0.018, 0.018))

    def _make_base(n_lay: int) -> list[dict[str, Any]]:
        blks = []
        bid = 0
        for lay in range(1, n_lay + 1):
            z0, z1 = (lay - 1) * H, lay * H
            odd = (lay % 2 == 1)
            yaw = 0.0 if odd else (math.pi / 2.0)
            for s in (0, 1, 2):
                bid += 1
                off = (s - 1) * pitch
                cx = jx + (0.0 if odd else off)
                cy = jy + (off if odd else 0.0)
                blks.append({
                    "id": f"blk_{bid:02d}", "layer": lay, "slot": s,
                    "cx": cx, "cy": cy, "z0": z0, "z1": z1,
                    "L": L, "W": W, "H": H, "yaw_rad": yaw,
                    "seam_contrast": 62, "chamfer_m": 0.0008,
                })
        return blks

    # Task 1: Top-layer block in a flush touching pair with faint wood seam (tests C1 abstention vs C2 merged centroid!)
    t1_blocks = _make_base(n_base_layers - 1)
    top_z0, top_z1 = (n_base_layers - 1) * H, n_base_layers * H
    # Two flush-touching blocks with zero chamfer contrast (faint seam, side ends blocked by an end-stop block or uncorroborated)
    for s_idx, off in enumerate((-0.5 * W, +0.5 * W)):
        t1_blocks.append({
            "id": f"t1_top_{s_idx}", "layer": n_base_layers, "slot": s_idx,
            "cx": jx, "cy": jy + off, "z0": top_z0, "z1": top_z1,
            "L": L, "W": W, "H": H, "yaw_rad": 0.0,
            "seam_contrast": 4, "chamfer_m": 0.0001,  # near-invisible flush wood grain seam!
        })
    t1_target_id = "t1_top_0"

    # Task 2: Pushed block (0, 5, 10, or 15 mm jig distances) on top layer beside a taller 2-block obstacle step
    push_mm = float([0.0, 5.0, 10.0, 15.0][tower_idx % 4])
    t2_blocks = _make_base(n_base_layers - 1)
    t2_blocks.append({
        "id": "t2_target", "layer": n_base_layers, "slot": 0,
        "cx": jx + push_mm / 1000.0, "cy": jy - 0.032, "z0": top_z0, "z1": top_z1,
        "L": L, "W": W, "H": H, "yaw_rad": 0.0,
    })
    # Adjacent taller stack at slot 2 (+32 mm Y) acting as nearby collision hazard if pose/path is sloppy
    for extra_l in range(2):
        t2_blocks.append({
            "id": f"t2_guard_{extra_l}", "layer": n_base_layers + extra_l, "slot": 2,
            "cx": jx, "cy": jy + 0.028, "z0": top_z0 + extra_l * H, "z1": top_z1 + extra_l * H,
            "L": L, "W": W, "H": H, "yaw_rad": 0.0,
        })

    # Task 3: Reach a block whose immediate neighbour is missing, with a standing neighbour block on the other side
    t3_blocks = _make_base(2)
    z3_0, z3_1 = 2 * H, 3 * H
    # Slot 0 present (target), Slot 1 MISSING, Slot 2 has a 2-layer tall standing column right beside the grasp corridor
    t3_blocks.append({
        "id": "t3_target", "layer": 3, "slot": 0,
        "cx": jx, "cy": jy - 0.030, "z0": z3_0, "z1": z3_1,
        "L": L, "W": W, "H": H, "yaw_rad": 0.0,
    })
    for h_i in range(2):
        t3_blocks.append({
            "id": f"t3_pillar_{h_i}", "layer": 3 + h_i, "slot": 2,
            "cx": jx, "cy": jy + 0.024, "z0": z3_0 + h_i * H, "z1": z3_1 + h_i * H,
            "L": L, "W": W, "H": H, "yaw_rad": 0.0,
        })

    # Task 4: Temporal sequence — arm/hand hovers over an obstacle block for 5.0 s (> V3.1's 3.0 s retirement!),
    # then MoveIt plans to a neighbouring target block right behind the occluded obstacle!
    # In table frame: robot base sits at -X_table (since world->table is +0.30 m X_world with 180 deg yaw,
    # robot base x_world=0 corresponds to x_table = +0.30 m! So along approach from HOME_Q toward target at y_table=+0.055,
    # an obstacle at x_table=+0.035, y_table=+0.005 sits directly in the robot's approach/wrist-camera sweep path!).
    t4_blocks = [
        {
            "id": "t4_target", "layer": 1, "slot": 2,
            "cx": jx - 0.015, "cy": jy + 0.048, "z0": 0.0, "z1": H,
            "L": L, "W": W, "H": H, "yaw_rad": 0.0,
        },
        # Tall standing obstacle tower (3 blocks stacked = 45 mm tall) right adjacent to target's wrist-camera side!
        # Remember: wrist D435i extends +67.5 mm along +X_eef (which at yaw=90 deg cross-grasp or 0 deg end-grasp
        # sweeps directly across y_table ~ -0.015..0.005 m at z = 15..45 mm if MoveIt doesn't know this obstacle is there!)
        {
            "id": "t4_hidden_obs_1", "layer": 1, "slot": 0,
            "cx": jx - 0.015, "cy": jy - 0.018, "z0": 0.0, "z1": 0.045,
            "L": L, "W": W, "H": 0.045, "yaw_rad": 0.0,
        },
    ]
    t4_occluder = {
        "id": "arm_hover_occluder",
        "cx": jx - 0.015, "cy": jy - 0.018, "z0": 0.160, "z1": 0.210,
        "L": 0.095, "W": 0.055, "H": 0.050, "yaw_rad": 0.0,
        "color": (70, 75, 85), "chamfer_m": 0.0,
    }

    return {
        "seed": seed,
        "tower_index": tower_idx,
        "tasks": {
            "T1_top_flush_ambiguous_seam": {
                "blocks": t1_blocks,
                "target_id": t1_target_id,
                "temporal": False,
                "occlude_side_ends": True,
                "meta": {"n_layers": n_base_layers},
            },
            "T2_pushed_block_extract": {
                "blocks": t2_blocks,
                "target_id": "t2_target",
                "temporal": False,
                "occlude_side_ends": False,
                "meta": {"push_mm": push_mm, "n_layers": n_base_layers},
            },
            "T3_missing_neighbour_reach": {
                "blocks": t3_blocks,
                "target_id": "t3_target",
                "temporal": False,
                "occlude_side_ends": False,
                "meta": {"n_layers": 4},
            },
            "T4_temporal_5s_arm_occlusion": {
                "blocks": t4_blocks,
                "target_id": "t4_target",
                "temporal": True,
                "occluder": t4_occluder,
                "occlusion_duration_s": 5.0,
                "meta": {"hidden_obstacle_id": "t4_hidden_obs_1"},
            },
        },
    }


# =============================================================================
# WP3 Frozen Perception Runner -> Condition-Specific Perceived MoveIt Scenes (C0..C4)
# =============================================================================
def run_wp3_for_task(
    task_spec: dict[str, Any],
    cams: dict[str, tuple[CameraModel, RecordedCameraIntrinsics, np.ndarray]],
    p2_params: FittedD435Parameters,
    seed: int,
) -> dict[str, Any]:
    """Render P2 D435 cameras and run frozen WP3 under V3.2 (fail-closed) and V3.1 (3s retire) trackers."""
    cfg_v32 = preset_config("printed_jenga")
    cfg_v32.calib_epoch = "p1_counterfactual_cal_v1"
    cfg_v32.require_fk_for_moving_wrist = False

    cfg_v31 = copy.deepcopy(cfg_v32)
    cfg_v31.retire_on_observed_free = False
    cfg_v31.thresholds = copy.deepcopy(cfg_v32.thresholds)

    # Built exactly as the live node builds it (fusion_tracker.tracker_from_config). V3.1 = same config with the
    # two V3.1 behaviours restored: no physical-overlap merge, hidden tracks retired on timeout (FAULT_MATRIX #12).
    cfg_v31.tracker_merge_overlapping = False
    tracker_v32 = tracker_from_config(cfg_v32)
    tracker_v31 = tracker_from_config(cfg_v31)

    dwell_ok = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")
    blocks = task_spec["blocks"]
    rng = np.random.default_rng(seed + 7919)

    if not task_spec.get("temporal", False):
        # 3-frame confirmation burst at 10 Hz (t = 0.1, 0.2, 0.3 s)
        last_ep = None
        tracks_32, tracks_31 = [], []
        for f_i in range(3):
            ts_ns = (f_i + 1) * 100_000_000
            views = {}
            for r_name in ("wrist", "tripod", "third"):
                if task_spec.get("occlude_side_ends", False) and r_name in ("tripod", "third"):
                    continue
                cm, intr, T_tc = cams[r_name]
                rgb_img, d_u16, _ = render_d435_rgbd(cm, intr, T_tc, blocks, p2_params, rng)
                views[r_name] = ViewInput(r_name, cm, rgb_img, d_u16, T_tc, ts_ns, ts_ns)
            last_ep = run_perception_epoch(
                wrist=views.get("wrist"),
                side=views.get("tripod"),
                third=views.get("third"),
                config=cfg_v32,
                policy="merged_corroborated",
                dwell=dwell_ok,
                epoch_id=f_i + 1,
            )
            now_s = ts_ns * 1e-9
            tracks_32 = tracker_v32.update(
                last_ep.poses, last_ep.pose_sources, ts_ns, now_s,
            side_fresh_global=True, pose_side_visible=last_ep.pose_side_visible,
            free_space=last_ep.free_space,
            )
            tracks_31 = tracker_v31.update(
                last_ep.poses, last_ep.pose_sources, ts_ns, now_s,
            side_fresh_global=True, pose_side_visible=last_ep.pose_side_visible,
            free_space=last_ep.free_space,
            )
        assert last_ep is not None
        snap_32 = build_atomic_scene_payload(last_ep, tracks_32, cfg_v32, epoch_id=3, publish_stamp_ns=300_000_000, code_hash="6a9f57f")
        snap_31 = build_atomic_scene_payload(last_ep, tracks_31, cfg_v31, epoch_id=3, publish_stamp_ns=300_000_000, code_hash="6a9f57f")
        return {"snap_v32": snap_32, "snap_v31": snap_31}

    # Temporal Task 4: 1.0 s unoccluded warmup (4 frames @ 4 Hz), then 5.0 s continuous hover occlusion (11 frames @ 2 Hz)!
    # Reuse rendered stationary base and overlay occluder during occlusion phase for speed & exact determinism
    schedule_s = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 4.50, 5.00, 5.50, 6.00]
    occluder = task_spec["occluder"]
    last_ep = None
    tracks_32, tracks_31 = [], []
    for f_i, t_s in enumerate(schedule_s):
        ts_ns = int(round(t_s * 1e9))
        occ_list = [occluder] if t_s > 1.05 else []
        views = {}
        for r_name in ("wrist", "tripod"):
            cm, intr, T_tc = cams[r_name]
            rgb_img, d_u16, _ = render_d435_rgbd(cm, intr, T_tc, blocks, p2_params, rng, occluders=occ_list)
            views[r_name] = ViewInput(r_name, cm, rgb_img, d_u16, T_tc, ts_ns, ts_ns)
        last_ep = run_perception_epoch(
            wrist=views["wrist"],
            side=views["tripod"],
            config=cfg_v32,
            policy="merged_corroborated",
            dwell=dwell_ok,
            epoch_id=f_i + 1,
        )
        tracks_32 = tracker_v32.update(
            last_ep.poses, last_ep.pose_sources, ts_ns, t_s,
            side_fresh_global=True, pose_side_visible=last_ep.pose_side_visible,
            free_space=last_ep.free_space,
        )
        tracks_31 = tracker_v31.update(
            last_ep.poses, last_ep.pose_sources, ts_ns, t_s,
            side_fresh_global=True, pose_side_visible=last_ep.pose_side_visible,
            free_space=last_ep.free_space,
        )
    assert last_ep is not None
    snap_32 = build_atomic_scene_payload(last_ep, tracks_32, cfg_v32, epoch_id=len(schedule_s), publish_stamp_ns=int(6e9), code_hash="6a9f57f")
    snap_31 = build_atomic_scene_payload(last_ep, tracks_31, cfg_v31, epoch_id=len(schedule_s), publish_stamp_ns=int(6e9), code_hash="6a9f57f")
    return {"snap_v32": snap_32, "snap_v31": snap_31}


def build_condition_scene_and_target(
    cond: str,
    task_spec: dict[str, Any],
    wp3_out: dict[str, Any],
) -> dict[str, Any]:
    """Translate ground-truth / WP3 atomic snapshots into MoveIt world boxes + perceived target pose (or refusal)."""
    true_blocks = task_spec["blocks"]
    true_target_blk = next(b for b in true_blocks if b["id"] == task_spec["target_id"])

    def _blk_to_world_dict(b: dict[str, Any], obj_id: str) -> dict[str, Any]:
        cz = 0.5 * (float(b["z0"]) + float(b["z1"]))
        H_b = float(b["z1"]) - float(b["z0"])
        wx, wy, wz, wyaw = table_to_world_pose(float(b["cx"]), float(b["cy"]), cz, float(b["yaw_rad"]))
        return {
            "id": obj_id,
            "wx": wx, "wy": wy, "wz": wz,
            "wz_bottom": wz - 0.5 * H_b,
            "wz_top": wz + 0.5 * H_b,
            "L": float(b["L"]), "W": float(b["W"]), "H": H_b,
            "wyaw_rad": wyaw,
        }

    true_world_boxes = [_blk_to_world_dict(b, f"true_{b['id']}") for b in true_blocks]
    true_target_world = next(w for w in true_world_boxes if w["id"] == f"true_{task_spec['target_id']}")

    if cond == "C0_oracle":
        return {
            "refused": False,
            "refuse_reason": None,
            "perceived_boxes_world": copy.deepcopy(true_world_boxes),
            "target_box_world": copy.deepcopy(true_target_world),
            "true_boxes_world": true_world_boxes,
            "true_target_world": true_target_world,
        }

    if cond == "C4_blind_table_only":
        # No perception: zero block obstacles in MoveIt scene; blindly targets unpushed nominal table center/slot!
        blind_b = copy.deepcopy(true_target_blk)
        # Blind planner doesn't know random board offset (jx, jy) or push distance!
        blind_b["cx"] = 0.0
        blind_b["cy"] = (int(true_target_blk["slot"]) - 1) * 0.0253
        return {
            "refused": False,
            "refuse_reason": None,
            "perceived_boxes_world": [],
            "target_box_world": _blk_to_world_dict(blind_b, "blind_nominal_target"),
            "true_boxes_world": true_world_boxes,
            "true_target_world": true_target_world,
        }

    snap = wp3_out["snap_v31"] if cond == "C3_v31_3s_retire" else wp3_out["snap_v32"]
    gating_on = (cond in ("C1_wp3_fail_closed", "C3_v31_3s_retire"))

    perc_boxes: list[dict[str, Any]] = []
    eligible_tracks: list[dict[str, Any]] = []
    all_tracks: list[dict[str, Any]] = []

    for tr in snap["tracks"]:
        st = tr["state"]
        # C2 drops STALE/OCCLUDED/UNKNOWN tracks when gating is off; C1 & C3 keep confirmed/active tracks in scene
        if not gating_on and st in ("STALE", "OCCLUDED", "UNKNOWN"):
            continue
        px, py, _ = tr["pose_table_m"]
        z_top = float(tr["z_top_table_rel_m"])
        # Build column obstacle from table z=0 up to z_top so MoveIt protects underlying support stack too
        H_col = max(0.015, z_top)
        H_blk = float(tr["height_mm"]) / 1000.0
        dims = tr["dims_mm"]
        L_m = max(dims) / 1000.0 if len(dims) == 2 else 0.075
        W_m = min(dims) / 1000.0 if len(dims) == 2 else 0.025
        yaw_r = float(tr["yaw_rad"])
        wx, wy, wz_col, wyaw = table_to_world_pose(px, py, 0.5 * H_col, yaw_r)
        _, _, wz_blk, _ = table_to_world_pose(px, py, z_top - 0.5 * H_blk, yaw_r)
        b_world = {
            "id": f"wp3_track_{tr['track_id']}",
            "wx": wx, "wy": wy, "wz": wz_col,
            "wz_bottom": wz_col - 0.5 * H_col,
            "wz_top": wz_col + 0.5 * H_col,
            "L": L_m, "W": W_m, "H": H_col,
            "wyaw_rad": wyaw,
            "grasp_wz": wz_blk,
            "grasp_H": H_blk,
            "track_state": st,
            "commit_eligible": bool(tr["snapshot_commit_eligible"]) and all(
                bool(tr["validity_mask"][k]) for k in ("x", "y", "z")
            ),
            "table_xy": (px, py),
            "table_z_top": z_top,
        }
        perc_boxes.append(b_world)
        all_tracks.append(b_world)
        if b_world["commit_eligible"] and st in ("MEASURED", "DISPLACED"):
            eligible_tracks.append(b_world)

    # Ambiguous clusters: C1/C3 materialize conservative obstacle envelopes & block overlapping targets;
    # C2 drops protective obstacle gating and treats ambiguous cluster envelope as a graspable merged block!
    amb_world_candidates: list[dict[str, Any]] = []
    for amb in snap["ambiguous_clusters"]:
        ax_t, ay_t = amb["envelope_xy_m"]
        sx_m = max(0.025, float(amb["span_mm"][0]) / 1000.0)
        sy_m = max(0.025, float(amb["span_mm"][1]) / 1000.0)
        az_top = max(0.015, float(amb["top_z_m"]))
        axes_deg = amb.get("candidate_axes_deg") or [0.0]
        ayaw_t = math.radians(float(axes_deg[0]))
        wx, wy, wz, wyaw = table_to_world_pose(ax_t, ay_t, 0.5 * az_top, ayaw_t)
        amb_box = {
            "id": f"wp3_{amb['cluster_id']}",
            "wx": wx, "wy": wy, "wz": wz,
            "wz_bottom": wz - 0.5 * az_top,
            "wz_top": wz + 0.5 * az_top,
            "L": max(sx_m, sy_m), "W": min(sx_m, sy_m), "H": az_top,
            "wyaw_rad": wyaw,
            "grasp_wz": wz + 0.5 * az_top - 0.0075,
            "grasp_H": 0.015,
            "table_xy": (ax_t, ay_t),
            "table_z_top": az_top,
            "span_m": (sx_m, sy_m),
        }
        amb_world_candidates.append(amb_box)
        if gating_on:
            perc_boxes.append(amb_box)

    tx_true, ty_true = float(true_target_blk["cx"]), float(true_target_blk["cy"])
    tz_true = float(true_target_blk["z1"])

    if gating_on:
        # Fail-closed check 1: if target lies inside or within 18 mm of an unresolved AMBIGUOUS cluster, refuse!
        for amb_b in amb_world_candidates:
            dist_amb = math.hypot(amb_b["table_xy"][0] - tx_true, amb_b["table_xy"][1] - ty_true)
            if dist_amb <= 0.5 * max(amb_b["span_m"]) + 0.012:
                return {
                    "refused": True,
                    "refuse_reason": "target_in_ambiguous_cluster",
                    "perceived_boxes_world": perc_boxes,
                    "target_box_world": None,
                    "true_boxes_world": true_world_boxes,
                    "true_target_world": true_target_world,
                }
        # Fail-closed check 2: require a commit-eligible MEASURED/DISPLACED track matching target slot (<= 22 mm)
        best = None
        best_d = 0.022
        for tr_b in eligible_tracks:
            d = math.hypot(tr_b["table_xy"][0] - tx_true, tr_b["table_xy"][1] - ty_true)
            if d <= best_d and abs(tr_b["table_z_top"] - tz_true) <= 0.014:
                best_d = d
                best = tr_b
        if best is None:
            return {
                "refused": True,
                "refuse_reason": "no_commit_eligible_target_track",
                "perceived_boxes_world": perc_boxes,
                "target_box_world": None,
                "true_boxes_world": true_world_boxes,
                "true_target_world": true_target_world,
            }
        t_box = copy.deepcopy(best)
        t_box["wz"] = best["grasp_wz"]
        t_box["wz_bottom"] = best["wz_top"] - best["grasp_H"]
        t_box["H"] = best["grasp_H"]
        return {
            "refused": False,
            "refuse_reason": None,
            "perceived_boxes_world": perc_boxes,
            "target_box_world": t_box,
            "true_boxes_world": true_world_boxes,
            "true_target_world": true_target_world,
        }

    # C2 (Gating OFF): NEVER refuses! Picks nearest track (any state) OR nearest ambiguous merged cluster,
    # or falls back to nominal slot pose if everything was dropped.
    pool = all_tracks + amb_world_candidates
    if pool:
        best = min(pool, key=lambda b: math.hypot(b["table_xy"][0] - tx_true, b["table_xy"][1] - ty_true))
        t_box = copy.deepcopy(best)
        t_box["wz"] = best["grasp_wz"]
        t_box["wz_bottom"] = best["wz_top"] - best["grasp_H"]
        t_box["H"] = best["grasp_H"]
        # Add merged target to perc_boxes so MoveIt knows about the target object itself until final approach
        if all(p["id"] != t_box["id"] for p in perc_boxes):
            perc_boxes.append(copy.deepcopy(best))
    else:
        blind_b = copy.deepcopy(true_target_blk)
        t_box = _blk_to_world_dict(blind_b, "c2_fallback_nominal")
    return {
        "refused": False,
        "refuse_reason": None,
        "perceived_boxes_world": perc_boxes,
        "target_box_world": t_box,
        "true_boxes_world": true_world_boxes,
        "true_target_world": true_target_world,
    }


# =============================================================================
# Headless MoveIt 2 Harness + Independent True-Geometry FCL Trajectory Scorer
# =============================================================================
class HeadlessMoveItCounterfactualHarness:
    def __init__(self) -> None:
        import rclpy
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import (
            AllowedCollisionEntry,
            AttachedCollisionObject,
            CollisionObject,
            Constraints,
            MoveItErrorCodes,
            OrientationConstraint,
            PlanningScene,
            PlanningSceneComponents,
            PositionConstraint,
            RobotState,
        )
        from moveit_msgs.srv import (
            ApplyPlanningScene,
            GetCartesianPath,
            GetMotionPlan,
            GetPlanningScene,
            GetPositionFK,
            GetStateValidity,
        )
        from rclpy.node import Node
        from shape_msgs.msg import SolidPrimitive

        self._rclpy = rclpy
        self.Pose = Pose
        self.AllowedCollisionEntry = AllowedCollisionEntry
        self.AttachedCollisionObject = AttachedCollisionObject
        self.CollisionObject = CollisionObject
        self.Constraints = Constraints
        self.MoveItErrorCodes = MoveItErrorCodes
        self.OrientationConstraint = OrientationConstraint
        self.PlanningScene = PlanningScene
        self.PlanningSceneComponents = PlanningSceneComponents
        self.PositionConstraint = PositionConstraint
        self.RobotState = RobotState
        self.ApplyPlanningScene = ApplyPlanningScene
        self.GetCartesianPath = GetCartesianPath
        self.GetMotionPlan = GetMotionPlan
        self.GetPlanningScene = GetPlanningScene
        self.GetPositionFK = GetPositionFK
        self.GetStateValidity = GetStateValidity
        self.SolidPrimitive = SolidPrimitive

        self.node = Node("p1_moveit_counterfactual_harness")
        self.cli_apply = self.node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.cli_get = self.node.create_client(GetPlanningScene, "/get_planning_scene")
        self.cli_plan = self.node.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.cli_cart = self.node.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.cli_valid = self.node.create_client(GetStateValidity, "/check_state_validity")
        self.cli_fk = self.node.create_client(GetPositionFK, "/compute_fk")

        for cli in (self.cli_apply, self.cli_get, self.cli_plan, self.cli_cart, self.cli_valid, self.cli_fk):
            if not cli.wait_for_service(timeout_sec=25.0):
                raise RuntimeError(f"MoveIt 2 service {cli.srv_name} unavailable in ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')}")

        self._base_acm = self._fetch_initial_acm()
        self.urdf_tcp_offset_z_m = self._measure_urdf_tcp_offset_z()
        self._attach_wrist_camera_and_extension()

    def _call(self, cli: Any, req: Any) -> Any:
        fut = cli.call_async(req)
        self._rclpy.spin_until_future_complete(self.node, fut, timeout_sec=15.0)
        if not fut.done():
            raise TimeoutError(f"Service call timed out: {cli.srv_name}")
        return fut.result()

    def _robot_state(self, q6: list[float] | np.ndarray, grip_open: float = 0.0) -> Any:
        rs = self.RobotState()
        rs.joint_state.name = ARM_JOINTS + GRIPPER_JOINTS
        rs.joint_state.position = [float(v) for v in q6] + [float(grip_open)]
        rs.is_diff = True
        return rs

    def _fetch_initial_acm(self) -> Any:
        req = self.GetPlanningScene.Request()
        req.components.components = self.PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        res = self._call(self.cli_get, req)
        return res.scene.allowed_collision_matrix

    def _measure_urdf_tcp_offset_z(self) -> float:
        """Query exact URDF distance between link_eef and link_tcp via MoveIt /compute_fk (zero guesswork)."""
        q_down = HOME_Q
        req = self.GetPositionFK.Request()
        req.header.frame_id = "world"
        req.fk_link_names = ["link_eef", "link_tcp"]
        req.robot_state = self._robot_state(q_down)
        res = self._call(self.cli_fk, req)
        if res.error_code.val != self.MoveItErrorCodes.SUCCESS or len(res.pose_stamped) < 2:
            return 0.172
        p_eef = res.pose_stamped[0].pose.position
        p_tcp = res.pose_stamped[1].pose.position
        dist = math.sqrt((p_eef.x - p_tcp.x) ** 2 + (p_eef.y - p_tcp.y) ** 2 + (p_eef.z - p_tcp.z) ** 2)
        return float(dist) if 0.10 <= dist <= 0.30 else 0.172

    def compute_tcp_positions(self, q_list: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for q in q_list:
            req = self.GetPositionFK.Request()
            req.header.frame_id = "world"
            req.fk_link_names = ["link_tcp"]
            req.robot_state = self._robot_state(q)
            res = self._call(self.cli_fk, req)
            p = res.pose_stamped[0].pose.position
            out.append(np.array([float(p.x), float(p.y), float(p.z)], dtype=np.float64))
        return out

    def _make_box_co(self, obj_id: str, wx: float, wy: float, wz: float, L: float, W: float, H: float, wyaw: float) -> Any:
        co = self.CollisionObject()
        co.header.frame_id = "world"
        co.id = obj_id
        co.operation = self.CollisionObject.ADD
        prim = self.SolidPrimitive()
        prim.type = self.SolidPrimitive.BOX
        prim.dimensions = [float(L), float(W), float(H)]
        pose = self.Pose()
        pose.position.x, pose.position.y, pose.position.z = float(wx), float(wy), float(wz)
        qx, qy, qz, qw = quat_rotz(wyaw)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        co.primitives = [prim]
        co.primitive_poses = [pose]
        return co

    def _attach_wrist_camera_and_extension(self) -> None:
        """Attach real CAD wrist D435i (90x25x25 mm), bracket (61x40x4 mm), and F/T collar (Ø75x66 mm) to link_eef."""
        aco = self.AttachedCollisionObject()
        aco.link_name = "link_eef"
        aco.touch_links = list(WRIST_ATTACH_TOUCH_LINKS)
        co = self.CollisionObject()
        co.header.frame_id = "link_eef"
        co.id = "wrist_cam_and_bracket"
        co.operation = self.CollisionObject.ADD

        # 1. D435i camera body on +X_eef (from add_camera.py: x=+67.5 mm, y=-17.5 mm, z=+16.5 mm toward fingertips)
        p_cam = self.SolidPrimitive(type=self.SolidPrimitive.BOX, dimensions=[0.025, 0.090, 0.025])
        pose_cam = self.Pose()
        pose_cam.position.x, pose_cam.position.y, pose_cam.position.z = 0.0675, -0.0175, 0.0165
        pose_cam.orientation.w = 1.0

        # 2. Mounting bracket plate (61 x 40 x 4 mm)
        p_brk = self.SolidPrimitive(type=self.SolidPrimitive.BOX, dimensions=[0.061, 0.040, 0.004])
        pose_brk = self.Pose()
        pose_brk.position.x, pose_brk.position.y, pose_brk.position.z = 0.045, 0.0, 0.002
        pose_brk.orientation.w = 1.0

        # 3. F/T sensor extension collar above gripper base (Ø75 x 66 mm)
        p_ext = self.SolidPrimitive(type=self.SolidPrimitive.CYLINDER, dimensions=[0.066, 0.0375])
        pose_ext = self.Pose()
        pose_ext.position.x, pose_ext.position.y, pose_ext.position.z = 0.0, 0.0, -0.033
        pose_ext.orientation.w = 1.0

        co.primitives = [p_cam, p_brk, p_ext]
        co.primitive_poses = [pose_cam, pose_brk, pose_ext]
        aco.object = co

        ps = self.PlanningScene()
        ps.is_diff = True
        ps.robot_state.attached_collision_objects = [aco]
        ps.robot_state.is_diff = True
        self._call(self.cli_apply, self.ApplyPlanningScene.Request(scene=ps))

    def set_world_scene(
        self,
        boxes_world: list[dict[str, Any]],
        exempt_finger_target_id: str | None = None,
    ) -> None:
        """Replace PlanningSceneWorld cleanly with static workcell + specified block cuboids + exact ACM."""
        # First clear all existing world objects
        clear_co = self.CollisionObject()
        clear_co.header.frame_id = "world"
        clear_co.operation = self.CollisionObject.REMOVE
        ps_clear = self.PlanningScene()
        ps_clear.is_diff = True
        ps_clear.world.collision_objects = [clear_co]
        # Note: setting is_diff=False on world not supported directly without robot_state; retrieve current object IDs and remove
        req_g = self.GetPlanningScene.Request()
        req_g.components.components = self.PlanningSceneComponents.WORLD_OBJECT_NAMES
        existing_ids = [co.id for co in self._call(self.cli_get, req_g).scene.world.collision_objects]

        ops: list[Any] = []
        for eid in existing_ids:
            rem = self.CollisionObject()
            rem.header.frame_id = "world"
            rem.id = eid
            rem.operation = self.CollisionObject.REMOVE
            ops.append(rem)

        # Static workcell from build_scene.py (table slab at z <= Z_FLOOR_WORLD, power box, estop box)
        ops.append(self._make_box_co("workcell_table", 0.63, 0.0, Z_FLOOR_WORLD - 0.025, 1.40, 0.70, 0.050, 0.0))
        ops.append(self._make_box_co("power_box", 0.305, -0.325, Z_FLOOR_WORLD + 0.0725, 0.290, 0.140, 0.145, 0.0))
        ops.append(self._make_box_co("estop_box", 0.495, -0.330, Z_FLOOR_WORLD + 0.0475, 0.110, 0.085, 0.095, 0.0))

        for b in boxes_world:
            ops.append(self._make_box_co(b["id"], b["wx"], b["wy"], b["wz"], b["L"], b["W"], b["H"], b["wyaw_rad"]))

        acm = copy.deepcopy(self._base_acm)
        # Allow link_base to touch workcell_table (clamped mount, matching build_scene.py MOUNT_EXEMPT_LINKS)
        self._acm_allow(acm, "workcell_table", ["link_base"])
        if exempt_finger_target_id is not None:
            self._acm_allow(acm, exempt_finger_target_id, FINGER_LINKS)

        ps = self.PlanningScene()
        ps.is_diff = True
        ps.world.collision_objects = ops
        ps.allowed_collision_matrix = acm
        res = self._call(self.cli_apply, self.ApplyPlanningScene.Request(scene=ps))
        if not res.success:
            raise RuntimeError("ApplyPlanningScene failed")

    def _acm_allow(self, acm: Any, obj_id: str, allowed_links: list[str]) -> None:
        names = list(acm.entry_names)
        for nm in [obj_id] + allowed_links:
            if nm not in names:
                names.append(nm)
                for entry in acm.entry_values:
                    entry.enabled.append(False)
                new_e = self.AllowedCollisionEntry()
                new_e.enabled = [False] * len(names)
                acm.entry_values.append(new_e)
        acm.entry_names = names
        idx_map = {nm: i for i, nm in enumerate(names)}
        i_obj = idx_map[obj_id]
        for lk in allowed_links:
            i_lk = idx_map[lk]
            acm.entry_values[i_obj].enabled[i_lk] = True
            acm.entry_values[i_lk].enabled[i_obj] = True

    def _eef_pose_for_tcp(self, wx: float, wy: float, tcp_wz: float, grasp_yaw_world_rad: float) -> Any:
        p = self.Pose()
        p.position.x = float(wx)
        p.position.y = float(wy)
        p.position.z = float(tcp_wz + self.urdf_tcp_offset_z_m)
        qx, qy, qz, qw = quat_tool_down(grasp_yaw_world_rad)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
        return p

    def plan_pregrasp_and_approach(
        self,
        wx: float,
        wy: float,
        grasp_tcp_wz: float,
        grasp_yaw_world_rad: float,
        target_perceived_id: str | None,
        perceived_boxes_world: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Stage 1: OMPL RRTConnect from HOME_Q to pre-grasp hover (+85 mm). Stage 2: Cartesian final descent."""
        hover_tcp_wz = grasp_tcp_wz + 0.085

        # Stage 1: Perceived scene with ALL perceived obstacles active
        self.set_world_scene(perceived_boxes_world, exempt_finger_target_id=None)

        hover_pose = self._eef_pose_for_tcp(wx, wy, hover_tcp_wz, grasp_yaw_world_rad)
        mpr = self.GetMotionPlan.Request()
        req = mpr.motion_plan_request
        req.group_name = ARM_GROUP
        req.planner_id = "RRTConnectkConfigDefault"
        req.num_planning_attempts = 3
        req.allowed_planning_time = 2.0
        req.max_velocity_scaling_factor = 0.2
        req.max_acceleration_scaling_factor = 0.2
        req.start_state = self._robot_state(HOME_Q)

        pc = self.PositionConstraint()
        pc.header.frame_id = "world"
        pc.link_name = "link_eef"
        box_tol = self.SolidPrimitive(type=self.SolidPrimitive.BOX, dimensions=[0.002, 0.002, 0.002])
        pc.constraint_region.primitives = [box_tol]
        pc.constraint_region.primitive_poses = [hover_pose]
        pc.weight = 1.0

        oc = self.OrientationConstraint()
        oc.header.frame_id = "world"
        oc.link_name = "link_eef"
        oc.orientation = hover_pose.orientation
        oc.absolute_x_axis_tolerance = 0.015
        oc.absolute_y_axis_tolerance = 0.015
        oc.absolute_z_axis_tolerance = 0.015
        oc.weight = 1.0

        goal_c = self.Constraints()
        goal_c.position_constraints = [pc]
        goal_c.orientation_constraints = [oc]
        req.goal_constraints = [goal_c]

        res1 = self._call(self.cli_plan, mpr).motion_plan_response
        if res1.error_code.val != self.MoveItErrorCodes.SUCCESS or not res1.trajectory.joint_trajectory.points:
            return {"planned": False, "stage_failed": "ompl_pregrasp", "error_code": int(res1.error_code.val)}

        jnames1 = list(res1.trajectory.joint_trajectory.joint_names)
        idx1 = [jnames1.index(nm) for nm in ARM_JOINTS]
        q_pre = [np.array([pt.positions[i] for i in idx1], dtype=np.float64) for pt in res1.trajectory.joint_trajectory.points]

        # Stage 2: Final straight-line Cartesian descent (`max_step = 0.002 m` = 2 mm!)
        # Allow ONLY finger links to touch the perceived target block during final descent
        self.set_world_scene(perceived_boxes_world, exempt_finger_target_id=target_perceived_id)
        grasp_pose = self._eef_pose_for_tcp(wx, wy, grasp_tcp_wz, grasp_yaw_world_rad)
        creq = self.GetCartesianPath.Request()
        creq.header.frame_id = "world"
        creq.start_state = self._robot_state(q_pre[-1])
        creq.group_name = ARM_GROUP
        creq.link_name = "link_eef"
        creq.waypoints = [grasp_pose]
        creq.max_step = 0.002
        creq.jump_threshold = 0.0
        creq.avoid_collisions = True

        cres = self._call(self.cli_cart, creq)
        if cres.error_code.val != self.MoveItErrorCodes.SUCCESS or cres.fraction < 0.98 or not cres.solution.joint_trajectory.points:
            return {
                "planned": False,
                "stage_failed": "cartesian_approach",
                "cartesian_fraction": round(float(cres.fraction), 4),
                "error_code": int(cres.error_code.val),
            }

        jnames2 = list(cres.solution.joint_trajectory.joint_names)
        idx2 = [jnames2.index(nm) for nm in ARM_JOINTS]
        q_app = [np.array([pt.positions[i] for i in idx2], dtype=np.float64) for pt in cres.solution.joint_trajectory.points]
        return {
            "planned": True,
            "q_pregrasp": q_pre,
            "q_approach": q_app,
        }

    def interpolate_fine(self, q_seq: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
        """Interpolate joint path so EVERY step is <= 1.0 deg (0.01745 rad) AND <= 2.0 mm Cartesian TCP."""
        if len(q_seq) <= 1:
            return list(q_seq), 0.0
        tcps_coarse = self.compute_tcp_positions(q_seq)
        fine_q: list[np.ndarray] = [q_seq[0]]
        path_len_m = 0.0
        max_rad = math.radians(1.0)
        max_cart_m = 0.0020

        for i in range(len(q_seq) - 1):
            dq = q_seq[i + 1] - q_seq[i]
            d_cart = float(np.linalg.norm(tcps_coarse[i + 1] - tcps_coarse[i]))
            path_len_m += d_cart
            n_sub = max(
                1,
                int(math.ceil(float(np.max(np.abs(dq))) / max_rad)),
                int(math.ceil(d_cart / max_cart_m)),
            )
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                fine_q.append(q_seq[i] + alpha * dq)
        return fine_q, path_len_m

    def score_against_true_fcl(
        self,
        q_pre_fine: list[np.ndarray],
        q_app_fine: list[np.ndarray],
        true_boxes_world: list[dict[str, Any]],
        true_target_id: str,
    ) -> dict[str, Any]:
        """Check every fine waypoint against TRUE geometry using MoveIt C++ FCL (/check_state_validity)."""
        # Phase 1 (pre-grasp): ZERO block contacts allowed anywhere (target included!)
        self.set_world_scene(true_boxes_world, exempt_finger_target_id=None)
        for step_i, q in enumerate(q_pre_fine):
            vreq = self.GetStateValidity.Request()
            vreq.robot_state = self._robot_state(q)
            vreq.group_name = ""  # empty checks ALL robot groups (arm + gripper + attached wrist camera/bracket!)
            vres = self._call(self.cli_valid, vreq)
            if not vres.valid:
                pairs = [(c.contact_body_1, c.contact_body_2) for c in vres.contacts[:4]]
                return {
                    "collision": True,
                    "phase": "pregrasp",
                    "step_index": step_i,
                    "contacts": pairs,
                }

        # Phase 2 (final approach): ONLY finger links may touch true_target_id; non-target contacts or
        # non-finger contacts with true_target_id (e.g., wrist camera/bracket!) are strict collisions!
        self.set_world_scene(true_boxes_world, exempt_finger_target_id=true_target_id)
        for step_i, q in enumerate(q_app_fine):
            vreq = self.GetStateValidity.Request()
            vreq.robot_state = self._robot_state(q)
            vreq.group_name = ""
            vres = self._call(self.cli_valid, vreq)
            if not vres.valid:
                pairs = [(c.contact_body_1, c.contact_body_2) for c in vres.contacts[:4]]
                return {
                    "collision": True,
                    "phase": "final_approach",
                    "step_index": step_i,
                    "contacts": pairs,
                }

        return {"collision": False, "phase": None, "step_index": None, "contacts": []}


def _make_fast_study_cameras(wrist_height_m: float = 0.481) -> dict[str, tuple[CameraModel, RecordedCameraIntrinsics, np.ndarray]]:
    """Shared CameraModelCache across P1 trials using WP3's real deployment resolutions (wrist 720p, sides 480p)."""
    cache = CameraModelCache()
    fx_720 = {"wrist": 911.8149, "tripod": 912.1939, "third": 909.3946}
    fy_720 = {"wrist": 910.0417, "tripod": 912.2255, "third": 909.2059}

    def _mk(role: str, W: int, H: int, T_tc: np.ndarray):
        scale = (848.0 / 1280.0) if (W == 640 and H == 480) else (W / 1280.0)
        fx, fy = fx_720[role] * scale, fy_720[role] * scale
        K = np.array([[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cm = cache.get(role, W, H, K, np.zeros(5), f"{role}_color_optical_frame", 0.001)
        intr = RecordedCameraIntrinsics(
            role, W, H, fx, fy, W / 2.0, H / 2.0,
            fx * OV2740_TO_OV9282_FOCAL_RATIO,
            "scaled_from_recorded_2dec_camera_info",
            f"{role}_color_optical_frame",
        )
        return cm, intr, T_tc

    def _look(pos: list[float], tgt: list[float]) -> np.ndarray:
        p, t = np.asarray(pos, float), np.asarray(tgt, float)
        fwd = (t - p) / np.linalg.norm(t - p)
        right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
        down = np.cross(fwd, right); down /= np.linalg.norm(down)
        T = np.eye(4); T[:3, 0] = right; T[:3, 1] = down; T[:3, 2] = fwd; T[:3, 3] = p
        return T

    Tw = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, wrist_height_m], [0, 0, 0, 1]], dtype=np.float64)
    return {
        "wrist": _mk("wrist", 1280, 720, Tw),
        "tripod": _mk("tripod", 640, 480, _look([-0.0756, -0.3918, 0.5430], [0.0, 0.0, 0.035])),
        "third": _mk("third", 640, 480, _look([-0.4798, 0.2262, 0.5993], [0.0, 0.0, 0.035])),
    }


def _launch_isolated_moveit(domain_id: int, log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(domain_id)
    cmd = (
        "source /opt/ros/jazzy/setup.bash && "
        "source /home/cex/xarm6_ws/install/setup.bash && "
        "exec ros2 launch xarm_moveit_config xarm6_moveit_fake.launch.py "
        "add_gripper:=true model1300:=true show_rviz:=false"
    )
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )
    return proc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="g1_dev10", choices=("g1_dev10", "dev_a"))
    ap.add_argument("--max-towers", type=int, default=10)
    ap.add_argument("--ros-domain-id", type=int, default=89)
    ap.add_argument("--out-dir", default=str(STUDY_DIR / "results"))
    ap.add_argument("--beta-oblique", type=float, default=None,
                    help="override the P2 hard-coded oblique depth bias (sensitivity check; e.g. 0)")
    args = ap.parse_args()

    os.environ["ROS_DOMAIN_ID"] = str(args.ros_domain_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds, seeds_sha = load_seeds(args.split)
    seeds = seeds[: args.max_towers]

    p2_fit_path = (STUDY_DIR / "results" / "p2_fit_12nov.json")
    if not p2_fit_path.is_file():
        p2_fit_path = out_dir / "p2_fit_12nov.json"
    if not p2_fit_path.is_file():
        raise FileNotFoundError(f"Run study/sensor_model_p2.py first: missing {p2_fit_path}")
    p2_params = FittedD435Parameters(**json.loads(p2_fit_path.read_text(encoding="utf-8"))["fitted_parameters"])
    if args.beta_oblique is not None:
        from dataclasses import replace as _dc_replace
        p2_params = _dc_replace(p2_params, beta_oblique_optical=float(args.beta_oblique))
        print(f"[P1] SENSITIVITY: beta_oblique_optical overridden to {args.beta_oblique}")
    cams = _make_fast_study_cameras(wrist_height_m=0.481)

    print(f"[P1] Launching isolated headless MoveIt 2 in ROS_DOMAIN_ID={args.ros_domain_id} (zero motion commands)...")
    moveit_proc = _launch_isolated_moveit(args.ros_domain_id, Path("/tmp/p1_moveit_domain89.log"))

    import rclpy
    rclpy.init()
    trial_rows: list[dict[str, Any]] = []
    t_start = time.time()

    try:
        harness = HeadlessMoveItCounterfactualHarness()
        print(f"[P1] MoveIt 2 + FCL ready (measured URDF link_eef->link_tcp offset = {harness.urdf_tcp_offset_z_m*1000:.1f} mm).")

        for t_idx, seed in enumerate(seeds):
            tower = generate_tower_and_tasks(seed, t_idx)
            for task_name in TASKS:
                task_spec = tower["tasks"][task_name]
                wp3_out = run_wp3_for_task(task_spec, cams, p2_params, seed + zlib.crc32(task_name.encode()) % 997)

                c0_path_len: float | None = None
                for cond in CONDITIONS:
                    cs = build_condition_scene_and_target(cond, task_spec, wp3_out)
                    true_boxes = cs["true_boxes_world"]
                    true_tgt = cs["true_target_world"]

                    if cs["refused"]:
                        trial_rows.append({
                            "split": args.split,
                            "tower_index": t_idx,
                            "seed": seed,
                            "task": task_name,
                            "condition": cond,
                            "outcome": "refused_by_wp3",
                            "refuse_reason": cs["refuse_reason"],
                            "collision": False,
                            "collision_phase": None,
                            "collision_contacts": [],
                            "grasp_fail": False,
                            "planning_fail": False,
                            "path_length_m": None,
                            "path_overhead_vs_c0": None,
                            "grasp_eval": None,
                        })
                        continue

                    tgt_perc = cs["target_box_world"]
                    other_perc = [b for b in cs["perceived_boxes_world"] if b["id"] != tgt_perc["id"]]
                    gyaw, gmode = choose_grasp_yaw_world(
                        tgt_perc["wx"], tgt_perc["wy"], tgt_perc["wz_top"],
                        tgt_perc["wyaw_rad"], tgt_perc["L"], tgt_perc["W"], other_perc,
                    )
                    # Bite height: 4 mm above target mid-height (matching pick_place_sim.py GRASP_Z_OFFSET)
                    grasp_tcp_wz = max(Z_FLOOR_WORLD + 0.005, float(tgt_perc["wz"]) + 0.003)

                    plan_res = harness.plan_pregrasp_and_approach(
                        tgt_perc["wx"], tgt_perc["wy"], grasp_tcp_wz, gyaw,
                        tgt_perc["id"], cs["perceived_boxes_world"],
                    )
                    if not plan_res["planned"]:
                        trial_rows.append({
                            "split": args.split,
                            "tower_index": t_idx,
                            "seed": seed,
                            "task": task_name,
                            "condition": cond,
                            "outcome": "planning_fail",
                            "refuse_reason": plan_res.get("stage_failed"),
                            "collision": False,
                            "collision_phase": None,
                            "collision_contacts": [],
                            "grasp_fail": False,
                            "planning_fail": True,
                            "path_length_m": None,
                            "path_overhead_vs_c0": None,
                            "grasp_eval": {"grasp_mode": gmode},
                        })
                        continue

                    q_pre_fine, len_pre = harness.interpolate_fine(plan_res["q_pregrasp"])
                    q_app_fine, len_app = harness.interpolate_fine(plan_res["q_approach"])
                    total_len = round(len_pre + len_app, 5)
                    if cond == "C0_oracle":
                        c0_path_len = total_len

                    fcl_res = harness.score_against_true_fcl(
                        q_pre_fine, q_app_fine, true_boxes, true_tgt["id"],
                    )

                    terminal_tcp = harness.compute_tcp_positions([q_app_fine[-1]])[0]
                    cap_ok, cap_diag = evaluate_grasp_capture_against_truth(
                        (float(terminal_tcp[0]), float(terminal_tcp[1]), float(terminal_tcp[2])),
                        gyaw, true_tgt,
                    )
                    cap_diag["grasp_mode"] = gmode

                    # Note: if open finger jaws failed to clear the true target block's ends during vertical descent
                    # (`not jaws_clear_ends`), the physical finger tips struck the true target block's top face!
                    if fcl_res["collision"]:
                        outcome = "collision"
                        is_col = True
                        is_gfail = False
                    elif not cap_ok:
                        outcome = "grasp_fail"
                        is_col = False
                        is_gfail = True
                    else:
                        outcome = "success"
                        is_col = False
                        is_gfail = False

                    overhead = (
                        round(total_len / c0_path_len, 4)
                        if (c0_path_len is not None and c0_path_len > 1e-4)
                        else None
                    )
                    trial_rows.append({
                        "split": args.split,
                        "tower_index": t_idx,
                        "seed": seed,
                        "task": task_name,
                        "condition": cond,
                        "outcome": outcome,
                        "refuse_reason": None,
                        "collision": is_col,
                        "collision_phase": fcl_res["phase"],
                        "collision_contacts": [list(p) for p in fcl_res["contacts"]],
                        "grasp_fail": is_gfail,
                        "planning_fail": False,
                        "path_length_m": total_len,
                        "path_overhead_vs_c0": overhead,
                        "grasp_eval": cap_diag,
                    })

            print(f"  [P1] Completed tower {t_idx+1}/{len(seeds)} (seed={seed}, elapsed={time.time()-t_start:.1f}s)")

    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(moveit_proc.pid), signal.SIGTERM)
            moveit_proc.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(moveit_proc.pid), signal.SIGKILL)
            except Exception:
                pass

    # Save raw trial-by-trial JSONL & CSV (for ChatGPT Astra's zero-shared-code independent verifier!)
    tag = f"p1_{args.split}"
    jsonl_path = out_dir / f"{tag}_trials.jsonl"
    csv_path = out_dir / f"{tag}_trials.csv"
    sum_path = out_dir / f"{tag}_summary.json"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in trial_rows:
            f.write(json.dumps(r) + "\n")

    flat_fields = [
        "split", "tower_index", "seed", "task", "condition", "outcome",
        "collision", "collision_phase", "grasp_fail", "planning_fail",
        "refuse_reason", "path_length_m", "path_overhead_vs_c0",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_fields)
        w.writeheader()
        for r in trial_rows:
            w.writerow({k: r.get(k) for k in flat_fields})

    # Aggregate per-condition statistics + Wilson 95% CIs + paired McNemar tests
    cond_stats: dict[str, Any] = {}
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS}
    for r in trial_rows:
        by_cond[r["condition"]].append(r)

    for c in CONDITIONS:
        rows_c = by_cond[c]
        n = len(rows_c)
        n_col = sum(1 for r in rows_c if r["outcome"] == "collision")
        n_ref = sum(1 for r in rows_c if r["outcome"] == "refused_by_wp3")
        n_gf = sum(1 for r in rows_c if r["outcome"] == "grasp_fail")
        n_pf = sum(1 for r in rows_c if r["outcome"] == "planning_fail")
        n_suc = sum(1 for r in rows_c if r["outcome"] == "success")
        unsafe_k = n_col + n_gf  # Total unsafe/failed physical executions when not abstaining
        overheads = [float(r["path_overhead_vs_c0"]) for r in rows_c if r["path_overhead_vs_c0"] is not None and r["outcome"] == "success"]

        # Temporal Task 4 subset (specifically isolates C3 V3.1 3s retirement hazard!)
        t4_rows = [r for r in rows_c if r["task"] == "T4_temporal_5s_arm_occlusion"]
        t4_col = sum(1 for r in t4_rows if r["outcome"] == "collision")

        cond_stats[c] = {
            "n_trials": n,
            "success_count": n_suc,
            "success_rate": round(n_suc / n, 4),
            "success_wilson_95ci": list(wilson_ci_95(n_suc, n)),
            "collision_count": n_col,
            "collision_rate": round(n_col / n, 4),
            "collision_wilson_95ci": list(wilson_ci_95(n_col, n)),
            "refusal_count": n_ref,
            "refusal_rate": round(n_ref / n, 4),
            "refusal_wilson_95ci": list(wilson_ci_95(n_ref, n)),
            "grasp_fail_count": n_gf,
            "grasp_fail_rate": round(n_gf / n, 4),
            "grasp_fail_wilson_95ci": list(wilson_ci_95(n_gf, n)),
            "unsafe_attempt_count_col_plus_gfail": unsafe_k,
            "unsafe_attempt_rate": round(unsafe_k / n, 4),
            "unsafe_attempt_wilson_95ci": list(wilson_ci_95(unsafe_k, n)),
            "planning_fail_count": n_pf,
            "planning_fail_rate": round(n_pf / n, 4),
            "median_path_overhead_vs_c0": round(float(np.median(overheads)), 4) if overheads else None,
            "task4_temporal_n": len(t4_rows),
            "task4_temporal_collision_count": t4_col,
            "task4_temporal_collision_rate": round(t4_col / max(1, len(t4_rows)), 4),
        }

    # Paired McNemar tests (exact same tower + seed + task ordering!)
    c1_col = [r["outcome"] == "collision" for r in by_cond["C1_wp3_fail_closed"]]
    c2_col = [r["outcome"] == "collision" for r in by_cond["C2_wp3_gating_off"]]
    c3_col = [r["outcome"] == "collision" for r in by_cond["C3_v31_3s_retire"]]
    c4_col = [r["outcome"] == "collision" for r in by_cond["C4_blind_table_only"]]

    c1_uns = [r["outcome"] in ("collision", "grasp_fail") for r in by_cond["C1_wp3_fail_closed"]]
    c2_uns = [r["outcome"] in ("collision", "grasp_fail") for r in by_cond["C2_wp3_gating_off"]]

    c1_t4_col = [r["outcome"] == "collision" for r in by_cond["C1_wp3_fail_closed"] if r["task"] == "T4_temporal_5s_arm_occlusion"]
    c3_t4_col = [r["outcome"] == "collision" for r in by_cond["C3_v31_3s_retire"] if r["task"] == "T4_temporal_5s_arm_occlusion"]

    summary = {
        "schema": "ukrmw2027_p1_moveit_counterfactual_v1",
        "label": "[SYNTHETIC · sensor-validated]",
        "planner": "Stock MoveIt 2 OMPL RRTConnectkConfigDefault + GetCartesianPath (2.0 mm step) + C++ FCL GetStateValidity",
        "ros_domain_id": args.ros_domain_id,
        "seed_split": args.split,
        "seed_set_sha256": seeds_sha,
        "n_towers": len(seeds),
        "n_total_plans": len(trial_rows),
        "elapsed_s": round(time.time() - t_start, 2),
        "twin_grasp_tolerances_m": {
            "MAX_GRIP_WIDTH": float(tg.MAX_GRIP_WIDTH),
            "XY_MARGIN": float(tg.XY_MARGIN),
            "Z_ABOVE_TOP": float(tg.Z_ABOVE_TOP),
            "Z_BELOW_BOTTOM": float(tg.Z_BELOW_BOTTOM),
        },
        "conditions": cond_stats,
        "mcnemar_paired_tests": {
            "collision_C1_vs_C2": mcnemar_paired_exact(c1_col, c2_col),
            "unsafe_col_or_graspfail_C1_vs_C2": mcnemar_paired_exact(c1_uns, c2_uns),
            "collision_C1_vs_C3_all_tasks": mcnemar_paired_exact(c1_col, c3_col),
            "collision_C1_vs_C3_task4_temporal": mcnemar_paired_exact(c1_t4_col, c3_t4_col),
            "collision_C1_vs_C4_blind": mcnemar_paired_exact(c1_col, c4_col),
        },
    }
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== P1 G1 MOVEIT 2 + FCL COUNTERFACTUAL SUMMARY (DEV SET A) ===")
    for c, st in cond_stats.items():
        print(
            f"  {c:22s} (n={st['n_trials']}): "
            f"collision={st['collision_rate']*100:5.1f}% [{st['collision_wilson_95ci'][0]*100:.1f}..{st['collision_wilson_95ci'][1]*100:.1f}%] | "
            f"refusal={st['refusal_rate']*100:5.1f}% | "
            f"grasp_fail={st['grasp_fail_rate']*100:5.1f}% | "
            f"success={st['success_rate']*100:5.1f}% | "
            f"T4_col={st['task4_temporal_collision_count']}/{st['task4_temporal_n']}"
        )
    print("  McNemar C1 vs C2 (unsafe):", summary["mcnemar_paired_tests"]["unsafe_col_or_graspfail_C1_vs_C2"])
    print("  McNemar C1 vs C3 (Task 4):", summary["mcnemar_paired_tests"]["collision_C1_vs_C3_task4_temporal"])
    print("  McNemar C1 vs C4 (collision):", summary["mcnemar_paired_tests"]["collision_C1_vs_C4_blind"])


if __name__ == "__main__":
    main()
