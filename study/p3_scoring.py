#!/usr/bin/env python3
"""P3 slot-claim scorer shared by the simulated predictions and the real Thursday recordings.

Both sides are reduced to the same input: a `wp3_scene_observation_v2.1`-shaped dict (tracks,
ambiguous_clusters, slot_occupancies). The simulator builds that dict from an EpochResult; the real side
reads it from `/wp3_live/scene_observation`. The scorer never sees how the dict was produced, so the
predicted-vs-real comparison applies one rule set to both.

What WP3 makes claims about (by design, `policies._prepare_side_view_and_slots`):
  * FACADE: tower layers 1..4 (`layers=min(4, block.layers)`), from the side camera, per slot:
    OCCUPIED | DISPLACED | RECESSED | OBSERVED_EMPTY | UNKNOWN.
  * TOP: the top layer, from block poses (tracks) and ambiguous clusters.
  * Layers 5..N-1 are not reported. Edits there are scored as NOT_COVERED, which is a property of the
    design, not a miss.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

SCORER_VERSION = "p3_scoring_v1"
FACADE_LAYERS = 4           # policies.py: detect_side_facade_slots(..., layers=min(4, block.layers))
PUSH_TRUTH_MM = 2.5         # truth class boundary FLUSH / PUSHED
PUSH_EST_MM = 2.5           # estimated along-axis offset above which a top-layer pose counts as PUSHED
TOP_Z_GATE_M = 0.010
TOP_LATERAL_GATE_M = 0.010
TOP_AXIAL_GATE_M = 0.025    # max push 15 mm + margin
TOP_YAW_GATE_DEG = 20.0
FRESH_TRACK_STATES = ("MEASURED", "DISPLACED")

OUTCOMES = ("correct", "abstain", "push_error", "false_present", "false_empty", "not_covered")


@dataclass(frozen=True)
class TowerGeometry:
    """Where the tower is and how big its blocks are (setup facts, not outcomes)."""
    origin_xy_m: tuple[float, float] = (0.0, 0.0)   # must equal WP3 RuntimeConfig.row_origin_xyz_m[:2]
    yaw_rad: float = 0.0                              # must equal radians(RuntimeConfig.row_yaw_deg)
    block_l_m: float = 0.075
    block_w_m: float = 0.025
    block_h_m: float = 0.015
    pitch_m: float = 0.0252                           # block width + stacking clearance


def truth_class(slot_state: dict[str, Any]) -> str:
    if not slot_state["present"]:
        return "EMPTY"
    return "PUSHED" if abs(float(slot_state["push_mm"])) >= PUSH_TRUTH_MM else "FLUSH"   # signed: either direction


def _slot_frame(geom: TowerGeometry, layer: int, slot: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """Nominal (unpushed) centre and push axis of slot 0..2 in the table frame.

    Odd layers: blocks along the tower +x axis, slots spread along +y. Even layers: rotated 90 degrees.
    Same convention as side_verifier._build_slot_ray_cache (slot index there = slot - 1).
    """
    odd = layer % 2 == 1
    off = (slot - 1) * geom.pitch_m
    local = (0.0, off) if odd else (off, 0.0)
    axis_local = (1.0, 0.0) if odd else (0.0, 1.0)
    c, s = math.cos(geom.yaw_rad), math.sin(geom.yaw_rad)
    cen = (geom.origin_xy_m[0] + c * local[0] - s * local[1], geom.origin_xy_m[1] + s * local[0] + c * local[1])
    axis = (c * axis_local[0] - s * axis_local[1], s * axis_local[0] + c * axis_local[1])
    return cen, axis


def extract_claims(obs: dict[str, Any], n_layers: int, geom: TowerGeometry) -> dict[str, dict[str, Any]]:
    """Turn one scene observation into per-slot claims keyed 'L{layer:02d}S{slot}' (slot 0..2)."""
    claims: dict[str, dict[str, Any]] = {}

    facade = {}
    for s in obs.get("slot_occupancies", []) or []:
        facade[(int(s["layer"]), int(s["slot"]) + 1)] = str(s["state"])
    fmap = {"OCCUPIED": "PRESENT_FLUSH", "DISPLACED": "PRESENT_PUSHED", "RECESSED": "PRESENT_PUSHED",
            "OBSERVED_EMPTY": "EMPTY", "UNKNOWN": "UNKNOWN"}
    for layer in range(1, min(FACADE_LAYERS, n_layers) + 1):
        if layer == n_layers:
            continue
        for slot in (0, 1, 2):
            raw = facade.get((layer, slot))
            claims[f"L{layer:02d}S{slot}"] = {
                "region": "FACADE", "wp3_raw": raw,
                "claim": fmap.get(raw, "NOT_REPORTED") if raw is not None else "NOT_REPORTED",
            }

    top_z = n_layers * geom.block_h_m
    poses = []
    for t in obs.get("tracks", []) or []:
        if str(t.get("state", "MEASURED")) not in FRESH_TRACK_STATES:
            continue
        p = t["pose_table_m"]
        poses.append((float(p[0]), float(p[1]), float(t["z_top_table_rel_m"]), float(t.get("yaw_rad", 0.0))))
    ambs = obs.get("ambiguous_clusters", []) or []
    for slot in (0, 1, 2):
        cen, axis = _slot_frame(geom, n_layers, slot)
        hits = []
        for (x, y, zt, yaw) in poses:
            if abs(zt - top_z) > TOP_Z_GATE_M:
                continue
            dx, dy = x - cen[0], y - cen[1]
            axial = dx * axis[0] + dy * axis[1]
            lateral = -dx * axis[1] + dy * axis[0]
            if abs(lateral) <= TOP_LATERAL_GATE_M and abs(axial) <= TOP_AXIAL_GATE_M:
                yaw_axis = math.atan2(axis[1], axis[0])
                dyaw = abs((math.degrees(yaw - yaw_axis) + 90.0) % 180.0 - 90.0)
                hits.append((axial, dyaw))
        if len(hits) == 1:
            axial, dyaw = hits[0]
            if dyaw > TOP_YAW_GATE_DEG:
                claim = "PRESENT_OTHER"
            else:
                claim = "PRESENT_PUSHED" if abs(axial) * 1000.0 >= PUSH_EST_MM else "PRESENT_FLUSH"
            claims[f"L{n_layers:02d}S{slot}"] = {"region": "TOP", "claim": claim,
                                                 "est_push_mm": round(axial * 1000.0, 2), "yaw_err_deg": round(dyaw, 2)}
        elif len(hits) > 1:
            claims[f"L{n_layers:02d}S{slot}"] = {"region": "TOP", "claim": "PRESENT_MULTI", "n_hits": len(hits)}
        else:
            amb = False
            for a in ambs:
                ex, ey = a["envelope_xy_m"]
                sx, sy = (float(v) / 1000.0 for v in a.get("span_mm", (0.0, 0.0)))
                if abs(float(a.get("top_z_m", top_z)) - top_z) <= 2 * TOP_Z_GATE_M and \
                        abs(cen[0] - ex) <= 0.5 * max(sx, sy) and abs(cen[1] - ey) <= 0.5 * max(sx, sy):
                    amb = True
                    break
            claims[f"L{n_layers:02d}S{slot}"] = {"region": "TOP", "claim": "AMBIGUOUS" if amb else "NO_POSE"}
    return claims


def score_claims(claims: dict[str, dict[str, Any]], layers_state: dict[str, dict[str, dict[str, Any]]],
                 n_layers: int) -> dict[str, Any]:
    """Score every slot of the tower: claimed slots against truth; unclaimed slots as not_covered."""
    per_slot: dict[str, dict[str, Any]] = {}
    for layer in range(1, n_layers + 1):
        for slot in (0, 1, 2):
            key = f"L{layer:02d}S{slot}"
            truth = truth_class(layers_state[str(layer)][str(slot)])
            c = claims.get(key)
            if c is None:
                per_slot[key] = {"truth": truth, "claim": None, "outcome": "not_covered", "region": "UNREPORTED"}
                continue
            claim = c["claim"]
            if claim in ("UNKNOWN", "AMBIGUOUS", "NOT_REPORTED"):
                outcome = "abstain"
            elif claim == "NO_POSE":
                outcome = "correct" if truth == "EMPTY" else "abstain"
            elif claim == "EMPTY":
                outcome = "correct" if truth == "EMPTY" else "false_empty"
            elif truth == "EMPTY":
                outcome = "false_present"
            elif claim in ("PRESENT_OTHER", "PRESENT_MULTI"):
                outcome = "push_error"
            elif (claim == "PRESENT_PUSHED") == (truth == "PUSHED"):
                outcome = "correct"
            else:
                outcome = "push_error"
            per_slot[key] = {"truth": truth, "outcome": outcome, **c}
    counts = {o: 0 for o in OUTCOMES}
    by_region: dict[str, dict[str, int]] = {}
    for v in per_slot.values():
        counts[v["outcome"]] += 1
        r = by_region.setdefault(v["region"], {o: 0 for o in OUTCOMES})
        r[v["outcome"]] += 1
    return {"scorer": SCORER_VERSION, "counts": counts, "by_region": by_region, "per_slot": per_slot}
