"""Deterministic procedural scene sampler.

Every scene is a pure function of (campaign_seed, scene_index): re-running the same index gives the same scene,
so any row in a results table can be re-rendered with ``run_batch.py --replay <scene_id>``.

All geometry is in the ``jenga_table`` frame (metres, z up, table top at z = 0). Boxes use the P2 renderer's
format: dict(cx, cy, z0, z1, L, W, H, yaw_rad, color). The renderer supports yaw only (boxes stay upright), so
tilted, leaning or falling blocks are out of scope here; they need the general renderer from design option A.

Factors are sampled independently (a full random design), so the per-factor marginal failure rates in
summarize.py are unbiased. Values marked ASSUMED below are placeholders, not measurements.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# Official Jenga block nominal size (ASSUMED nominal; the lab blocks were never measured with calipers).
JENGA_LWH_M = (0.075, 0.025, 0.015)
CUBE_M = 0.045                  # 12 Nov wooden props (from preset historical_props_12nov)
STACK_CLEARANCE_M = 0.0002      # same as study/build_sheet_chain.py
XY_LIMIT_M = 0.12               # keep block centres inside WP3's default ROI (+/-0.16 m)

WOOD_LIGHT = (196, 174, 138)    # renderer default colour
WOOD_DARK = (150, 112, 76)
PRINTED = [(200, 40, 40), (40, 70, 190), (40, 150, 70), (220, 190, 40), (235, 235, 235), (40, 40, 40)]
SKIN = (205, 160, 135)

STATIC_FAMILIES = {"scatter": 0.35, "cluster_flush": 0.20, "stack": 0.15, "tower": 0.30}
SEQUENCE_FAMILIES = {"seq_slide": 0.5, "seq_pick": 0.5}

FACTOR_LEVELS: dict[str, dict[Any, float]] = {
    "dims": {"jenga_nominal": 0.4, "jenga_jitter": 0.3, "cube45": 0.15, "mixed_boxes": 0.15},
    "gap_mm": {0.0: 0.3, 0.5: 0.2, 1.0: 0.2, 2.0: 0.15, 5.0: 0.15},
    "occluder": {"none": 0.55, "hand_above": 0.15, "forearm": 0.15, "gripper": 0.15},
    "rig": {"calib_4dec": 0.8, "p2_1dec": 0.2},
    "res": {"848x480": 0.5, "1280x720": 0.3, "640x480": 0.2},
    "calib_rot_deg": {0.0: 0.3, 0.1: 0.2, 0.25: 0.2, 0.5: 0.15, 1.0: 0.15},
    "calib_trans_mm": {0.0: 0.4, 1.0: 0.25, 2.0: 0.2, 4.0: 0.15},
    "sensor_beta": {"as_built": 0.5, "zero": 0.5},          # P2 oblique bias: both variants are unvalidated
    "noise_scale": {1.0: 0.5, 2.0: 0.5},                     # 10 Dec lab: noise ~2x the P2 model
    "photometric": {"none": 0.4, "dim": 0.15, "bright": 0.15, "colour_cast": 0.15, "noisy": 0.15},
    "block_colour": {"wood_light": 0.5, "wood_dark": 0.25, "printed_mixed": 0.25},
    "cameras": {"all3": 0.7, "no_third": 0.1, "wrist_only": 0.1, "side_only": 0.1},
}
SEQ_FACTOR_LEVELS: dict[str, dict[Any, float]] = {
    "fps": {30: 0.6, 15: 0.4},
    "skew_ms": {0.0: 0.25, 20.0: 0.25, 40.0: 0.25, 70.0: 0.25},     # 10 Dec lab: 41% of 15 fps epochs > 70 ms
    "speed_mps": {0.02: 0.25, 0.05: 0.25, 0.10: 0.25, 0.20: 0.25},
}
SEQ_N_FRAMES = 10


def _pick(rng: np.random.Generator, levels: dict[Any, float]) -> Any:
    keys = list(levels.keys())
    p = np.asarray([levels[k] for k in keys], dtype=np.float64)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def scene_seed(campaign_seed: int, index: int) -> int:
    return int(np.random.SeedSequence([int(campaign_seed), int(index)]).generate_state(1)[0])


# ----------------------------------------------------------------------------------------------- geometry
def obb_corners_xy(b: dict[str, Any]) -> np.ndarray:
    c, s = math.cos(b["yaw_rad"]), math.sin(b["yaw_rad"])
    hl, hw = b["L"] / 2.0, b["W"] / 2.0
    loc = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return loc @ R.T + np.array([b["cx"], b["cy"]])


def obb_overlap_xy(a: dict[str, Any], b: dict[str, Any], min_gap_m: float = 0.0) -> bool:
    """2-D separating-axis test. True if the footprints overlap or are closer than min_gap_m."""
    pa, pb = obb_corners_xy(a), obb_corners_xy(b)
    for poly in (pa, pb):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12)
            a_proj, b_proj = pa @ n, pb @ n
            if a_proj.max() + min_gap_m <= b_proj.min() + 1e-5 or b_proj.max() + min_gap_m <= a_proj.min() + 1e-5:
                return False
    return True


def z_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a["z0"] < b["z1"] - 1e-6 and b["z0"] < a["z1"] - 1e-6


def collides(new: dict[str, Any], others: list[dict[str, Any]], min_gap_m: float = 0.0) -> bool:
    return any(z_overlap(new, o) and obb_overlap_xy(new, o, min_gap_m) for o in others)


def in_bounds(b: dict[str, Any]) -> bool:
    return bool(np.all(np.abs(obb_corners_xy(b)) <= XY_LIMIT_M + 0.03))


# ----------------------------------------------------------------------------------------------- blocks
def sample_dims(rng: np.random.Generator, dims: str) -> tuple[float, float, float]:
    if dims == "jenga_nominal":
        return JENGA_LWH_M
    if dims == "jenga_jitter":   # per-block +/-0.3 mm (1 sigma) wood variation: ASSUMED
        return tuple(float(v + rng.normal(0.0, 0.0003)) for v in JENGA_LWH_M)  # type: ignore[return-value]
    if dims == "cube45":
        return (CUBE_M, CUBE_M, CUBE_M)
    L = float(rng.uniform(0.030, 0.090))
    W = float(rng.uniform(0.015, min(0.045, L)))
    return (L, W, float(rng.uniform(0.010, 0.040)))


def block_colour(rng: np.random.Generator, scheme: str) -> tuple[int, int, int]:
    if scheme == "printed_mixed":
        return PRINTED[int(rng.integers(len(PRINTED)))]
    base = WOOD_LIGHT if scheme == "wood_light" else WOOD_DARK
    return tuple(int(np.clip(v + rng.integers(-12, 13), 0, 255)) for v in base)  # type: ignore[return-value]


def make_block(cx, cy, z0, dims, yaw, colour) -> dict[str, Any]:
    L, W, H = dims
    return {"cx": float(cx), "cy": float(cy), "z0": float(z0), "z1": float(z0 + H), "L": float(L), "W": float(W),
            "H": float(H), "yaw_rad": float(yaw), "color": [int(c) for c in colour]}


def gen_scatter(rng, n, f) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for _ in range(400):
        if len(blocks) >= n:
            break
        b = make_block(rng.uniform(-XY_LIMIT_M, XY_LIMIT_M), rng.uniform(-XY_LIMIT_M, XY_LIMIT_M), 0.0,
                       sample_dims(rng, f["dims"]), rng.uniform(-math.pi, math.pi), block_colour(rng, f["block_colour"]))
        if in_bounds(b) and not collides(b, blocks, min_gap_m=0.003):
            blocks.append(b)
    return blocks


def gen_cluster_flush(rng, n, f) -> list[dict[str, Any]]:
    """Blocks touching or nearly touching side-by-side / end-to-end with gap f['gap_mm']."""
    gap = float(f["gap_mm"]) / 1000.0
    blocks = [make_block(rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 0.0, sample_dims(rng, f["dims"]),
                         rng.uniform(-math.pi, math.pi), block_colour(rng, f["block_colour"]))]
    for _ in range(300):
        if len(blocks) >= n:
            break
        ref = blocks[int(rng.integers(len(blocks)))]
        dims = sample_dims(rng, f["dims"])
        c, s = math.cos(ref["yaw_rad"]), math.sin(ref["yaw_rad"])
        sign = 1.0 if rng.random() < 0.5 else -1.0
        if rng.random() < 0.7:     # side-by-side along the minor axis
            off = sign * (ref["W"] / 2 + dims[1] / 2 + gap)
            dx, dy = -s * off, c * off
            slide = rng.normal(0.0, 0.004)
            dx, dy = dx + c * slide, dy + s * slide
        else:                      # end-to-end along the major axis
            off = sign * (ref["L"] / 2 + dims[0] / 2 + gap)
            dx, dy = c * off, s * off
        b = make_block(ref["cx"] + dx, ref["cy"] + dy, 0.0, dims, ref["yaw_rad"], block_colour(rng, f["block_colour"]))
        if in_bounds(b) and not collides(b, blocks, min_gap_m=max(0.0, gap - 1e-4)):
            blocks.append(b)
    return blocks


def gen_stack(rng, n, f) -> list[dict[str, Any]]:
    base_n = int(rng.integers(1, 4))
    blocks = gen_scatter(rng, base_n, f)
    for _ in range(300):
        if len(blocks) >= n:
            break
        sup = blocks[int(rng.integers(len(blocks)))]
        if any(o is not sup and o["z0"] >= sup["z1"] - 1e-6 and obb_overlap_xy(o, sup) for o in blocks):
            continue  # only stack on blocks whose top is free
        dims = sample_dims(rng, f["dims"])
        c, s = math.cos(sup["yaw_rad"]), math.sin(sup["yaw_rad"])
        a, l = rng.uniform(-0.3, 0.3) * sup["L"], rng.uniform(-0.3, 0.3) * sup["W"]
        yaw = sup["yaw_rad"] + (0.0 if rng.random() < 0.5 else math.pi / 2) + rng.normal(0.0, math.radians(10))
        b = make_block(sup["cx"] + c * a - s * l, sup["cy"] + s * a + c * l, sup["z1"], dims, yaw,
                       block_colour(rng, f["block_colour"]))
        if in_bounds(b) and not collides(b, blocks, min_gap_m=0.001):
            blocks.append(b)
    return blocks


def gen_tower(rng, n_layers, f) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Jenga tower (3 per layer, alternating), random removals/pushes, random tower pose. Jenga dims are forced."""
    dims_mode = f["dims"] if f["dims"] in ("jenga_nominal", "jenga_jitter") else "jenga_nominal"
    L, W, H = JENGA_LWH_M
    # jittered widths (+/-0.3 mm, 1 sigma) need 1 mm extra pitch (about 3 sigma of two blocks) to avoid interpenetration
    pitch = W + STACK_CLEARANCE_M + (0.001 if dims_mode == "jenga_jitter" else 0.0)
    yaw_t = float(rng.uniform(0.0, math.pi))
    ox, oy = rng.uniform(-0.03, 0.03, size=2)
    ct, st = math.cos(yaw_t), math.sin(yaw_t)
    state = {}
    for lay in range(1, n_layers + 1):
        pres = [bool(rng.random() < 0.85) for _ in range(3)]
        if lay < n_layers and not (pres[1] or (pres[0] and pres[2])):
            pres[1] = True
        if not any(pres):
            pres[1] = True
        push = [float(rng.choice([0.0, 0.0, 0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0])) / 1000.0 for _ in range(3)]
        state[lay] = (pres, push)
    blocks = []
    for lay, (pres, push) in state.items():
        odd = lay % 2 == 1
        for slot in range(3):
            if not pres[slot]:
                continue
            lat = (slot - 1) * pitch
            lx, ly = (push[slot], lat) if odd else (lat, push[slot])
            cx, cy = ox + ct * lx - st * ly, oy + st * lx + ct * ly
            d = sample_dims(rng, dims_mode)
            yaw = yaw_t + (0.0 if odd else math.pi / 2)
            b = make_block(cx, cy, (lay - 1) * H, (d[0], d[1], H), yaw, block_colour(rng, f["block_colour"]))
            b["layer"], b["slot"] = lay, slot
            blocks.append(b)
    return blocks, {"tower_yaw_deg": round(math.degrees(yaw_t), 2), "n_layers": n_layers, "dims_effective": dims_mode}


def gen_occluders(rng, kind: str, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hand / forearm / gripper stand-ins as upright boxes (yaw only). Sizes ASSUMED."""
    if kind == "none":
        return []
    top = max([b["z1"] for b in blocks] + [0.0])
    tgt = blocks[int(rng.integers(len(blocks)))] if blocks else {"cx": 0.0, "cy": 0.0}
    tx, ty = tgt["cx"] + rng.normal(0, 0.02), tgt["cy"] + rng.normal(0, 0.02)
    z0 = top + float(rng.uniform(0.04, 0.20))
    yaw = float(rng.uniform(-math.pi, math.pi))
    if kind == "hand_above":
        return [{"cx": tx, "cy": ty, "z0": z0, "z1": z0 + 0.03, "L": 0.10, "W": 0.085, "H": 0.03,
                 "yaw_rad": yaw, "color": list(SKIN)}]
    if kind == "forearm":
        c, s = math.cos(yaw), math.sin(yaw)
        return [{"cx": tx + c * 0.15, "cy": ty + s * 0.15, "z0": z0, "z1": z0 + 0.07, "L": 0.30, "W": 0.07, "H": 0.07,
                 "yaw_rad": yaw, "color": list(SKIN)}]
    # gripper: two fingers either side of the target + a palm block above them
    c, s = math.cos(yaw), math.sin(yaw)
    fz0 = top + float(rng.uniform(0.005, 0.05))
    out = []
    for sg in (-1, 1):
        out.append({"cx": tx - s * sg * 0.045, "cy": ty + c * sg * 0.045, "z0": fz0, "z1": fz0 + 0.05, "L": 0.02,
                    "W": 0.012, "H": 0.05, "yaw_rad": yaw, "color": [60, 60, 64]})
    out.append({"cx": tx, "cy": ty, "z0": fz0 + 0.05, "z1": fz0 + 0.09, "L": 0.06, "W": 0.11, "H": 0.04,
                "yaw_rad": yaw, "color": [210, 210, 214]})
    return out


# ----------------------------------------------------------------------------------------------- scenes
def sample_factors(rng: np.random.Generator) -> dict[str, Any]:
    f = {k: _pick(rng, v) for k, v in FACTOR_LEVELS.items()}
    f["wrist_z_m"] = round(float(rng.uniform(0.40, 0.60)), 4)
    return f


def apply_overrides(f: dict[str, Any], overrides: dict[str, Any] | None, seed: int) -> dict[str, Any]:
    """Force factor levels for a campaign, e.g. {"dims": ["jenga_nominal", "jenga_jitter"], "cameras": "all3"}.

    Applied after sampling, with its own RNG stream, so the rest of the scene stays the same as without overrides.
    A list value picks one entry uniformly.
    """
    if not overrides:
        return f
    orng = np.random.default_rng([seed, 99])
    for k, v in sorted(overrides.items()):
        f[k] = v[int(orng.integers(len(v)))] if isinstance(v, (list, tuple)) else v
    return f


def sample_static_scene(campaign_seed: int, index: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    seed = scene_seed(campaign_seed, index)
    rng = np.random.default_rng(seed)
    f = apply_overrides(sample_factors(rng), overrides, seed)
    fam = _pick(rng, STATIC_FAMILIES)
    extra: dict[str, Any] = {}
    if fam == "scatter":
        blocks = gen_scatter(rng, int(rng.integers(1, 13)), f)
    elif fam == "cluster_flush":
        blocks = gen_cluster_flush(rng, int(rng.integers(2, 7)), f)
    elif fam == "stack":
        blocks = gen_stack(rng, int(rng.integers(2, 9)), f)
    else:
        blocks, extra = gen_tower(rng, int(rng.integers(1, 19)), f)
    occ = gen_occluders(rng, f["occluder"], blocks)
    return {"scene_id": f"s{campaign_seed}_{index:07d}", "kind": "static", "family": fam, "seed": seed,
            "factors": {**f, **extra}, "blocks": blocks, "occluders": occ, "motions": []}


def sample_sequence_scene(campaign_seed: int, index: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Short motion clip: a block slides (pushed) or is picked up (hand descends, then lifts it)."""
    seed = scene_seed(campaign_seed, 10_000_000 + index)
    rng = np.random.default_rng(seed)
    f = sample_factors(rng)
    f.update({k: _pick(rng, v) for k, v in SEQ_FACTOR_LEVELS.items()})
    f = apply_overrides(f, overrides, seed)
    fam = _pick(rng, SEQUENCE_FAMILIES)
    blocks = gen_scatter(rng, int(rng.integers(2, 7)), {**f, "dims": f["dims"]})
    k = int(rng.integers(len(blocks)))
    v = float(f["speed_mps"])
    motions: list[dict[str, Any]] = []
    occ: list[dict[str, Any]] = []
    if fam == "seq_slide":
        ang = float(rng.uniform(-math.pi, math.pi))
        motions.append({"target": "block", "idx": k, "t0_s": 0.0, "v_mps": [v * math.cos(ang), v * math.sin(ang), 0.0]})
    else:
        b = blocks[k]
        occ = [{"cx": b["cx"], "cy": b["cy"], "z0": b["z1"] + 0.06, "z1": b["z1"] + 0.09, "L": 0.10, "W": 0.085,
                "H": 0.03, "yaw_rad": b["yaw_rad"], "color": list(SKIN)}]
        t_touch = 0.06 / v if v > 0 else 1e9
        motions.append({"target": "occluder", "idx": 0, "t0_s": 0.0, "t1_s": t_touch, "v_mps": [0.0, 0.0, -v]})
        motions.append({"target": "occluder", "idx": 0, "t0_s": t_touch, "v_mps": [0.0, 0.0, v]})
        motions.append({"target": "block", "idx": k, "t0_s": t_touch, "v_mps": [0.0, 0.0, v]})
    f["occluder"] = "hand_moving" if occ else "none"
    skew = float(f["skew_ms"]) / 1000.0
    cam_offsets = {"wrist": 0.0, "tripod": float(rng.uniform(0.0, skew)), "third": float(rng.uniform(0.0, skew))}
    return {"scene_id": f"q{campaign_seed}_{index:07d}", "kind": "sequence", "family": fam, "seed": seed,
            "factors": f, "blocks": blocks, "occluders": occ, "motions": motions,
            "n_frames": SEQ_N_FRAMES, "cam_offsets_s": cam_offsets}


def state_at(scene: dict[str, Any], t_s: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply piecewise-linear motions; returns (blocks, occluders) at time t_s."""
    blocks = [dict(b) for b in scene["blocks"]]
    occ = [dict(o) for o in scene["occluders"]]
    for m in scene.get("motions", []):
        t0, t1 = float(m["t0_s"]), float(m.get("t1_s", 1e9))
        dt = max(0.0, min(t_s, t1) - t0)
        if dt <= 0:
            continue
        obj = (blocks if m["target"] == "block" else occ)[m["idx"]]
        vx, vy, vz = m["v_mps"]
        obj["cx"] += vx * dt
        obj["cy"] += vy * dt
        obj["z0"] += vz * dt
        obj["z1"] += vz * dt
    return blocks, occ
