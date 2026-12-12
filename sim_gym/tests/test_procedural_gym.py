"""Fast offline checks for the procedural scene gym (CPU, < 1 min).

    cd <repo> && python -m pytest sim_gym/tests -q
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sim_gym.procedural import scene_gen as sg


def test_scene_sampling_is_deterministic():
    a = sg.sample_static_scene(5, 123)
    b = sg.sample_static_scene(5, 123)
    assert a == b
    assert sg.sample_static_scene(5, 124) != a


def test_overrides_keep_geometry_stream():
    a = sg.sample_static_scene(5, 7)
    b = sg.sample_static_scene(5, 7, {"photometric": "dim"})
    assert b["factors"]["photometric"] == "dim"
    if a["factors"]["photometric"] == "dim":
        assert a == b


def test_obb_overlap():
    a = sg.make_block(0, 0, 0, sg.JENGA_LWH_M, 0.0, (0, 0, 0))
    touching = sg.make_block(0, 0.025, 0, sg.JENGA_LWH_M, 0.0, (0, 0, 0))
    apart = sg.make_block(0, 0.030, 0, sg.JENGA_LWH_M, 0.0, (0, 0, 0))
    crossed = sg.make_block(0, 0, 0, sg.JENGA_LWH_M, math.pi / 2, (0, 0, 0))
    assert not sg.obb_overlap_xy(a, touching)
    assert sg.obb_overlap_xy(a, touching, min_gap_m=0.001)
    assert not sg.obb_overlap_xy(a, apart, min_gap_m=0.004)
    assert sg.obb_overlap_xy(a, crossed)


@pytest.mark.parametrize("idx", range(30))
def test_static_scenes_are_non_intersecting(idx):
    s = sg.sample_static_scene(3, idx)
    bl = s["blocks"]
    for i in range(len(bl)):
        for j in range(i + 1, len(bl)):
            assert not (sg.z_overlap(bl[i], bl[j]) and sg.obb_overlap_xy(bl[i], bl[j], min_gap_m=-0.0002)), s["scene_id"]


def test_sequence_motion():
    s = sg.sample_sequence_scene(3, 0)
    b0, _ = sg.state_at(s, 0.0)
    b1, _ = sg.state_at(s, 0.3)
    moved = [i for i in range(len(b0)) if (b0[i]["cx"], b0[i]["cy"], b0[i]["z0"]) != (b1[i]["cx"], b1[i]["cy"], b1[i]["z0"])]
    assert len(moved) == 1


def test_clean_jenga_scatter_is_detected():
    """Sanity: a clean 3-block Jenga scatter (no perturbations) must pass through WP3 with sub-2 mm XY error."""
    from sim_gym.procedural.evaluate import Evaluator
    ev = Evaluator()
    s = sg.sample_static_scene(7, 0)
    f = s["factors"]
    f.update(dims="jenga_nominal", occluder="none", rig="calib_4dec", res="848x480", calib_rot_deg=0.0,
             calib_trans_mm=0.0, sensor_beta="zero", noise_scale=1.0, photometric="none", cameras="all3",
             wrist_z_m=0.48, block_colour="wood_light")
    s["blocks"] = sg.gen_scatter(np.random.default_rng(0), 3, f)
    s["occluders"], s["family"] = [], "scatter"
    r = ev.run_scene(s)[0]
    assert r["status"] == "ok"
    assert r["tp"] == 3 and r["fp"] == 0
    assert r["xy_err_max_mm"] < 2.0


def test_tower_matching_uses_height():
    """A prediction on the top layer must match the top block, not a lower block at the same XY."""
    from types import SimpleNamespace
    from sim_gym.procedural.evaluate import score_frame
    low = sg.make_block(0, 0, 0.0, sg.JENGA_LWH_M, 0.0, (0, 0, 0))
    top = sg.make_block(0, 0, 0.030, sg.JENGA_LWH_M, 0.0, (0, 0, 0))
    pred = SimpleNamespace(xy_m=(0.0005, 0.0), z_top_m=0.045, yaw_rad=0.0)
    res = SimpleNamespace(poses=[pred], status="ok", fallback_mode="dual_view", ambiguous_clusters=[])
    sc = score_frame(res, [low, top], np.array([0.0, 1.0]))
    assert sc["tp"] == 1 and sc["fn_detectable"] == 0 and sc["fail_mode"] == "ok"


def test_free_top_fraction_in_tower():
    from sim_gym.procedural.evaluate import free_top_fraction
    blocks, _ = sg.gen_tower(np.random.default_rng(0), 4, {"dims": "jenga_nominal", "block_colour": "wood_light"})
    ft = free_top_fraction(blocks)
    top = max(b["layer"] for b in blocks)
    assert all(ft[i] == 1.0 for i, b in enumerate(blocks) if b["layer"] == top)
    assert all(ft[i] < 0.9 for i, b in enumerate(blocks) if b["layer"] == 1)
