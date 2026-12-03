"""Tests for audit/monte_carlo_lab_risks.py and audit/probe_wizard_cancel.py.

  python3 -m pytest -q audit/

Twin-side checks need a digital-twin checkout: set TWIN_ROOT (default: ../engr7001-digital-twin next to this repo).
They skip when it is missing, or when the file they check is not on that checkout's branch.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import monte_carlo_lab_risks as mc  # noqa: E402

TWIN_ROOT = Path(os.environ.get('TWIN_ROOT', HERE.parent.parent / 'engr7001-digital-twin'))


@pytest.fixture(scope='module')
def quick():
    return mc.run_all(seed=11, quick=True)


@pytest.fixture(scope='module')
def wp3():
    return mc.load_wp3()


def _probs(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith('p_') and isinstance(v, float):
                yield k, v
            else:
                yield from _probs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _probs(v)


def test_quick_run_has_all_sections_and_valid_probabilities(quick):
    assert set(quick) >= {'meta', 'dz_board', 'wrist_only', 'yaw_flip'}
    probs = list(_probs(quick))
    assert len(probs) > 50
    for k, v in probs:
        assert 0.0 <= v <= 1.0, k
    assert mc.summary_markdown(quick).startswith('# Monte Carlo lab-risk results')


def test_synthetic_depth_reconstructs_the_table_plane(wp3):
    stereo = mc.StereoModel(subpixel=0.0)                 # noise-free
    rays = mc.rays_grid(212, 120, 106.0, 106.0)
    T = mc.look_at_T_table_cam((0.3, -0.5, 0.5))
    depth = mc.synth_table_depth(T, rays, stereo, np.random.default_rng(0), 0.0, (1, 0, 0))
    z = depth.reshape(-1).astype(float) / 1000.0
    ok = z > 0
    pts = rays.reshape(-1, 3)[ok] * z[ok, None]
    h = pts @ T[:3, :3].T[:, 2] + T[2, 3]                  # table-frame height
    assert ok.mean() > 0.5
    assert np.abs(h).max() < 0.002                         # 1 mm depth quantisation x obliquity


def test_table_plane_check_measures_dz_and_does_not_reject_below_6mm(quick):
    rows = {r['dz_mm']: r for r in quick['dz_board']['scenarios']['ideal']}
    for dz, r in rows.items():
        assert abs(r['offset_mm_p50'] - dz) < 0.5, (dz, r)
    assert rows[0.0]['p_ok'] == 1.0
    assert rows[3.0]['p_ok'] == 1.0                        # 3 mm board: silently accepted
    assert rows[15.0]['p_ok'] == 0.0
    for scen in ('ideal', 'lab_oblique'):
        for r in quick['dz_board']['scenarios'][scen]:
            if r['dz_mm'] <= 6.0:
                assert r['p_mismatch'] == 0.0, (scen, r)   # never rejected (max_offset_mm = 15)


def test_dz_pushes_z_error_past_requirement(quick):
    z = {r['dz_mm']: r for r in quick['dz_board']['z_effects']}
    assert z[0.0]['p_violates_Z_req'] < 0.1
    assert z[3.0]['p_violates_Z_req'] > 0.6
    assert z[6.0]['p_violates_Z_req'] > 0.99
    assert z[6.0]['p_place_press_in'] > 0.99


def test_flush_same_height_pair_is_never_split_from_wrist_depth(quick):
    rows = {r['dh_mm']: r['p_depth_step_ok'] for r in quick['wrist_only']['depth_step_vs_dh']}
    assert rows[0.0] == 0.0
    assert rows[1.0] == 0.0                                # below depth_step_min_m = 2.5 mm
    assert rows[3.0] > 0.9
    t = quick['wrist_only']['tracker']
    assert t['occlusion_hold_s'] == pytest.approx(1.8)
    assert t['retire_after_s'] == pytest.approx(60.0)
    assert 0.0 < t['p_track_STALE'] <= t['p_pair_unresolved_wrist_only']


def test_yaw_fold_flips_half_the_reads_on_the_boundary_but_tracker_is_symmetric(quick):
    rows = quick['yaw_flip']['rect_block_near_fold']
    on = [r for r in rows if r['delta_from_boundary_deg'] == 0.0]
    far = [r for r in rows if r['delta_from_boundary_deg'] == 10.0]
    for r in on:
        assert 0.35 < r['p_twin_cmd_yaw_jump_gt_90deg'] < 0.65
        assert r['twin_cmd_yaw_jump_deg_max'] > 170.0
    for r in far:
        assert r['p_twin_cmd_yaw_jump_gt_90deg'] == 0.0
    assert all(r['p_tracker_assoc_rejects_on_yaw'] == 0.0 for r in rows)


def test_wp3_fold_is_the_code_under_test(wp3):
    f = wp3['proposals'].fold_yaw_rad
    assert math.degrees(f(math.radians(89.9), 0.0, False)) == pytest.approx(89.9)
    assert math.degrees(f(math.radians(90.1), 0.0, False)) == pytest.approx(-89.9)
    assert math.degrees(wp3['fusion_tracker'].symmetry_yaw_diff_rad(
        math.radians(89.9), math.radians(-89.9), False)) == pytest.approx(0.2)


def test_merged_corroborated_gate_still_needs_depth_step_or_side_view(wp3):
    """Guards the model in (b): wrist-only eligibility == depth_step_ok. Fails if policies.py changes the gate."""
    src = (wp3['root'] / 'wp3_live' / 'policies.py').read_text()
    m = re.search(r'elif policy == "merged_corroborated":(.*?)elif policy ==', src, re.S)
    assert m, 'merged_corroborated gate not found'
    gate = m.group(1)
    assert 'h.has_validated_depth_step' in gate and 'h.has_side_corroboration' in gate
    assert 'has_depth_trough' not in gate


def test_twin_fold_and_slot_diff_match_the_twin_source():
    pp = TWIN_ROOT / 'ros' / 'pick_place_sim.py'
    ts = TWIN_ROOT / 'ros' / 'target_slots.py'
    if not (pp.is_file() and ts.is_file()):
        pytest.skip(f'no digital-twin checkout at {TWIN_ROOT}')
    assert 'byaw = ((byaw + 90.0) % 180.0) - 90.0' in pp.read_text()
    spec = importlib.util.spec_from_file_location('twin_target_slots', ts)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for a, b in ((0.0, 179.0), (89.9, -89.9), (45.0, -45.0), (10.0, 370.0)):
        assert mod.yaw_diff_180_deg(a, b) == pytest.approx(float(mc.twin_yaw_diff_180_deg(a, b)))
    assert float(mc.twin_pick_fold_deg(90.0)) == pytest.approx(-90.0)
    assert float(mc.twin_pick_fold_deg(89.9)) == pytest.approx(89.9)


def test_twin_health_caution_engages_whenever_wp3_reports_side_only():
    """Twin PR #3 (default ON) caps speed at 0.40x unless fallback_mode == 'dual_view'. WP3 reports 'side_only'
    whenever the wrist is not stationary (policies._select_primary_and_side), i.e. during arm motion."""
    hc = TWIN_ROOT / 'ros' / 'wp3_health_caution.py'
    if not hc.is_file():
        pytest.skip('wp3_health_caution.py not on this twin checkout (twin PR #3 not merged)')
    spec = importlib.util.spec_from_file_location('twin_health', hc)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cams = {r: {'status': 'ok'} for r in ('wrist', 'tripod', 'third')}
    moving = {'status': 'ok', 'fallback_mode': 'side_only', 'camera_health': cams}
    still = dict(moving, fallback_mode='dual_view')
    r_mov = mod.evaluate_health_caution(moving, 10.0, 9.9)
    r_still = mod.evaluate_health_caution(still, 10.0, 9.9)
    assert r_mov['active'] and r_mov['speed_scale'] == pytest.approx(0.40)
    assert 'fallback:side_only' in r_mov['reasons']
    assert not r_still['active']


def test_wp3_reports_side_only_while_the_wrist_moves(wp3):
    root = wp3['root']
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from wp3_live import policies

    class V:
        def __init__(self, stamp):
            self.is_fresh, self.is_frozen, self.stamp_ns = True, False, stamp

    class Dwell:
        stationary = False

    _, _, mode, _ = policies._select_primary_and_side(V(0), V(0), Dwell())
    assert mode == 'side_only'
    Dwell.stationary = True
    assert policies._select_primary_and_side(V(0), V(0), Dwell())[2] == 'dual_view'


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='uses /proc')
def test_probe_detects_an_orphaned_grandchild():
    import probe_wizard_cancel as pw
    forced = pw.probe(force_fork=True, settle_s=0.5)
    assert forced['grandchild_survived_cancel'] is True     # the mechanism exists when bash forks
    asis = pw.probe(settle_s=0.5)
    # as-written: safe exactly when bash exec()s the last command of the && list
    assert asis['grandchild_survived_cancel'] == (not asis['bash_execd_last_command'])
