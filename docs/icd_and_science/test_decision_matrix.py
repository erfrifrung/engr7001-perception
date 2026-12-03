"""Tests for decision_matrix.py. Run: python3 -m pytest -q docs/icd_and_science"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import decision_matrix as dm  # noqa: E402


def test_weights_sum_to_one_and_scores_in_range():
    assert dm.weights().sum() == pytest.approx(1.0)
    for opts in (dm.PIPELINES, dm.CAMERAS):
        _, M = dm.score_matrix(opts)
        assert M.min() >= 1 and M.max() <= 5


def test_every_option_scores_every_criterion():
    keys = {k for k, _, _ in dm.CRITERIA}
    for opts in (dm.PIPELINES, dm.CAMERAS):
        for name, s in opts.items():
            assert set(s) == keys, name


def test_totals_are_weighted_means():
    t = dm.totals({"a": {k: 5 for k, _, _ in dm.CRITERIA}, "b": {k: 1 for k, _, _ in dm.CRITERIA}})
    assert t == {"a": pytest.approx(5.0), "b": pytest.approx(1.0)}


def test_out_of_range_score_rejected():
    bad = {"x": {k: 6 for k, _, _ in dm.CRITERIA}}
    with pytest.raises(ValueError):
        dm.score_matrix(bad)


def test_pipeline_ranking_and_robustness():
    t = dm.totals(dm.PIPELINES)
    order = sorted(t, key=t.get, reverse=True)
    assert order[0].startswith("CPU geometry") and order[1].startswith("V3")
    wr = dm.win_rates(dm.PIPELINES)
    assert wr["FoundationPose (CUDA, model-based)"] == 0.0
    assert wr["ROCm YOLOE-26s-seg (advisory layer)"] == 0.0
    assert sum(wr.values()) == pytest.approx(1.0)


def test_weights_with_keeps_sum():
    w = dm.weights_with("occlusion", 0.4)
    assert w.sum() == pytest.approx(1.0)
    assert w[[k for k, _, _ in dm.CRITERIA].index("occlusion")] == pytest.approx(0.4)


def test_camera_breakeven_is_at_baseline_occlusion_weight():
    names = list(dm.CAMERAS)
    be = dm.breakeven_weight(dm.CAMERAS, "occlusion", names[1], names[0])
    assert be == pytest.approx(0.15, abs=1e-6)
    t_more = dm.totals(dm.CAMERAS, dm.weights_with("occlusion", 0.25))
    assert t_more[names[1]] > t_more[names[0]]


def test_breakeven_none_when_dominated():
    opts = {"a": {k: 5 for k, _, _ in dm.CRITERIA}, "b": {k: 1 for k, _, _ in dm.CRITERIA}}
    assert dm.breakeven_weight(opts, "cost", "a", "b") is None


def test_win_rates_deterministic():
    assert dm.win_rates(dm.PIPELINES) == dm.win_rates(dm.PIPELINES)


def test_committed_results_match():
    committed = json.loads((HERE / "decision_matrix_results.json").read_text(encoding="utf-8"))
    assert committed["pipelines"]["totals"] == pytest.approx(dm.totals(dm.PIPELINES))
    assert committed["cameras"]["win_rates"] == pytest.approx(dm.win_rates(dm.CAMERAS))
    assert np.isfinite(committed["camera_breakeven_occlusion_weight"])
