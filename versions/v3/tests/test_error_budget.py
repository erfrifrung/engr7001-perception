"""Synthetic accounting checks for the calibration experiment."""
import json

import pytest

from bench import error_budget as eb


def _pose(x):
    return dict(xy=[x, 0.0], z=0.0075, yaw=0.0)


def _trial(index, centres, predictions):
    blocks = [dict(cx=x, cy=0.0, z0=0.0, z1=0.015, yaw=0.0) for x in centres]
    poses = [_pose(x) for x in predictions]
    return dict(trial=index, factors={k: 0.0 for k in eb.RANGES},
                blocks=eb.score_blocks(poses, blocks), n_pred=len(poses), n_amb=0, wall_ms=1.0)


def _write(tmp_path, *trials):
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in trials))
    return path


def test_one_to_one_assignment_and_extra_pose():
    trial = _trial(0, [0.0, 0.10], [0.0, 0.0, 0.105])
    assert trial["n_pred"] == 3
    assert [b["matched"] for b in trial["blocks"]] == [True, True]
    assert [b["passed"] for b in trial["blocks"]] == [True, False]


def test_extra_predictions_count_once_per_trial(tmp_path):
    # First trial has a duplicate, second has a miss, third has no real blocks.
    path = _write(tmp_path, _trial(0, [0.0, 0.10], [0.0, 0.0, 0.105]),
                  _trial(1, [0.0], []), _trial(2, [], [0.5]), dict(trial=3, error="failed"))
    summary = eb.summarise(path)
    assert summary["trials"] == 3 and summary["errors"] == 1
    assert summary["blocks"] == 3 and summary["predictions"] == 4
    assert summary["matched"] == 2 and summary["false_positives"] == 2
    assert summary["passed"] == summary["wrong"] == summary["missed"] == 1
    assert summary["pass_rate"] == summary["wrong_rate"] == 0.3333
    assert summary["detect_rate"] == 0.6667
    assert summary["pass_given_matched"] == 0.5
    assert summary["pass_given_published"] == 0.25
    assert summary["unmatched_share"] == 0.5


@pytest.mark.parametrize("centres,predictions,block_rate,pose_rate", [
    ([0.0], [0.0, 0.0], 1.0, 0.5),
    ([0.0], [0.016], 0.0, 0.0),
    ([], [0.1], None, 0.0),
    ([0.0], [], 0.0, None),
    ([], [], None, None),
])
def test_denominators_and_missing_rates(tmp_path, centres, predictions, block_rate, pose_rate):
    summary = eb.summarise(_write(tmp_path, _trial(0, centres, predictions)))
    assert summary["pass_rate"] == block_rate
    assert summary["pass_given_published"] == pose_rate
    assert summary["false_positives"] == len(predictions) - summary["matched"]
    json.dumps(summary, allow_nan=False)


def test_tolerance_counts_unmatched_publications(tmp_path):
    path = _write(tmp_path, *(_trial(i, [0.0], [0.0, 0.0]) for i in range(20)))
    assert eb.summarise(path)["tolerance_95"]["calib_mm"] is None


def test_optional_notebook_tables(tmp_path):
    pytest.importorskip("pandas")
    path = _write(tmp_path, *(_trial(i, [0.0], [0.0, 0.0]) for i in range(20)))
    assert len(eb.load(path)) == 20
    scores = eb.load(path, include_unmatched=True)
    by_pose, limit = eb.tolerance(scores, "calib_mm")
    by_block, _ = eb.tolerance(scores, "calib_mm", given_published=False)
    assert by_pose.iloc[0]["count"] == 40 and by_pose.iloc[0]["mean"] == 0.5
    assert by_block.iloc[0]["count"] == 20 and by_block.iloc[0]["mean"] == 1.0
    assert limit is None


def test_failed_trial_has_no_measurement(tmp_path):
    summary = eb.summarise(_write(tmp_path, dict(trial=0, error="failed")))
    assert summary["errors"] == 1 and summary["trials"] == 0
    assert summary["pass_rate"] is summary["pass_given_published"] is None
    json.dumps(summary, allow_nan=False)


def test_clean_bin_and_right_edge(tmp_path):
    trials = [_trial(i, [0.0], [0.0]) for i in range(20)]
    for trial in trials:
        trial["factors"]["calib_mm"] = 0.5
    summary = eb.summarise(_write(tmp_path, *trials))
    assert summary["tolerance_95"]["calib_mm"] == 0.5
    assert summary["pass_given_matched"] == summary["pass_given_published"] == 1.0
    assert summary["unmatched_share"] == 0


def test_invalid_prediction_total(tmp_path):
    trial = _trial(0, [0.0], [0.0])
    trial["n_pred"] = 0
    with pytest.raises(ValueError, match="more matches than predictions"):
        eb.summarise(_write(tmp_path, trial))


def test_grid_overrides_keep_other_defaults(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(eb, "campaign", lambda *a, **kw: calls.append(kw["fixed"]))
    overrides = {"noise_k": 0.8, "holes": 0.2}
    eb.grid_campaign(tmp_path / "grid.jsonl", [1], [0.1], nominal=overrides)
    assert calls == [dict(noise_k=0.8, holes=0.2, edge_drop=0.05, gap_mm=0.5,
                          yaw_jitter_deg=0.5, calib_mm=1.0, calib_deg=0.1)]
    assert overrides == {"noise_k": 0.8, "holes": 0.2}


def test_resume_retries_only_errors_and_keeps_history(monkeypatch, tmp_path):
    path = tmp_path / "campaign.jsonl"
    calls = []

    def synthetic(trial, seed, factors):
        calls.append(trial)
        if calls == [0]:
            raise RuntimeError("temporary failure")
        return dict(_trial(trial, [0.0], [0.0]), seed=seed, factors=factors)

    monkeypatch.setattr(eb, "run_trial", synthetic)
    eb.campaign(2, 1, path)
    first = path.read_bytes()
    assert eb.summarise(path)["failed_trials"] == 1
    eb.campaign(2, 1, path)
    eb.campaign(2, 1, path)
    assert calls == [0, 1, 0]
    assert path.read_bytes().startswith(first)
    result = eb.summarise(path)
    assert result["trials"] == result["blocks"] == 2
    assert result["errors"] == 1 and result["failed_trials"] == 0
    with pytest.raises(ValueError, match="different settings"):
        eb.campaign(2, 1, path, fixed={"noise_k": 0.1})
    assert calls == [0, 1, 0]


def test_duplicate_success_cannot_weight_one_trial_twice(tmp_path):
    good = _trial(0, [0.0], [0.0])
    path = _write(tmp_path, good, good, _trial(1, [0.0], []))
    with pytest.raises(ValueError, match="Duplicate"):
        eb.summarise(path)
    with pytest.raises(ValueError, match="Duplicate"):
        eb.campaign(2, 1, path)


@pytest.mark.parametrize("xs,expected", [
    ([1.0] * 20, None),
    ([0.0] * 19 + [1.0] * 20, None),
    ([0.0] * 20 + [1.5] * 20, 0.5),
    ([0.0] * 20 + [1.0] * 20, 1.0),
])
def test_tolerance_requires_continuous_support(tmp_path, xs, expected):
    trials = [_trial(i, [0.0], [0.0]) for i in range(len(xs))]
    for trial, x in zip(trials, xs):
        trial["factors"]["calib_mm"] = x
    assert eb.summarise(_write(tmp_path, *trials))["tolerance_95"]["calib_mm"] == expected


def test_failed_attempts_count_separately_from_missing_trials(tmp_path):
    failed = dict(trial=4, seed=5, factors={}, error="failed")
    path = _write(tmp_path, failed, failed)
    result = eb.summarise(path)
    assert result["errors"] == 2 and result["failed_trials"] == 1
    assert result["trials"] == 0 and result["pass_rate"] is None
    path = _write(tmp_path, failed, dict(failed, seed=6))
    with pytest.raises(ValueError, match="different settings"):
        eb.summarise(path)
