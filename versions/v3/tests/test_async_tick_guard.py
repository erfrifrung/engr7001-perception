"""Synthetic clock and identity checks for the opt-in per-frame worker."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from wp3_live.async_tick import async_result_drop_reason


def result_pair():
    ctx = dict(req_id=7, epoch_id=7, calib_epoch="A", generation=4, now_ns=1_020_000_000,
               frame_stamp_ns=980_000_000, stamps={"wrist": (1_000_000_000, 980_000_000),
                                                   "side": (1_010_000_000, 1_010_000_000)})
    res = dict(req_id=7, epoch_id=7, calib_epoch="A", generation=4, stamps=dict(ctx["stamps"]),
               epoch=SimpleNamespace(stamp_ns=1_000_000_000, primary_role="wrist"))
    return res, ctx


def reason(res, ctx, now=1.1, limit=0.35):
    return async_result_drop_reason(res, ctx, "A", now, limit)


@pytest.mark.parametrize("stamp", [None, 0, -1, 1_200_000_000, float("nan"), True])
def test_invalid_frame_stamp_rejected(stamp):
    res, ctx = result_pair()
    ctx["frame_stamp_ns"] = stamp
    assert reason(res, ctx) is not None


@pytest.mark.parametrize("clock", [0, 1.01, float("inf"), float("nan")])
def test_clock_must_be_valid_and_cannot_move_backwards(clock):
    res, ctx = result_pair()
    assert reason(res, ctx, now=clock) is not None


@pytest.mark.parametrize("age", [0, -1, float("nan"), float("inf")])
def test_unbounded_age_rejected(age):
    res, ctx = result_pair()
    assert reason(res, ctx, limit=age) is not None


def test_primary_and_oldest_contributor_not_newest_frame():
    res, ctx = result_pair()
    assert reason(res, ctx) is None
    assert reason(res, ctx, now=1.33) is None  # exact age boundary
    assert reason(res, ctx, now=1.34) == "too_old"  # only wrist depth has expired
    ctx["frame_stamp_ns"] = 1_010_000_000  # a newer summary cannot hide old depth
    assert reason(res, ctx, now=1.34) is not None
    res["epoch"].stamp_ns = 1_010_000_000
    assert reason(res, ctx) is not None


@pytest.mark.parametrize("field,invalid", [
    ("req_id", 6), ("epoch_id", 6), ("calib_epoch", "B"), ("generation", 5),
    ("stamps", {}), ("stamps", {"wrist": (1_000_000_000, 980_000_000)}),
])
def test_result_must_belong_to_exact_selection(field, invalid):
    res, ctx = result_pair()
    res[field] = invalid
    assert reason(res, ctx) is not None


def test_primary_stamp_required_even_if_other_view_is_recent():
    res, ctx = result_pair()
    res["epoch"].primary_role = "tripod"
    assert reason(res, ctx) is not None
    res["epoch"].stamp_ns = 1_010_000_000
    assert reason(res, ctx) is None
    res["epoch"].stamp_ns = 0
    assert reason(res, ctx) is not None


@pytest.mark.parametrize("pair", [(), (1_000_000_000,), None, (1_000_000_000, None)])
def test_malformed_selection_fails_closed(pair):
    res, ctx = result_pair()
    ctx["stamps"]["wrist"] = res["stamps"]["wrist"] = pair
    assert reason(res, ctx) is not None


@pytest.mark.parametrize("response", ["late", "missing", "startup"])
def test_timeouts_are_sticky_even_if_the_reader_wins_the_race(monkeypatch, response):
    """Control process deadlines without stopping the test runner or trusting its load."""
    import threading
    from wp3_live import async_tick

    worker = async_tick.AsyncTickWorker.__new__(async_tick.AsyncTickWorker)
    worker._lock = threading.Lock()
    worker._proc = SimpleNamespace(is_alive=lambda: True)
    worker._on_result = worker._result = worker.failed = None
    worker._started = worker._t_sent = 1.
    worker.timeout_s = .5
    worker.ready = response != "startup"
    worker.in_flight = 7 if worker.ready else None
    monkeypatch.setattr(async_tick, "time", SimpleNamespace(monotonic=lambda: 15.))
    if response == "late":
        stream = [("res", dict(req_id=7))]

        def recv():
            if stream:
                return stream.pop()
            raise EOFError

        worker._conn = SimpleNamespace(recv=recv)
        worker._read_loop()
    failure = worker.check()
    assert "timeout" in failure
    assert worker.take_result() is None and not worker.usable
    assert worker.check() == failure and not worker.submit({"req_id": 8})
