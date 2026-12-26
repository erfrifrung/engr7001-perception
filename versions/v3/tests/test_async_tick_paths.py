"""Drive the timer and collector with synthetic inputs. No ROS executor or devices."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace as Obj

import pytest


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tests"))
    import ros_stubs

    with ros_stubs.stubbed() as stubbed:
        if not stubbed:
            pytest.skip("Offline node checks require stand-ins for ROS")
        import rclpy.node
        rclpy.node.Node = type("Node", (), {})
        path = root / "ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py"
        spec = importlib.util.spec_from_file_location("offline_tick_paths", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    mod.String = mod.Header = Obj
    mod.cpp_core_status = lambda: {}
    mod.run_perception_epoch = lambda **kw: _epoch()
    mod.build_atomic_scene_payload = lambda ep, tracks, cfg, **kw: {
        "epoch_id": kw["epoch_id"], "stamp": ep.stamp_ns, "tracks": tracks, "status": ep.status,
    }
    return mod


def _epoch():
    return Obj(poses=[1], pose_sources=["tripod"], pose_side_visible=[True], free_space=None,
               evidence_log={}, stamp_ns=1_000_000_000, primary_role="tripod", status="ok",
               fallback_mode="side_only", stage_timings_ms={}, dwell=None, ambiguous_clusters=[])


def _node(mod, mode):
    node = mod.WP3LivePerceptionNode.__new__(mod.WP3LivePerceptionNode)
    node.cfg = Obj(calib_epoch="A", frame_id="table", enable_robot_self_filter=False,
                   thresholds=Obj(max_age_s=.35))
    node._finish_lock, node._tick_lock, node._stitch_state_lock = threading.RLock(), threading.Lock(), threading.Lock()
    node._last_gpu_telemetry = {}
    node._env_stitcher = node._mask_worker = node._detector_worker = node._boundary_worker = node._io_writer = None
    node._async_ctx = node._cached_robot_links = node._last_tick_start_ns = None
    node._async_stats = dict(published=0, dropped_epoch=0, dropped_age=0, fallback=None)
    node._async_max_age_s = .35
    node._async_joints, node._async_gyro = [], []
    node._epoch_id = node._gc_pause_ns = 0
    node._last_processed_pair = ()
    node._gc_frozen = node._use_cpp_ingest = True
    node.third_ns = ""
    node.pub_overlay_flag = node.calibration_check = False
    node.policy = node.code_hash = "test"
    node.temporal_cache = object()
    node.clock = Obj(nanoseconds=1_020_000_000, to_msg=lambda: None)
    node.get_clock = lambda: Obj(now=lambda: node.clock)
    node.errors = []
    node.get_logger = lambda: Obj(error=node.errors.append, info=lambda *a: None,
                                  warning=lambda msg, **kw: node.errors.append(msg))
    client = node._shm_client = Obj(producer_generation=4, shm_name="unused", is_connected=True)
    client.check_health = lambda: (True, dict(producer_generation=client.producer_generation, connected=True))
    client.view_status = lambda role: {"ready": role == "side"}
    node._drain_shm_aux = lambda: None
    node.selection = dict(h_rgb=1_000_000_000, h_dep=980_000_000, generation=4, is_fresh=True,
                          is_frozen=False, meta={}, cam_args=(), T_tc=1)
    node._select_pair_shm = lambda role, *args, **kw: (
        (dict(node.selection), {"status": "ok"}) if role == "side" else (None, {"status": "waiting"}))
    node._decode_view = lambda sel: (Obj(stamp_ns=sel["h_rgb"], is_fresh=True, is_frozen=False, T_table_cam=1)
                                    if sel is not None else None)
    node.updates, node.scenes, node.health, node.profiles = [], [], [], []

    def track(poses, sources, stamp, now, **kw):
        node.updates.append((stamp, now, kw["side_fresh_global"]))
        return poses

    node.tracker = Obj(update=track)
    for name, stream in (("pub_scene", node.scenes), ("pub_health", node.health), ("pub_tick_profile", node.profiles)):
        setattr(node, name, Obj(publish=lambda message, out=stream: out.append(json.loads(message.data))))
    node._publish_detections = node._publish_markers = lambda *args: None
    node._async = node._shm_tick = None
    node.sent = []
    if mode == "async":
        worker = node._async = Obj(ready=True, failed=None, stats={}, result=None, stopped=False)
        worker.submit = lambda req: node.sent.append(req) is None
        worker.check = lambda: worker.failed
        worker.stop = lambda **kw: setattr(worker, "stopped", True)

        def receive():
            result, worker.result = worker.result, None
            return result

        worker.take_result = receive
    elif mode == "shm":
        node._shm_pending, node._shm_stop_evt = {}, threading.Event()

        def poll(timeout):
            node._shm_stop_evt.set()
            return 1, _epoch(), 2.0

        node._shm_tick = Obj(busy=False, dropped=0, inflight=0, last_ipc_ms=0., poll=poll,
                             submit=lambda **kw: node.sent.append(kw) is None)
    return node


def _reply(node):
    ctx = node._async_ctx
    node._async.result = dict(req_id=1, epoch_id=1, calib_epoch="A", generation=4, stamps=dict(ctx["stamps"]),
                              epoch=_epoch(), side_fresh_ok=True, calib_rejected=[], view_status={}, calib_diag={},
                              timings_ms={})


def test_serial_default_and_exclusive_workers(module, monkeypatch):
    monkeypatch.delenv("WP3_ASYNC_TICK", raising=False)
    assert module._tick_mode(False) == "serial"
    assert module._tick_mode(True) == "shm"
    monkeypatch.setenv("WP3_ASYNC_TICK", "1")
    assert module._tick_mode(False) == "async"
    with pytest.raises(ValueError, match="only one"):
        module._tick_mode(True)


@pytest.mark.parametrize("mode", ["serial", "shm", "async"])
def test_same_tracker_scene_and_health_in_all_modes(module, mode):
    node = _node(module, mode)
    node._tick_impl()
    if mode != "serial":
        assert not node.updates and len(node.sent) == 1
        node.clock.nanoseconds = 1_100_000_000
        if mode == "shm":
            node._shm_collect_loop()
        else:
            # No reply yet. A newer frame cannot replace the outstanding context.
            node.selection["h_rgb"] = 1_090_000_000
            node._tick_impl()
            assert len(node.sent) == 1 and node._async_ctx["req_id"] == 1
            _reply(node)
            node._tick_impl()
            assert len(node.sent) == 2 and node._async_ctx["req_id"] == 2
            assert node.profiles[0]["request_ros_ns"] == 1_020_000_000
    assert not node.errors
    assert node.updates == [(1_000_000_000, pytest.approx(node.clock.nanoseconds * 1e-9), True)]
    assert node.scenes == [dict(epoch_id=1, stamp=1_000_000_000, tracks=[1], status="ok")]
    assert node.health[0]["tier_c"]["cpp_ingest"]["views"]["side"]["ready"]
    assert node.health[0]["tick_start_ns"] == 1_020_000_000
    assert node.health[0]["publish_stamp_ns"] == node.clock.nanoseconds
    assert len(node.profiles) == 1 and node.profiles[0]["epoch_id"] == 1
    assert node.profiles[0]["frames"]["side"]["h_rgb"] == 1_000_000_000


@pytest.mark.parametrize("mode", ["shm", "async"])
def test_neither_worker_may_finish_an_old_calibration(module, mode):
    node = _node(module, mode)
    node._tick_impl()
    node.cfg.calib_epoch = "B"
    if mode == "shm":
        node._shm_collect_loop()
    else:
        _reply(node)
        node._tick_impl()
    assert not (node.updates or node.scenes or node.profiles or node.errors)


@pytest.mark.parametrize("fault", ["restart", "backward", "stale_depth", "paused", "wrong_request", "missing_stamp"])
def test_invalid_async_reply_never_reaches_tracker(module, fault):
    node = _node(module, "async")
    node._tick_impl()
    _reply(node)
    if fault == "restart":
        node._shm_client.producer_generation = 5
    elif fault == "backward":
        node.clock.nanoseconds -= 1
    elif fault == "stale_depth":
        node.clock.nanoseconds = 1_330_000_001
    elif fault == "paused":
        node._async_ctx["sent_mono_ns"] -= 500_000_000
    elif fault == "wrong_request":
        node._async.result["req_id"] += 1
    else:
        node._async.result["epoch"].stamp_ns = None
    node._tick_impl()
    assert node._async_stats["last_drop"]
    assert not (node.updates or node.scenes or node.profiles or node.errors)


@pytest.mark.parametrize("stamp", [None, 0, 1_020_000_001, 600_000_000])
def test_bad_depth_never_submitted(module, stamp):
    node = _node(module, "async")
    node.selection["h_dep"] = stamp
    node._tick_impl()
    assert not (node.sent or node.updates or node.scenes)


def test_expiry_during_serialisation_blocks_scene(module):
    node = _node(module, "async")
    node._tick_impl()
    _reply(node)
    build = module.build_atomic_scene_payload

    def slow_build(*args, **kwargs):
        node.clock.nanoseconds = 1_330_000_001
        return build(*args, **kwargs)

    module.build_atomic_scene_payload = slow_build
    node._tick_impl()
    assert len(node.updates) == 1 and node._async_stats["last_drop"] == "too_old"
    assert not (node.scenes or node.health or node.profiles)


@pytest.mark.parametrize("fault", ["failed", "submit"])
def test_failure_discards_pending_result_and_reselects_serial(module, fault):
    node = _node(module, "async")
    worker, cache = node._async, node.temporal_cache
    node._tick_impl()
    _reply(node)
    if fault == "failed":
        worker.failed = "timeout"
    else:
        node.selection["h_dep"] = node.selection["h_rgb"] = 1_010_000_000
        worker.submit = lambda req: False
    node._tick_impl()
    assert worker.stopped and node._async is None and node._async_ctx is None
    assert node.temporal_cache is not cache
    assert len(node.scenes) == 1 and node.scenes[0]["epoch_id"] == 2
    assert node._async_stats["published"] == 0 and node._async_stats["fallback"]


def test_worker_startup_failure_keeps_serial(module, monkeypatch):
    node = _node(module, "serial")
    node._tick_cb_group = None
    node.create_guard_condition = lambda *args, **kw: Obj(trigger=lambda: None)
    removed = []
    node.destroy_guard_condition = removed.append

    def fail(**kw):
        raise OSError("child unavailable")

    monkeypatch.setattr(module, "AsyncTickWorker", fail)
    node._start_async_tick(15.)
    assert node._async is None and node._async_gc is None and len(removed) == 1
    assert node._async_stats["fallback"] == "startup_failed"
    node._tick_impl()
    assert len(node.scenes) == 1


@pytest.mark.parametrize("gap,expected", [(199, []), (200, [1])])
def test_watcher_compares_node_clock_with_node_clock(module, gap, expected):
    node = _node(module, "async")
    node._last_tick_end_ns, node._min_trigger_gap_ns = 1_800_000_000_000_000_000, 200
    node.clock.nanoseconds = node._last_tick_end_ns + gap
    node._shm_last_global_seq = 0
    node._shm_client.global_frame_seq = lambda: 1
    turns = iter((False, True))
    node._shm_stop = Obj(is_set=lambda: next(turns), wait=lambda *_: None)
    called = []
    node._pair_gc = Obj(trigger=lambda: called.append(1))
    node._shm_watch_loop()
    assert called == expected


def test_worker_cannot_raise_configured_age_limit(module, monkeypatch):
    node = _node(module, "serial")
    node._tick_cb_group = None
    node.create_guard_condition = lambda *args, **kw: Obj(trigger=lambda: None)
    monkeypatch.setenv("WP3_ASYNC_MAX_RESULT_AGE_S", "9.0")
    monkeypatch.setattr(module, "AsyncTickWorker", lambda **kw: Obj(**kw))
    node._start_async_tick(15.)
    assert node._async_max_age_s == .35
