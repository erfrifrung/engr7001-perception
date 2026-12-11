"""Live node with WP3_ASYNC_TICK=1 on a fake C++ ingest SHM (unique test name, run with ROS_DOMAIN_ID != 67):
publishes poses from the overlapped worker, then falls back to serial ticks when the child is killed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "wp3_live_perception"))

rclpy = pytest.importorskip("rclpy")
if os.environ.get("ROS_DOMAIN_ID", "0") == "67":
    pytest.skip("never run node tests on the live domain 67", allow_module_level=True)
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from fake_shm_producer import FakeIngestProducer  # noqa: E402
from test_async_tick import FRAME, H, K, T_CAM, W, frames  # noqa: E402,F401


def _tfmsg():
    out = []
    for role, T in T_CAM.items():
        tr = TransformStamped()
        tr.header.frame_id = "jenga_table"
        tr.child_frame_id = FRAME[role]
        tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = (float(v) for v in T[:3, 3])
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w = (float(v) for v in q)
        out.append(tr)
    return TFMessage(transforms=out)


def _run_node(frames, async_on: bool, seconds: float, kill_after_s: float | None = None):
    from wp3_live_perception.live_node import WP3LivePerceptionNode
    os.environ["WP3_ASYNC_TICK"] = "1" if async_on else "0"
    name = f"/wp3_test_async_node_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    prod = FakeIngestProducer(name, W, H)
    for role in FRAME:
        prod.set_camera_info(role, K, FRAME[role])
    rclpy.init()
    node = driver = None
    profiles, scenes = [], []
    try:
        driver = rclpy.create_node("wp3_async_test_driver")
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        driver.create_publisher(TFMessage, "/tf_static", qos).publish(_tfmsg())
        driver.create_subscription(String, "/wp3_live/tick_profile", lambda m: profiles.append((time.monotonic(), json.loads(m.data))), 50)
        driver.create_subscription(String, "/wp3_live/scene_observation", lambda m: scenes.append((time.monotonic(), json.loads(m.data))), 50)
        node = WP3LivePerceptionNode(parameter_overrides=[
            Parameter("use_cpp_ingest", Parameter.Type.BOOL, True),
            Parameter("shm_name", Parameter.Type.STRING, name),
            Parameter("third_ns", Parameter.Type.STRING, "/perception/third"),
            Parameter("publish_overlay", Parameter.Type.BOOL, False),
            Parameter("rate_hz", Parameter.Type.DOUBLE, 30.0),
        ])
        node.cfg.enable_robot_self_filter = False   # no arm TF here: avoid the 15 ms link6 lookup wait per epoch
        ex = SingleThreadedExecutor()
        ex.add_node(driver)
        ex.add_node(node)
        t0 = time.monotonic()
        next_pub = t0
        killed = None
        while time.monotonic() - t0 < seconds:
            now = time.monotonic()
            if now >= next_pub:
                st = time.time_ns()
                for role in FRAME:
                    prod.publish(role, frames[role][0], frames[role][1], st)
                next_pub += 1.0 / 30.0
            if kill_after_s is not None and killed is None and now - t0 > kill_after_s and node._async is not None \
                    and node._async.child_pid:
                killed = now
                os.kill(node._async.child_pid, signal.SIGKILL)
            ex.spin_once(timeout_sec=0.002)
        return node, profiles, scenes, killed
    finally:
        if node is not None:
            node.destroy_node()
        if driver is not None:
            driver.destroy_node()
        rclpy.shutdown()
        prod.close()
        os.environ.pop("WP3_ASYNC_TICK", None)


def _summary(profiles, scenes, t_from):
    p = [d for t, d in profiles if t >= t_from]
    s = [d for t, d in scenes if t >= t_from]
    tot = np.array([d["tick_total_ms"] for d in p]) if p else np.array([np.nan])
    return p, s, tot


def test_node_async_publishes_then_falls_back_on_child_kill(frames):
    node, profiles, scenes, killed = _run_node(frames, True, 9.0, kill_after_s=6.0)
    assert killed is not None
    t_warm = profiles[0][0] + 1.5 if profiles else 0
    p_async = [d for t, d in profiles if t_warm <= t < killed]
    p_after = [d for t, d in profiles if t > killed + 0.5]
    assert p_async and all(d.get("async") for d in p_async), "async results must be published"
    assert p_after and not any(d.get("async") for d in p_after), "serial ticks after the child died"
    s_async = [d for t, d in scenes if t_warm <= t < killed]
    s_after = [d for t, d in scenes if t > killed + 0.5]
    assert s_async and s_after
    n_async = [len(d.get("tracks", [])) for d in s_async]
    n_after = [len(d.get("tracks", [])) for d in s_after]
    assert max(n_async) == 3 and n_after[-1] == 3, (n_async[-5:], n_after[-5:], s_async[-1].get("status"))
    assert node._async_stats["fallback"] is not None
    # timing summary (parent tick cost, publish rate) for the report; -s to see it
    for label, ps, ss in (("async", p_async, s_async), ("serial", p_after, s_after)):
        tot = np.array([d["tick_total_ms"] for d in ps])
        stamps = sorted(d["tick_start_ros_ns"] for d in ps)
        rate = (len(stamps) - 1) / max(1e-9, (stamps[-1] - stamps[0]) * 1e-9) if len(stamps) > 1 else 0.0
        child = [d["child_ms"]["total"] for d in ps if d.get("child_ms")]
        print(f"[{label}] published epochs={len(ps)} rate={rate:.1f} Hz parent tick p50={np.percentile(tot, 50):.1f} "
              f"p95={np.percentile(tot, 95):.1f} ms"
              + (f" child compute p50={np.percentile(child, 50):.1f} p95={np.percentile(child, 95):.1f} ms" if child else ""))
        keys = sorted({k for d in ps for k in d["stages_ms"]})
        print("   stages p50 ms:", {k: round(float(np.median([d["stages_ms"].get(k, 0.0) for d in ps])), 2) for k in keys})
