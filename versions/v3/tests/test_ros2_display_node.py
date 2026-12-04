"""Live ROS 2 Jazzy display-only node loopback & zero-MoveIt verification test."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import numpy as np
import pytest

IMPL_ROOT = Path(__file__).resolve().parents[1]
if str(IMPL_ROOT) not in sys.path:
    sys.path.insert(0, str(IMPL_ROOT))
sys.path.insert(0, str(IMPL_ROOT / "scripts"))
PKG_SRC = IMPL_ROOT / "ros2_ws" / "src" / "wp3_live_perception"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

rclpy = pytest.importorskip("rclpy")
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Header, String
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import MarkerArray
from scipy.spatial.transform import Rotation

from wp3_live.geometry_cache import CameraModelCache  # noqa: E402
from wp3_live_perception.live_node import WP3LivePerceptionNode  # noqa: E402
from run_printed_jenga_suite import make_synthetic_cameras, render_synthetic_scene  # noqa: E402


@pytest.mark.parametrize("with_third", [False, True])
def test_ros2_display_node_loopback_dropout_and_zero_moveit(tmp_path, with_third):
    rclpy.init()
    node = None
    driver = None
    try:
        driver = rclpy.create_node("wp3_test_harness")
        cfg_path = str(IMPL_ROOT / "ros2_ws/src/wp3_live_perception/config/printed_jenga_live.json")
        node = WP3LivePerceptionNode(
            parameter_overrides=[
                Parameter("config", Parameter.Type.STRING, cfg_path),
                Parameter("policy", Parameter.Type.STRING, "merged_corroborated"),
                Parameter("third_ns", Parameter.Type.STRING, "/perception/third" if with_third else ""),
                Parameter("save_dir", Parameter.Type.STRING, str(tmp_path / "live_run")),
                Parameter("rate_hz", Parameter.Type.DOUBLE, 20.0),
            ]
        )
        node.cfg.calib_epoch = "loopback_calib"
        node.watchdog.max_age_s = 0.5
        node.watchdog.freeze_timeout_s = 0.55

        # Verify ZERO MoveIt services or clients exist on node!
        srvs = node.get_service_names_and_types_by_node(node.get_name(), node.get_namespace())
        assert not [s for s in srvs if "planning_scene" in s[0]]

        # Publishers mimicking RealSense drivers (RELIABLE images + VOLATILE CameraInfo!)
        latched_tf_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST, depth=1)
        rel_vol = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=1)
        pub_tf_s = driver.create_publisher(TFMessage, "/tf_static", latched_tf_qos)
        pub_js = driver.create_publisher(JointState, "/joint_states", 10)
        pubs = {}
        namespaces = {"wrist": "/perception/wrist", "side": "/perception/tripod"}
        if with_third:
            namespaces["third"] = "/perception/third"
        for role, ns in namespaces.items():
            pubs[role] = (
                driver.create_publisher(Image, f"{ns}/color/image_raw", rel_vol),
                driver.create_publisher(Image, f"{ns}/aligned_depth_to_color/image_raw", rel_vol),
                driver.create_publisher(CameraInfo, f"{ns}/color/camera_info", rel_vol),
            )

        received_scenes = []
        received_overlays = []
        received_markers = []
        driver.create_subscription(String, "/wp3_live/scene_observation", lambda m: received_scenes.append(json.loads(m.data)), 10)
        driver.create_subscription(Image, "/wp3_live/overlay", lambda m: received_overlays.append(m), 10)
        driver.create_subscription(MarkerArray, "/wp3_live/markers", lambda m: received_markers.append(m), 10)

        # Wait up to 2.0 s for full DDS pub/sub discovery (before publishing any sensor frames)
        exec_ = SingleThreadedExecutor()
        exec_.add_node(driver)
        exec_.add_node(node)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            exec_.spin_once(timeout_sec=0.02)
            all_pubs = [pub for group in pubs.values() for pub in group] + [node.pub_scene]
            if all(p.get_subscription_count() >= 1 for p in all_pubs):
                break
        received_scenes.clear()
        received_overlays.clear()
        received_markers.clear()

        cache = CameraModelCache()
        cam_w, Tw, cam_s, Ts = make_synthetic_cameras(cache)
        rw, dw, rs, ds = render_synthetic_scene(
            cam_w, Tw, cam_s, Ts,
            [
                {"cx": 0.0, "cy": -0.0125, "z0": 0.0, "z1": 0.015, "L": 0.075, "W": 0.025, "yaw_rad": 0.0},
                {"cx": 0.0, "cy": 0.0125, "z0": 0.0, "z1": 0.015, "L": 0.075, "W": 0.025, "yaw_rad": 0.0},
            ],
            seams_top=[{"p0": (-0.037, 0.0), "p1": (0.037, 0.0), "z": 0.015}],
            end_breaks=[{"x": -0.0375, "y": 0.0, "z0": 0.0, "z1": 0.015}, {"x": 0.0375, "y": 0.0, "z0": 0.0, "z1": 0.015}],
        )

        # Publish /tf_static
        tfs = []
        camera_transforms = [(cam_w.frame_id, Tw), (cam_s.frame_id, Ts)]
        camera_inputs = [("wrist", cam_w, rw, dw), ("side", cam_s, rs, ds)]
        if with_third:
            third_frame = "third_color_optical_frame"
            camera_transforms.append((third_frame, Ts))
            camera_inputs.append(("third", replace(cam_s, frame_id=third_frame), rs, ds))
        for child, T in camera_transforms:
            tr = TransformStamped()
            tr.header.frame_id = "jenga_table"
            tr.child_frame_id = child
            tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = [float(v) for v in T[:3, 3]]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w = [float(v) for v in q]
            tfs.append(tr)
        pub_tf_s.publish(TFMessage(transforms=tfs))

        def make_cinfo(cam, stamp):
            ci = CameraInfo()
            ci.header.frame_id = cam.frame_id
            ci.header.stamp = stamp
            ci.width, ci.height = cam.width, cam.height
            ci.k = cam.K_f64.ravel().tolist()
            ci.d = cam.D_f64.tolist()
            return ci

        def spin_for(dur_s: float) -> None:
            t_end = time.monotonic() + dur_s
            while time.monotonic() < t_end:
                exec_.spin_once(timeout_sec=0.01)

        bridge = CvBridge()
        spin_for(0.06)  # Allow /tf_static callback to reach node's tf_buffer
        # Spin dual-camera ticks with stationary joint_states.
        # V3.1: deterministic on slow hosts. Each iteration delivers two joint samples *before* the frame (the dwell
        # gate needs >= 2 inside its 150 ms window), then waits (bounded) for the tick on that frame instead of a
        # fixed 80 ms spin that one slow tick can consume on the shared single-threaded executor.
        for k in range(6):
            for _ in range(2):
                pub_js.publish(JointState(header=Header(stamp=node.get_clock().now().to_msg()), position=[0.0] * 6))
                spin_for(0.01)
            now_msg = node.get_clock().now().to_msg()
            now_ns_k = int(now_msg.sec) * 1_000_000_000 + int(now_msg.nanosec)
            pub_js.publish(JointState(header=Header(stamp=now_msg), position=[0.0] * 6))
            for role, cam, rgb, dep in camera_inputs:
                pr, pd, pci = pubs[role]
                m_rgb = bridge.cv2_to_imgmsg(rgb, encoding="rgb8"); m_rgb.header.stamp = now_msg; m_rgb.header.frame_id = cam.frame_id
                m_dep = bridge.cv2_to_imgmsg(dep, encoding="16UC1"); m_dep.header.stamp = now_msg; m_dep.header.frame_id = cam.frame_id
                pci.publish(make_cinfo(cam, now_msg)); pr.publish(m_rgb); pd.publish(m_dep)
            wait_tick = time.monotonic() + 0.6
            while time.monotonic() < wait_tick and not any(s.get("observation_stamp_ns", 0) >= now_ns_k for s in received_scenes):
                exec_.spin_once(timeout_sec=0.01)
            spin_for(0.02)

        assert any(s["fallback_mode"] == "dual_view" and len(s["tracks"]) == 2 for s in received_scenes), f"Got scenes: {received_scenes}"
        if with_third:
            assert any(
                scene["camera_health"]["third"]["cut_status"] == "eligible"
                and scene["camera_health"]["third"]["cut_verdicts"]
                for scene in received_scenes
            )
        assert len(received_overlays) >= 1 and len(received_markers) >= 1
        assert (tmp_path / "live_run" / "live_predictions.jsonl").is_file()

        # A newer unmatched RGB callback must not overwrite the last complete exposure.
        paired_ns = int(now_msg.sec) * 1_000_000_000 + int(now_msg.nanosec)
        # V3.1: the shared single-threaded executor may still hold the last pair's callbacks if a tick used the
        # whole spin window on a slow host; wait (bounded) until both halves of that exposure have arrived.
        wait_pair = time.monotonic() + 1.0
        while time.monotonic() < wait_pair and not (
            paired_ns in node._latest["wrist"]["rgb"] and paired_ns in node._latest["wrist"]["depth"]
        ):
            exec_.spin_once(timeout_sec=0.01)
        unmatched = bridge.cv2_to_imgmsg(rw, encoding="rgb8")
        unmatched.header.frame_id = cam_w.frame_id
        offset_ns = int(node.cfg.thresholds.max_pair_skew_s * 1e9) + 100_000_000
        unmatched.header.stamp = Time(nanoseconds=paired_ns + offset_ns).to_msg()
        node._on_img("wrist", "rgb", unmatched)
        view, health = node._build_view("wrist", paired_ns * 1e-9 + 0.05)
        assert health["status"] == "ok"
        assert view is not None and view.stamp_ns == paired_ns

        # Stop the fixed cameras. Send fresh wrist exposures until the
        # executor delivers one within the watchdog and dwell windows.
        spin_for(0.06)
        time.sleep(0.65)
        wrist_rgb = bridge.cv2_to_imgmsg(rw, encoding="rgb8")
        wrist_depth = bridge.cv2_to_imgmsg(dw, encoding="16UC1")
        wrist_rgb.header.frame_id = wrist_depth.header.frame_id = cam_w.frame_id
        first_wrist_only_stamp = node.get_clock().now().nanoseconds

        def wrist_only_seen():
            return any(scene["observation_stamp_ns"] >= first_wrist_only_stamp
                       and scene["fallback_mode"] == "wrist_only"
                       for scene in received_scenes)

        for _ in range(3):
            for _ in range(3):
                pub_js.publish(JointState(header=Header(stamp=node.get_clock().now().to_msg()), position=[0.0] * 6))
                spin_for(0.01)
            stamp = node.get_clock().now().to_msg()
            wrist_rgb.header.stamp = wrist_depth.header.stamp = stamp
            pubs["wrist"][2].publish(make_cinfo(cam_w, stamp))
            pubs["wrist"][0].publish(wrist_rgb)
            pubs["wrist"][1].publish(wrist_depth)
            wait_end = time.monotonic() + 0.85
            while time.monotonic() < wait_end and not wrist_only_seen():
                exec_.spin_once(timeout_sec=0.02)
            if wrist_only_seen():
                break
        assert wrist_only_seen(), "No wrist-only scene was published after fixed-camera dropout"

        # Complete stream loss (BOTH wrist and side stop for > 0.65 s) -> MUST publish stale/no_valid_stream & degrade tracks!
        n_before_loss = len(received_scenes)
        time.sleep(0.65)
        # V3.1: judge a scene published AFTER the outage (a scene published before the sleep can still be in
        # flight and arrive first on the shared executor).
        t_loss_ns = node.get_clock().now().nanoseconds
        # Requirement under test: loss is REPORTED within a bound (1.2 s after the outage), with heartbeats.
        wait_loss = time.monotonic() + 1.2
        while time.monotonic() < wait_loss and not any(
            s["publish_stamp_ns"] >= t_loss_ns and s["fallback_mode"] == "no_valid_stream"
            for s in received_scenes[n_before_loss:]
        ):
            exec_.spin_once(timeout_sec=0.02)
        post = [s for s in received_scenes[n_before_loss:] if s["publish_stamp_ns"] >= t_loss_ns]
        assert post, "Node stopped publishing heartbeat after complete stream loss!"
        lost = [s for s in post if s["fallback_mode"] == "no_valid_stream"]
        assert lost, f"stream loss not reported within 1.2 s: {[s['fallback_mode'] for s in post]}"
        last_loss = lost[-1]
        assert last_loss["fallback_mode"] == "no_valid_stream"
        assert all(tr["state"] in ("OCCLUDED", "STALE") for tr in last_loss["tracks"])
    finally:
        if node is not None:
            node.destroy_node()
        if driver is not None:
            driver.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_advisory_off_skips_workers_and_backend(monkeypatch):
    from wp3_live_perception import live_node

    def unexpected_start(*args, **kwargs):
        pytest.fail("advisory off started a GPU worker or queried its backend")

    for name in ("AsyncStitchWorker", "AsyncDetectorWorker", "AsyncBoundaryWorker",
                 "SAM2MaskChallenger", "select_gpu_backend"):
        monkeypatch.setattr(live_node, name, unexpected_start)

    names = ("enable_gpu_stitcher", "enable_gpu_detector", "enable_gpu_boundaries", "enable_gpu_mask_worker")
    rclpy.init()
    node = None
    try:
        node = WP3LivePerceptionNode(parameter_overrides=[
            Parameter(name, Parameter.Type.BOOL, True) for name in names
        ])
        assert node.cfg.thresholds.max_cross_view_skew_s == pytest.approx(0.070)
        assert all(worker is None for worker in (
            node._env_stitcher, node._detector_worker, node._boundary_worker, node._mask_worker,
        ))
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
