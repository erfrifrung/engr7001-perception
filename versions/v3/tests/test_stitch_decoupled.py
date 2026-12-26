"""4 Dec 2026 (twin lab): with WP3_STITCH_HZ > 0 the 3D stitcher runs on its own timer, so the point cloud keeps
coming at that rate even when the perception tick (block solver) is slow."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import pytest

IMPL_ROOT = Path(__file__).resolve().parents[1]
for p in (IMPL_ROOT, IMPL_ROOT / "scripts", IMPL_ROOT / "ros2_ws" / "src" / "wp3_live_perception"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

rclpy = pytest.importorskip("rclpy", reason="Stitch timer needs the ROS 2 Python runtime")
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Header, UInt8MultiArray
from tf2_msgs.msg import TFMessage
from scipy.spatial.transform import Rotation

from wp3_live.geometry_cache import CameraModelCache  # noqa: E402
from run_printed_jenga_suite import make_synthetic_cameras, render_synthetic_scene  # noqa: E402


@pytest.mark.parametrize("hz", [0.0, 8.0])
def test_stitcher_timer_runs_independently_of_a_slow_tick(tmp_path, monkeypatch, hz):
    monkeypatch.setenv("WP3_STITCH_HZ", str(hz))
    monkeypatch.setenv("WP3_STITCH_STRIDE", "4")
    from wp3_live_perception import live_node as ln
    rclpy.init()
    node = driver = None
    try:
        driver = rclpy.create_node("wp3_stitch_test_harness")
        node = ln.WP3LivePerceptionNode(parameter_overrides=[
            Parameter("config", Parameter.Type.STRING,
                      str(IMPL_ROOT / "ros2_ws/src/wp3_live_perception/config/printed_jenga_live.json")),
            Parameter("policy", Parameter.Type.STRING, "merged_corroborated"),
            Parameter("third_ns", Parameter.Type.STRING, ""),
            Parameter("save_dir", Parameter.Type.STRING, str(tmp_path / "live_run")),
            Parameter("rate_hz", Parameter.Type.DOUBLE, 15.0),
            Parameter("advisory_mode", Parameter.Type.STRING, "on"),
            Parameter("enable_gpu_stitcher", Parameter.Type.BOOL, True),
            Parameter("gpu_mode", Parameter.Type.STRING, "off"),
        ])
        node.cfg.calib_epoch = "loopback_calib"
        assert node._stitch_hz == hz
        # make the perception tick slow, like the block solver on wooden cubes (~300 ms)
        real_tick = node._tick

        def slow_tick():
            real_tick()
            time.sleep(0.3)
        node._tick = slow_tick
        for t in list(node.timers):
            if t.callback == real_tick:
                t.callback = slow_tick

        qos_tf = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        pub_tf = driver.create_publisher(TFMessage, "/tf_static", qos_tf)
        pub_js = driver.create_publisher(JointState, "/joint_states", 10)
        pubs = {r: (driver.create_publisher(Image, f"{ns}/color/image_raw", qos),
                    driver.create_publisher(Image, f"{ns}/aligned_depth_to_color/image_raw", qos),
                    driver.create_publisher(CameraInfo, f"{ns}/color/camera_info", qos))
                for r, ns in {"wrist": "/perception/wrist", "side": "/perception/tripod"}.items()}
        clouds = []
        driver.create_subscription(UInt8MultiArray, "/wp3_live/stitched_cloud_bin", lambda m: clouds.append(time.monotonic()), 10)

        ex = MultiThreadedExecutor(num_threads=5)
        ex.add_node(driver)
        ex.add_node(node)
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:
            ex.spin_once(timeout_sec=0.02)

        cache = CameraModelCache()
        cam_w, Tw, cam_s, Ts = make_synthetic_cameras(cache)
        rw, dw, rs, ds = render_synthetic_scene(cam_w, Tw, cam_s, Ts, [
            {"cx": 0.0, "cy": 0.0, "z0": 0.0, "z1": 0.015, "L": 0.075, "W": 0.025, "yaw_rad": 0.0}])
        tfs = []
        for child, T in ((cam_w.frame_id, Tw), (cam_s.frame_id, Ts)):
            tr = TransformStamped()
            tr.header.frame_id, tr.child_frame_id = "jenga_table", child
            tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = [float(v) for v in T[:3, 3]]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w = [float(v) for v in q]
            tfs.append(tr)
        pub_tf.publish(TFMessage(transforms=tfs))
        bridge = CvBridge()

        def cinfo(cam, stamp):
            ci = CameraInfo()
            ci.header.frame_id, ci.header.stamp = cam.frame_id, stamp
            ci.width, ci.height = cam.width, cam.height
            ci.k, ci.d = cam.K_f64.ravel().tolist(), cam.D_f64.tolist()
            return ci

        t0 = time.monotonic()
        last_pub = 0.0
        while time.monotonic() - t0 < 4.0:                       # cameras at 15 Hz for 4 s
            if time.monotonic() - last_pub >= 1 / 15:
                last_pub = time.monotonic()
                st = node.get_clock().now().to_msg()
                pub_js.publish(JointState(header=Header(stamp=st), position=[0.0] * 6))
                for role, cam, rgb, dep in (("wrist", cam_w, rw, dw), ("side", cam_s, rs, ds)):
                    pr, pd, pc = pubs[role]
                    mr = bridge.cv2_to_imgmsg(rgb, encoding="rgb8"); mr.header.stamp = st; mr.header.frame_id = cam.frame_id
                    md = bridge.cv2_to_imgmsg(dep, encoding="16UC1"); md.header.stamp = st; md.header.frame_id = cam.frame_id
                    pc.publish(cinfo(cam, st)); pr.publish(mr); pd.publish(md)
            ex.spin_once(timeout_sec=0.005)
        late = [t for t in clouds if t - t0 > 1.0]                # steady state: last 3 s
        rate = len(late) / 3.0
        print(f"WP3_STITCH_HZ={hz}: point cloud {rate:.1f} Hz with a 300 ms tick")
        if hz > 0:
            assert rate >= 4.0, f"decoupled stitcher only {rate:.1f} Hz"
        else:
            assert rate <= 3.6, f"in-tick stitcher should be bound by the slow tick, got {rate:.1f} Hz"
    finally:
        if node is not None:
            node.destroy_node()
        if driver is not None:
            driver.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
