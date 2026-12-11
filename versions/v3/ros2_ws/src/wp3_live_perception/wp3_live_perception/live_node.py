"""Display-only ROS 2 Jazzy node wrapping the shared wp3_live core (ZERO MoveIt/robot-actuation calls)."""
from __future__ import annotations

import array
import gc
from dataclasses import replace
import hashlib
import json
import gc as _gc
import time as _time
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation

from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import Header, String, UInt8MultiArray
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray


def _ensure_wp3_live_on_path() -> None:
    """Locate WP3-Live-Implementation root so wp3_live works with both symlink and installed trees."""
    for p in Path(__file__).resolve().parents:
        if (p / "wp3_live" / "__init__.py").is_file():
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            return


_ensure_wp3_live_on_path()
from wp3_live import (  # noqa: E402
    EpochTemporalCache,
    ViewInput,
    configure_single_thread_libs,
    load_runtime_config,
    run_perception_epoch,
)
from wp3_live.advisory import SubmitThrottle
from wp3_live.contract import build_atomic_scene_payload, track_dimensions  # noqa: E402
from wp3_live.dwell_gate import WristDwellGate  # noqa: E402
from wp3_live.calib_check import CalibrationMonitor, TablePlaneCheck, transform_delta  # noqa: E402
from wp3_live.fusion_tracker import StreamWatchdog, tracker_from_config  # noqa: E402
from wp3_live.geometry_cache import CameraModelCache, StaticTFCache  # noqa: E402
from wp3_live.gpu_boundary_generator import AsyncBoundaryWorker, GPUBoundaryGenerator  # noqa: E402
from wp3_live.gpu_env_stitcher import AsyncStitchWorker, MultiViewEnvironmentStitcher, epoch_tag  # noqa: E402
from wp3_live.stitch_process import make_stitch_worker
from wp3_live.shm_ingest_client import select_nearest_stamp  # noqa: E402
from wp3_live.advisory_process import make_advisory_workers
from wp3_live.shm_ingest_client import ShmIngestClient
from wp3_live.async_tick import AsyncTickWorker, async_result_drop_reason  # noqa: E402
from wp3_live.cpp_bridge import cpp_core_status, get_cpp_core  # noqa: E402
from wp3_live.gpu_mask_worker import AsyncMaskWorker, SAM2MaskChallenger  # noqa: E402
from wp3_live.gpu_object_detector import AsyncDetectorWorker, GPUObjectDetector  # noqa: E402
from wp3_live.io_worker import AsyncIOArtifactWriter  # noqa: E402
from wp3_live.overlay import render_overlay  # noqa: E402
from wp3_live.rocm_venv_bridge import select_gpu_backend  # noqa: E402

configure_single_thread_libs()


ROBOT_LINKS = ("link_base", "link1", "link2", "link3", "link4", "link5", "link6", "link_tcp")


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _package_code_hash() -> str:
    """Hash this node plus every wp3_live module, so V2/V3/V3.1 runs are distinguishable in logs."""
    import wp3_live

    h = hashlib.sha256()
    files = [Path(__file__).resolve()] + sorted(Path(wp3_live.__file__).resolve().parent.glob("*.py"))
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


class WP3LivePerceptionNode(Node):
    """Display-only perception node with bounded RGB/depth pairing buffers."""

    def __init__(self, *, parameter_overrides=None) -> None:
        self._io_writer = None
        self._mask_worker = None
        self._detector_worker = None
        self._boundary_worker = None
        self._env_stitcher = None
        self._pair_gc = None
        self._gc_frozen = False
        self._gc_we_disabled = False
        super().__init__("wp3_live_node", parameter_overrides=parameter_overrides or [])
        self.declare_parameter("config", "")
        self.declare_parameter("policy", "merged_corroborated")
        self.declare_parameter("wrist_ns", "/perception/wrist")
        self.declare_parameter("side_ns", "/perception/tripod")
        self.declare_parameter("third_ns", "")
        self.declare_parameter("use_side_verifier", True)
        self.declare_parameter("publish_overlay", True)
        self.declare_parameter("save_dir", "")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("use_cpp_ingest", False)
        self.declare_parameter("shm_name", "")
        self.declare_parameter("advisory_out_of_process", True)
        self.declare_parameter("enable_gpu_mask_worker", False)
        self.declare_parameter("sam2_weights_path", "")
        self.declare_parameter("enable_gpu_stitcher", False)
        self.declare_parameter("stitcher_mode", "splats")
        self.declare_parameter("stitcher_stride", 2)
        # P0 v2: a 414 ms stitch throttled to 5 Hz is still ~100% duty, and a 785 ms YOLOE pass at 0.5 Hz is ~39%, both
        # in the same process (GIL) and on the same GPU as the 15 Hz tick. Real-time default: advisory work OFF.
        self.declare_parameter("advisory_mode", "off")          # off | throttled | on
        self.declare_parameter("stitch_min_period_s", 2.0)      # used in "throttled": stitcher <= 0.5 Hz
        self.declare_parameter("semantic_min_period_s", -1.0)   # used in "throttled": <0 = learned detector off
        self.declare_parameter("enable_gpu_detector", False)
        self.declare_parameter("detector_weights_path", "")
        self.declare_parameter("visual_prompts_path", "")
        self.declare_parameter("semantic_prompts", "")
        self.declare_parameter("cross_view_max_skew_s", 0.070)
        # Z-buffered 2D->3D mask fusion tolerance (mm); <= 0 disables the occlusion test.
        self.declare_parameter("semantic_zbuffer_tol_mm", 12.0)
        self.declare_parameter("enable_gpu_boundaries", False)
        self.declare_parameter("gpu_mode", "auto")   # auto | on (GPU required, else startup failure) | off
        # V3.1: frame skipping re-publishes cached geometry, so it is opt-in.
        self.declare_parameter("enable_temporal_skip", False)
        # V3.1: the live default is the V2 path. The ROS parameter wins over the JSON profile for this switch.
        self.declare_parameter("enable_v3_regions", False)
        # Empty / negative = keep the JSON profile (or dataclass default) value.
        self.declare_parameter("v3_solver", "")
        self.declare_parameter("v3_frame_budget_ms", -1.0)
        self.declare_parameter("persistent_joint_occlusion", True)
        self.declare_parameter("reanchor_after", 2)
        # Robot TF must be within this of the camera frame stamp to be used (never unbounded "latest").
        self.declare_parameter("robot_tf_max_age_s", 0.050)
        # V3.2 (fault #10): re-read fixed camera transforms this often; a changed /tf_static starts a new
        # calibration epoch (tracks from the old calibration are dropped). <= 0 = V3.1 (cached for the node lifetime).
        self.declare_parameter("static_tf_refresh_s", 1.0)
        # V3.2: per-camera table-plane check against the calibration; a camera in "mismatch" is not fused.
        self.declare_parameter("calibration_check", True)
        self.declare_parameter("plane_max_offset_mm", 15.0)
        # V3.2: optional tracker runtime switches ("" = keep JSON/dataclass default) & event-driven wakeup
        self.declare_parameter("tracker_merge_overlapping", "")
        self.declare_parameter("retire_on_observed_free", "")
        self.declare_parameter("event_driven_wakeup", True)

        cfg_path = str(self.get_parameter("config").value)
        self.policy = str(self.get_parameter("policy").value)
        self.wrist_ns = str(self.get_parameter("wrist_ns").value).rstrip("/")
        self.side_ns = str(self.get_parameter("side_ns").value).rstrip("/")
        self.third_ns = str(self.get_parameter("third_ns").value).rstrip("/")
        if self.third_ns and self.third_ns in (self.wrist_ns, self.side_ns):
            raise ValueError("third_ns must identify a distinct fixed camera")
        self._camera_namespaces = {"wrist": self.wrist_ns, "side": self.side_ns}
        if self.third_ns:
            self._camera_namespaces["third"] = self.third_ns
        use_ver = bool(self.get_parameter("use_side_verifier").value)
        self.pub_overlay_flag = bool(self.get_parameter("publish_overlay").value)
        save_dir_str = str(self.get_parameter("save_dir").value)
        rate_hz = max(1.0, float(self.get_parameter("rate_hz").value))
        mode = str(self.get_parameter("advisory_mode").value).strip().lower()
        if mode not in ("off", "throttled", "on"):
            raise ValueError(f"invalid advisory_mode: {mode!r}")
        stitch_period = float(self.get_parameter("stitch_min_period_s").value) if mode == "throttled" else 0.0
        semantic_period = float(self.get_parameter("semantic_min_period_s").value) if mode == "throttled" else 0.0
        cross_view_max_skew_s = float(self.get_parameter("cross_view_max_skew_s").value)
        if not np.isfinite(cross_view_max_skew_s) or cross_view_max_skew_s <= 0:
            raise ValueError("cross_view_max_skew_s must be positive and finite")
        if not np.isfinite(stitch_period) or not np.isfinite(semantic_period):
            raise ValueError("advisory periods must be finite")
        use_gpu_worker = mode != "off" and bool(self.get_parameter("enable_gpu_mask_worker").value)
        enable_stitch = mode != "off" and stitch_period >= 0 and bool(self.get_parameter("enable_gpu_stitcher").value)
        enable_detector = mode != "off" and semantic_period >= 0 and bool(self.get_parameter("enable_gpu_detector").value)
        enable_boundary = mode != "off" and semantic_period >= 0 and bool(self.get_parameter("enable_gpu_boundaries").value)
        self._advisory_mode = mode
        self.get_logger().info(f"advisory_mode={mode}; cross_view_max_skew_s={cross_view_max_skew_s}")
        sam2_weights = str(self.get_parameter("sam2_weights_path").value)
        use_temporal_skip = bool(self.get_parameter("enable_temporal_skip").value)

        overrides: dict[str, Any] = {
            "use_side_verifier": use_ver,
            "enable_temporal_skip": use_temporal_skip,
            "enable_v3_regions": bool(self.get_parameter("enable_v3_regions").value),
            "persistent_joint_occlusion": bool(self.get_parameter("persistent_joint_occlusion").value),
            "reanchor_after": int(self.get_parameter("reanchor_after").value),
        }
        v3_solver = str(self.get_parameter("v3_solver").value).strip()
        if v3_solver:
            if v3_solver not in ("prove", "enumerate", "adaptive"):
                raise ValueError(f"v3_solver must be 'prove', 'enumerate' or 'adaptive', got {v3_solver!r}")
            overrides["v3_solver"] = v3_solver
        v3_budget = float(self.get_parameter("v3_frame_budget_ms").value)
        if v3_budget > 0.0:
            overrides["v3_frame_budget_ms"] = v3_budget
        self.robot_tf_max_age_s = max(0.0, float(self.get_parameter("robot_tf_max_age_s").value))
        refresh = float(self.get_parameter("static_tf_refresh_s").value)
        self.static_tf_refresh_s = refresh if refresh > 0.0 else None
        self.calibration_check = bool(self.get_parameter("calibration_check").value)

        def _opt_bool(param_name: str, key: str) -> None:
            val = str(self.get_parameter(param_name).value).strip().lower()
            if val in ("true", "1", "on"):
                overrides[key] = True
            elif val in ("false", "0", "off"):
                overrides[key] = False
            elif val:
                raise ValueError(f"{param_name} must be boolean or empty, got {val!r}")

        _opt_bool("tracker_merge_overlapping", "tracker_merge_overlapping")
        _opt_bool("retire_on_observed_free", "retire_on_observed_free")
        self.event_driven_wakeup = bool(self.get_parameter("event_driven_wakeup").value)
        plane_max_offset = float(self.get_parameter("plane_max_offset_mm").value)
        if not np.isfinite(plane_max_offset) or plane_max_offset <= 0:
            raise ValueError("plane_max_offset_mm must be positive and finite")
        self.calib_monitor = CalibrationMonitor(plane=TablePlaneCheck(
            max_offset_mm=plane_max_offset, warn_offset_mm=min(6.0, plane_max_offset),
        ))
        self.cfg = load_runtime_config(cfg_path, overrides=overrides)
        self.cfg.thresholds = replace(self.cfg.thresholds, max_cross_view_skew_s=cross_view_max_skew_s)
        self._calib_base = self.cfg.calib_epoch
        self._calib_rev = 0
        self.code_hash = _package_code_hash()
        if use_gpu_worker:
            ch = SAM2MaskChallenger(sam2_weights or None)
            if ch.available:
                self._mask_worker = AsyncMaskWorker(ch)

        self._stitcher_mode = str(self.get_parameter("stitcher_mode").value) or "splats"
        self._gpu_report = {"mode": "off", "active": "none", "reason": "V4 pipeline disabled"}
        use_gpu_flag = False
        if enable_stitch or enable_detector or enable_boundary:
            self._gpu_report = select_gpu_backend(str(self.get_parameter("gpu_mode").value))
            if not self._gpu_report.get("ok"):
                msg = f"--gpu {self._gpu_report.get('mode')} requested but unavailable: {self._gpu_report.get('reason')}"
                self.get_logger().fatal(msg)
                raise SystemExit(msg)
            use_gpu_flag = bool(self._gpu_report.get("use_gpu"))
            self.get_logger().info(
                f"V4 backend: {self._gpu_report.get('active')} (mode {self._gpu_report.get('mode')}"
                f"{', FALLBACK: ' + self._gpu_report.get('reason', '') if self._gpu_report.get('fallback') else ''})")
        self._stitch_seq = 0
        if enable_stitch:
            # 8 Dec 2026: out-of-process stitcher avoids Python GIL starvation and duplicate parent ROCm HIP contexts;
            # WP3_STITCH_PROCESS=0 or child failure falls back seamlessly to AsyncStitchWorker.
            self._env_stitcher = make_stitch_worker(
                MultiViewEnvironmentStitcher(
                    use_gpu=False,
                    stride=int(self.get_parameter("stitcher_stride").value),
                ),
                use_gpu=use_gpu_flag,
                log=self.get_logger().info,
            )
        self._advisory_hub = None
        if enable_detector or enable_boundary:
            det_w = str(self.get_parameter("detector_weights_path").value) or None
            vp_path = str(self.get_parameter("visual_prompts_path").value) or None
            sem_prompts = str(self.get_parameter("semantic_prompts").value) or None
            zb_mm = float(self.get_parameter("semantic_zbuffer_tol_mm").value)
            adv_oop = bool(self.get_parameter("advisory_out_of_process").value)
            det_worker, bnd_worker, hub = make_advisory_workers(
                enable_detector=enable_detector,
                enable_boundary=enable_boundary,
                use_gpu=use_gpu_flag,
                out_of_process=adv_oop,
                weights_path=det_w,
                prompts=sem_prompts,
                visual_prompts_path=vp_path,
                semantic_min_period_s=semantic_period,
                zbuffer_tol_m=(zb_mm / 1000.0) if zb_mm > 0.0 else None,
                log=self.get_logger().info,
            )
            self._detector_worker = det_worker
            self._boundary_worker = bnd_worker
            self._advisory_hub = hub
            learned_info = hub.detector_learned if hub is not None else (
                getattr(getattr(det_worker, "detector", None), "learned", {}) if det_worker is not None else {}
            )
            self.get_logger().info(
                f"V4 semantic layer ({'process' if hub is not None else 'thread'}): "
                f"available={learned_info.get('available')} "
                f"model={learned_info.get('model_id')} mode={learned_info.get('prompt_mode')} "
                f"reason={learned_info.get('reason') or 'ok'}"
            )

        self.save_dir = Path(save_dir_str) if save_dir_str else None
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            (self.save_dir / "overlays").mkdir(exist_ok=True)
            self._io_writer = AsyncIOArtifactWriter(self.save_dir / "live_predictions.jsonl")

        self.bridge = CvBridge()
        self.cam_cache = CameraModelCache()
        self.tf_cache = StaticTFCache()
        self.temporal_cache = EpochTemporalCache()
        self.dwell_gate = WristDwellGate(require_fk=self.cfg.require_fk_for_moving_wrist)
        self.watchdog = StreamWatchdog(
            max_age_s=self.cfg.thresholds.max_age_s,
            freeze_timeout_s=self.cfg.thresholds.freeze_timeout_s,
        )
        self.tracker = tracker_from_config(self.cfg)
        self.get_logger().info(
            f"config: enable_v3_regions={self.cfg.enable_v3_regions} v3_solver={self.cfg.v3_solver} "
            f"v3_frame_budget_ms={self.cfg.v3_frame_budget_ms} persistent_joint_occlusion={self.cfg.persistent_joint_occlusion} "
            f"reanchor_after={self.cfg.reanchor_after} enable_temporal_skip={self.cfg.enable_temporal_skip} "
            f"tracker_merge_overlapping={self.cfg.tracker_merge_overlapping} "
            f"static_tf_refresh_s={self.static_tf_refresh_s} calibration_check={self.calibration_check} "
            f"retire_on_observed_free={self.cfg.retire_on_observed_free} hidden_retire_max_s={self.cfg.hidden_retire_max_s} "
            f"require_fk_for_moving_wrist={self.cfg.require_fk_for_moving_wrist} code_hash={self.code_hash}"
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # BEST_EFFORT + VOLATILE connects cleanly to both
        # RELIABLE/BEST_EFFORT and VOLATILE/TRANSIENT_LOCAL publishers (fixes CameraInfo mismatch!)
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,  # Keep only freshest frame in DDS queue to minimize callback->tick pose age
        )

        # Keep a few headers so DDS callback order cannot discard a complete exposure.
        self._latest_lock = threading.Lock()
        self._latest: dict[str, dict[str, Any]] = {
            role: {"rgb": {}, "depth": {}, "cinfo": None} for role in self._camera_namespaces
        }
        self._last_processed_pair = ()
        self._last_health_sig = ()
        self._last_pub_wall_s = -1.0
        self._cached_robot_links: tuple[float, dict] | None = None
        self._epoch_id = 0
        self._has_joint_states = False
        self._latest_q6: list[float] | None = None
        self._latest_drive: float = 0.0
        self._last_gpu_telemetry: dict[str, Any] = {"advisory_mode": self._advisory_mode}
        self._last_triggered_stamp_ns = -1
        self._last_tick_end_ns = 0
        self._min_trigger_gap_ns = int(0.80e9 / rate_hz)

        self._sensor_cb_group = ReentrantCallbackGroup()
        self._tick_cb_group = MutuallyExclusiveCallbackGroup()
        self._tick_lock = threading.Lock()

        self._use_cpp_ingest = bool(self.get_parameter("use_cpp_ingest").value)
        self._shm_client: ShmIngestClient | None = None
        self._shm_stop = threading.Event()
        self._shm_watcher_thread: threading.Thread | None = None
        self._shm_last_global_seq = 0

        if self._use_cpp_ingest:
            shm_name = str(self.get_parameter("shm_name").value).strip()
            self._shm_client = ShmIngestClient(shm_name=shm_name)
            self._shm_client.connect()
            self.get_logger().info(
                f"Tier-C C++ SHM ingest ENABLED: shm={self._shm_client.shm_path} "
                f"(connected={self._shm_client.is_connected}, zero rclpy Image/Joint/Gyro subs)"
            )
        else:
            for role, ns in self._camera_namespaces.items():
                self.create_subscription(
                    Image, f"{ns}/color/image_raw", lambda m, r=role: self._on_img(r, "rgb", m),
                    sensor_qos, callback_group=self._sensor_cb_group,
                )
                self.create_subscription(
                    Image, f"{ns}/aligned_depth_to_color/image_raw", lambda m, r=role: self._on_img(r, "depth", m),
                    sensor_qos, callback_group=self._sensor_cb_group,
                )
                self.create_subscription(
                    CameraInfo, f"{ns}/color/camera_info", lambda m, r=role: self._on_cinfo(r, m),
                    sensor_qos, callback_group=self._sensor_cb_group,
                )

            self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10, callback_group=self._sensor_cb_group)
            self.create_subscription(Imu, f"{self.wrist_ns}/gyro/sample", self._on_gyro, 10, callback_group=self._sensor_cb_group)

        # Isolated display-only outputs (/wp3_live/* — ZERO MoveIt clients!)
        self.pub_scene = self.create_publisher(String, "/wp3_live/scene_observation", 10)
        self.pub_health = self.create_publisher(String, "/wp3_live/health", 10)
        self.pub_detections = self.create_publisher(Detection3DArray, "/wp3_live/detections3d", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/wp3_live/markers", 10)
        # 10 Dec lab profiling (opt-in levers via env; defaults keep the original behaviour)
        self.pub_tick_profile = self.create_publisher(String, "/wp3_live/tick_profile", 10)
        self._tick_profile_pending = None
        self._last_tick_start_ns = None
        self._gc_pause_ns = 0
        self._gc_t0 = 0
        def _gc_cb(phase, info):
            if phase == "start":
                self._gc_t0 = _time.perf_counter_ns()
            else:
                self._gc_pause_ns += _time.perf_counter_ns() - self._gc_t0
        _gc.callbacks.append(_gc_cb)
        self._lever_skip_unsub = os.environ.get("WP3_SKIP_UNSUBSCRIBED_MARKERS", "0") == "1"
        if os.environ.get("WP3_GC_FREEZE", "0") == "1":
            _gc.collect()
            _gc.freeze()
            _gc.set_threshold(50000, 50, 100)
            self.get_logger().warn("[lever B] gc.freeze() + gen0 threshold 50000")
        self.pub_overlay = self.create_publisher(Image, "/wp3_live/overlay", 1)
        self.pub_stitched = self.create_publisher(UInt8MultiArray, "/wp3_live/stitched_cloud_bin", 2)
        self.pub_gpu_dets = self.create_publisher(String, "/wp3_live/gpu_detections", 5)
        self.pub_boundaries = self.create_publisher(String, "/wp3_live/object_boundaries", 5)

        if enable_stitch and stitch_period > 0:
            self._env_stitcher = SubmitThrottle(self._env_stitcher, stitch_period)
        if enable_detector and semantic_period > 0:
            self._detector_worker = SubmitThrottle(self._detector_worker, semantic_period)
        if enable_boundary and semantic_period > 0:
            self._boundary_worker = SubmitThrottle(self._boundary_worker, semantic_period)
        self.create_timer(1.0 / rate_hz, self._tick, callback_group=self._tick_cb_group)
        if self._use_cpp_ingest:
            self._shm_watcher_thread = threading.Thread(
                target=self._shm_watch_loop, name="wp3_shm_watch", daemon=True
            )
            self._shm_watcher_thread.start()
        # 4/8 Dec 2026: decoupled 3D stitcher timer (WP3_STITCH_HZ > 0) keeps the point cloud independent of slow ticks.
        try:
            self._stitch_hz = min(15.0, max(0.0, float(os.environ.get("WP3_STITCH_HZ", "0") or 0.0)))
        except ValueError:
            self._stitch_hz = 0.0
        self._stitch_state_lock = threading.Lock()
        self._last_sels: dict[str, Any] = {}
        self._stitch_new = None
        self._stitch_err_t = 0.0
        if self._env_stitcher is not None and self._stitch_hz > 0.0:
            self._stitch_cb_group = MutuallyExclusiveCallbackGroup()
            self.create_timer(1.0 / self._stitch_hz, self._stitch_tick, callback_group=self._stitch_cb_group)
            self.get_logger().info(f"3D stitcher decoupled from the perception tick: {self._stitch_hz:.1f} Hz timer")
        if self.event_driven_wakeup:
            self._pair_gc = self.create_guard_condition(self._tick, callback_group=self._tick_cb_group)
        # 11 Dec: opt-in overlapped tick worker (WP3_ASYNC_TICK=1). Default 0 = the serial tick below, unchanged.
        self._async: AsyncTickWorker | None = None
        self._async_gc = None
        self._async_ctx: dict[str, Any] | None = None
        self._async_joints: list = []
        self._async_gyro: list = []
        self._async_last_stationary = False
        self._async_stats = {"published": 0, "dropped_epoch": 0, "dropped_age": 0, "fallback": None}
        self._tick_profile_extra: dict[str, Any] | None = None
        if os.environ.get("WP3_ASYNC_TICK", "0").strip() == "1":
            self._start_async_tick(plane_max_offset)
        self.get_logger().info(
            f"wp3_live_node started (policy={self.policy}, wrist={self.wrist_ns}, side={self.side_ns}, third={self.third_ns or 'disabled'}, event_wakeup={self.event_driven_wakeup}, display-only)"
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_img(self, role: str, kind: str, msg: Image) -> None:
        rx_ns = self.get_clock().now().nanoseconds
        stamp_ns = _stamp_ns(msg.header.stamp)
        trigger = False
        with self._latest_lock:
            images = self._latest[role][kind]
            images[stamp_ns] = (rx_ns, msg)
            if len(images) > 6:
                del images[next(iter(images))]
            if self._pair_gc is not None and (
                role == "wrist" or (role == "side" and not self._latest["wrist"]["rgb"])
            ):
                rbuf = self._latest[role]
                if (
                    stamp_ns in rbuf["rgb"]
                    and stamp_ns in rbuf["depth"]
                    and rbuf["cinfo"] is not None
                    and stamp_ns != self._last_triggered_stamp_ns
                    and (rx_ns - self._last_tick_end_ns) >= self._min_trigger_gap_ns
                ):
                    self._last_triggered_stamp_ns = stamp_ns
                    trigger = True
        if trigger and self._pair_gc is not None:
            self._pair_gc.trigger()

    def _on_cinfo(self, role: str, msg: CameraInfo) -> None:
        with self._latest_lock:
            self._latest[role]["cinfo"] = msg

    def _on_joint_states(self, msg: JointState) -> None:
        self._has_joint_states = True
        s = _stamp_ns(msg.header.stamp) * 1e-9
        self.dwell_gate.push_joint_state(s if s > 0 else self._now_s(), np.asarray(msg.position, dtype=np.float64))
        pos = dict(zip(msg.name, msg.position))
        jnames = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
        if all(n in pos for n in jnames):
            self._latest_q6 = [float(pos[n]) for n in jnames]
            self._latest_drive = float(pos.get("drive_joint", 0.0))

    def _on_gyro(self, msg: Imu) -> None:
        s = _stamp_ns(msg.header.stamp) * 1e-9
        av = msg.angular_velocity
        self.dwell_gate.push_imu_gyro(s if s > 0 else self._now_s(), np.array([av.x, av.y, av.z], dtype=np.float64))

    def _lookup_mat(self, target: str, source: str, stamp=None, static: bool = False, timeout_s: float = 0.0) -> np.ndarray | None:
        now_s = self._now_s()
        if static:
            cached = self.tf_cache.get(self.cfg.calib_epoch, target, source, now_s=now_s,
                                       max_age_s=self.static_tf_refresh_s)
            if cached is not None:
                return cached
        try:
            q_time = Time() if (static or stamp is None) else Time.from_msg(stamp)
            tr = self.tf_buffer.lookup_transform(target, source, q_time, timeout=Duration(seconds=timeout_s)).transform
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rotation.from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w]).as_matrix()
            T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            if static:
                prev = self.tf_cache.previous(target, source)
                if prev is not None:
                    dt_mm, dr_deg = transform_delta(prev, T)
                    if dt_mm > 1.0 or dr_deg > 0.1:
                        self._on_calibration_change(source, dt_mm, dr_deg)
                self.tf_cache.put(self.cfg.calib_epoch, target, source, T, now_s=now_s)
            return T
        except Exception:
            return None

    def _on_calibration_change(self, frame: str, dt_mm: float, dr_deg: float) -> None:
        """V3.2: /tf_static changed under a running node: new calibration epoch, drop every track from the old one
        (their poses were computed in the old geometry). Consumers see the new calibration_epoch string."""
        self._calib_rev += 1
        self.cfg.calib_epoch = f"{self._calib_base}#r{self._calib_rev}"
        self.tracker.reset()
        self.calib_monitor.reset()
        self.get_logger().warning(
            f"calibration changed: {frame} moved {dt_mm:.1f} mm / {dr_deg:.2f} deg in /tf_static -> "
            f"calibration_epoch={self.cfg.calib_epoch}; all tracks dropped and re-detected"
        )

    def _lookup_tf_stamped(self, target: str, source: str, q_time: Time, timeout_s: float):
        """(4x4, header stamp ns) or (None, None). Never raises."""
        try:
            ts = self.tf_buffer.lookup_transform(target, source, q_time, timeout=Duration(seconds=timeout_s))
        except Exception:
            return None, None
        tr = ts.transform
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w]).as_matrix()
        T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
        return T, _stamp_ns(ts.header.stamp)

    def _lookup_robot_links(self, frame_id: str, now_s: float, frame_stamp_ns: int | None, *,
                            stationary: bool = False) -> dict:
        """Robot link poses at the camera exposure time.

        The arm is looked up at ``frame_stamp_ns`` (short wait for /tf to catch up). If that extrapolates, the
        latest TF is used only when its own stamp is within ``robot_tf_max_age_s`` of the frame. Otherwise no
        links are returned, so the V3 stage treats upper layers as unqualified rather than using a stale arm pose.
        """
        if stationary and self._cached_robot_links is not None and (now_s - self._cached_robot_links[0]) <= 0.5:
            return self._cached_robot_links[1]
        out: dict = {}
        q_time = Time(nanoseconds=int(frame_stamp_ns)) if frame_stamp_ns else Time()
        T6, st6 = self._lookup_tf_stamped(frame_id, "link6", q_time, 0.015 if frame_stamp_ns else 0.0)
        if T6 is None and frame_stamp_ns:
            T6, st6 = self._lookup_tf_stamped(frame_id, "link6", Time(), 0.0)
            if T6 is None or st6 is None or abs(st6 - int(frame_stamp_ns)) * 1e-9 > self.robot_tf_max_age_s:
                T6 = None
            else:
                q_time = Time(nanoseconds=int(st6))
        if T6 is None:
            if not stationary:
                self._cached_robot_links = None
            return out
        for link in ROBOT_LINKS:
            T, _ = (T6, st6) if link == "link6" else self._lookup_tf_stamped(frame_id, link, q_time, 0.0)
            if T is not None:
                q = Rotation.from_matrix(T[:3, :3]).as_quat().tolist()
                out[link] = (T[:3, 3].tolist(), q)
        if stationary and out:
            self._cached_robot_links = (now_s, out)
        elif not stationary:
            self._cached_robot_links = None
        return out

    def _shm_watch_loop(self) -> None:
        """Event-driven sub-ms watcher waking _tick via GuardCondition when wp3_cpp_ingest publishes new frames."""
        while not self._shm_stop.is_set():
            client = self._shm_client
            if client is not None and client.is_connected:
                gseq = client.global_frame_seq()
                if gseq != self._shm_last_global_seq:
                    self._shm_last_global_seq = gseq
                    now_ns = time.monotonic_ns()
                    if (now_ns - self._last_tick_end_ns) >= self._min_trigger_gap_ns and self._pair_gc is not None:
                        self._pair_gc.trigger()
            self._shm_stop.wait(0.0005)

    def _drain_shm_aux(self) -> None:
        """Drain newly arrived /joint_states and /gyro/sample entries from C++ SHM rings."""
        client = self._shm_client
        if client is None or not client.is_connected:
            return
        now_s = self._now_s()
        for js in client.drain_joint_states():
            self._has_joint_states = True
            s = js["stamp_ns"] * 1e-9
            self.dwell_gate.push_joint_state(s if s > 0 else now_s, np.asarray(js["position"], dtype=np.float64))
            pos = dict(zip(js["name"], js["position"]))
            jnames = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
            if all(n in pos for n in jnames):
                self._latest_q6 = [float(pos[n]) for n in jnames]
                self._latest_drive = float(pos.get("drive_joint", 0.0))
            if self._async is not None and len(self._async_joints) < 4096:
                self._async_joints.append((s if s > 0 else now_s, list(js["position"])))
        for g in client.drain_gyro_samples():
            s = g["stamp_ns"] * 1e-9
            self.dwell_gate.push_imu_gyro(
                s if s > 0 else now_s,
                np.array([g["wx"], g["wy"], g["wz"]], dtype=np.float64),
            )
            if self._async is not None and len(self._async_gyro) < 4096:
                self._async_gyro.append((s if s > 0 else now_s, [g["wx"], g["wy"], g["wz"]]))

    def _select_pair_shm(self, role: str, now_s: float, target_stamp_ns: int | None = None, *,
                         meta_only: bool = False) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        client = self._shm_client
        if client is None:
            return None, {"status": "shm_not_configured"}
        alive, shm_tel = client.check_health()
        if not alive:
            return None, {"status": "shm_producer_offline", "shm": shm_tel}
        cm_raw = client.read_camera_model(role)
        if cm_raw is None:
            return None, {"status": "waiting_camera_info"}
        meta = client.read_latest_pair_meta(
            role,
            max_skew_ms=self.cfg.thresholds.max_pair_skew_s * 1000.0,
            target_stamp_ns=target_stamp_ns,
            max_back_ns=self._cross_view_max_back_ns(),
        )
        if meta is None:
            return None, {"status": "waiting_streams"}
        if meta_only:
            return self._select_meta_shm(role, now_s, client, cm_raw, meta)
        rgb_d, dep_d = client.copy_pair_arrays(meta)
        if rgb_d is None or dep_d is None:
            return None, {"status": "shm_torn_retry_drop"}

        h_rgb = int(rgb_d["stamp_ns"])
        rx_rgb_ns = int(rgb_d["rx_ns"])
        rgb_np = rgb_d["array"]
        dep_np = dep_d["array"]
        health = self.watchdog.update(role, h_rgb, rx_rgb_ns * 1e-9, now_s, rgb_np.data)

        cam_profile = self.cfg.wrist if role == "wrist" else (self.cfg.third if role == "third" else self.cfg.side)
        cam = self.cam_cache.get(
            role,
            cm_raw.width,
            cm_raw.height,
            np.asarray(cm_raw.K, dtype=np.float64).reshape(-1),
            np.asarray(cm_raw.D, dtype=np.float64),
            cm_raw.frame_id or f"{role}_color_optical_frame",
            cam_profile.depth_scale_m,
        )
        use_static_tf = (role != "wrist") or (not self._has_joint_states and self.static_tf_refresh_s is not None)
        stamp_msg = None if use_static_tf else Time(nanoseconds=h_rgb).to_msg()
        T_tc = self._lookup_mat(
            self.cfg.frame_id,
            cam.frame_id,
            stamp_msg,
            static=use_static_tf,
            timeout_s=0.0 if use_static_tf else 0.002,
        )
        if role == "third" and T_tc is None:
            return None, {"status": "missing_table_tf", "tf_valid": False}
        if (rgb_np.shape[0], rgb_np.shape[1]) != (cam.height, cam.width) or (dep_np.shape[0], dep_np.shape[1]) != (rgb_np.shape[0], rgb_np.shape[1]):
            return None, {"status": "camera_info_shape_mismatch", "tf_valid": T_tc is not None}
        sel = {
            "role": role,
            "cam": cam,
            "rgb_np": rgb_np,
            "dep_np": dep_np,
            "T_tc": T_tc,
            "h_rgb": h_rgb,
            "rx_rgb_ns": rx_rgb_ns,
            "is_fresh": not health.stale,
            "is_frozen": health.frozen,
        }
        return sel, {
            "status": "frozen" if health.frozen else ("stale" if health.stale else "ok"),
            "stamp_ns": h_rgb,
            "age_ms": round((now_s - h_rgb * 1e-9) * 1000.0, 2),
            "rx_minus_hdr_ms": round((rx_rgb_ns - h_rgb) * 1e-6, 2),
            "tf_valid": T_tc is not None,
            "ingest": "cpp_shm",
        }

    # ----------------------------------------------------------------- 11 Dec: opt-in async overlapped tick
    def _start_async_tick(self, plane_max_offset_mm: float) -> None:
        why = None
        if not self._use_cpp_ingest:
            why = "needs use_cpp_ingest:=true (the worker reads the C++ ingest SHM itself)"
        elif self._mask_worker is not None or self._detector_worker is not None or self._boundary_worker is not None:
            why = "needs advisory_mode off (mask/detector/boundary workers want pixels in the node)"
        elif self._env_stitcher is not None and self._stitch_hz <= 0.0:
            why = "in-node stitcher must be off or decoupled (WP3_STITCH_HZ>0)"
        if why:
            self.get_logger().warning(f"WP3_ASYNC_TICK=1 ignored: {why}; serial tick kept")
            return
        try:
            timeout_s = float(os.environ.get("WP3_ASYNC_TIMEOUT_S", "1.0"))
        except ValueError:
            timeout_s = 1.0
        try:
            self._async_max_age_s = float(os.environ.get("WP3_ASYNC_MAX_RESULT_AGE_S", "") or self.cfg.thresholds.max_age_s)
        except ValueError:
            self._async_max_age_s = float(self.cfg.thresholds.max_age_s)
        self._async_gc = self.create_guard_condition(self._tick, callback_group=self._tick_cb_group)
        gc_ = self._async_gc
        self._async = AsyncTickWorker(
            shm_name=self._shm_client.shm_name, cfg=self.cfg, policy=self.policy,
            calibration_check=self.calibration_check, plane_max_offset_mm=plane_max_offset_mm,
            defer_calib=os.environ.get("WP3_ASYNC_DEFER_CALIB", "1") != "0", timeout_s=timeout_s,
            on_result=lambda: gc_.trigger(), log=self.get_logger().info,
        )
        if self.pub_overlay_flag:
            self.get_logger().warning("WP3_ASYNC_TICK=1: /wp3_live/overlay is not rendered (no pixels in the node); "
                                      "use publish_overlay:=false")
        self.get_logger().info(
            f"WP3_ASYNC_TICK=1: overlapped tick worker starting (spawned child, SHM {self._shm_client.shm_name} "
            f"read-only, timeout {timeout_s:.2f}s, max result age {self._async_max_age_s:.3f}s); "
            "serial ticks until it is ready and after any failure")

    def _select_meta_shm(self, role, now_s, client, cm_raw, meta):
        """Async path: same selection/health as _select_pair_shm, but metadata only (no pixel copy)."""
        sig = client.read_pair_signature(meta)
        if sig is None:
            return None, {"status": "shm_torn_retry_drop"}
        h_rgb = int(meta["h_rgb"])
        rx_rgb_ns = int(meta["rx_rgb_ns"])
        health = self.watchdog.update(role, h_rgb, rx_rgb_ns * 1e-9, now_s, sig["rgb_sample"])
        cam_profile = self.cfg.wrist if role == "wrist" else (self.cfg.third if role == "third" else self.cfg.side)
        cam_args = (cm_raw.width, cm_raw.height, np.asarray(cm_raw.K, dtype=np.float64).reshape(-1),
                    np.asarray(cm_raw.D, dtype=np.float64), cm_raw.frame_id or f"{role}_color_optical_frame",
                    cam_profile.depth_scale_m)
        frame_id = cam_args[4]
        use_static_tf = (role != "wrist") or (not self._has_joint_states and self.static_tf_refresh_s is not None)
        stamp_msg = None if use_static_tf else Time(nanoseconds=h_rgb).to_msg()
        T_tc = self._lookup_mat(self.cfg.frame_id, frame_id, stamp_msg, static=use_static_tf,
                                timeout_s=0.0 if use_static_tf else 0.002)
        if role == "third" and T_tc is None:
            return None, {"status": "missing_table_tf", "tf_valid": False}
        if sig["rgb_hw"] != (cm_raw.height, cm_raw.width) or sig["depth_hw"] != sig["rgb_hw"]:
            return None, {"status": "camera_info_shape_mismatch", "tf_valid": T_tc is not None}
        sel = {"role": role, "meta": meta, "cam_args": cam_args, "T_tc": T_tc, "h_rgb": h_rgb,
               "rx_rgb_ns": rx_rgb_ns, "h_dep": int(meta["h_dep"]), "rx_dep_ns": int(meta["rx_dep_ns"]),
               "is_fresh": not health.stale, "is_frozen": health.frozen}
        return sel, {
            "status": "frozen" if health.frozen else ("stale" if health.stale else "ok"),
            "stamp_ns": h_rgb,
            "age_ms": round((now_s - h_rgb * 1e-9) * 1000.0, 2),
            "rx_minus_hdr_ms": round((rx_rgb_ns - h_rgb) * 1e-6, 2),
            "tf_valid": T_tc is not None,
            "ingest": "cpp_shm_async",
        }

    def _async_submit(self) -> None:
        """Select the next epoch's frames (metadata), look up TF and hand it to the worker. Never waits."""
        now_ns = self.get_clock().now().nanoseconds
        now_s = now_ns * 1e-9
        wrist_sel, wrist_h = self._select_pair_shm("wrist", now_s, meta_only=True)
        pair_target_ns = (
            int(wrist_sel["h_rgb"])
            if wrist_sel is not None and wrist_sel.get("is_fresh") and not wrist_sel.get("is_frozen")
            else None
        )
        side_sel, side_h = self._select_pair_shm("side", now_s, pair_target_ns, meta_only=True)
        third_sel = None
        cam_health = {"wrist": wrist_h, "side": side_h}
        sels = [wrist_sel, side_sel]
        if self.third_ns:
            third_sel, third_h = self._select_pair_shm("third", now_s, pair_target_ns, meta_only=True)
            cam_health["third"] = third_h
            sels.append(third_sel)
        pair_sig = tuple(sel["h_rgb"] if sel is not None else -1 for sel in sels)
        health_sig = tuple(str(health.get("status", "")) for health in cam_health.values())
        if (
            any(stamp >= 0 for stamp in pair_sig)
            and pair_sig == self._last_processed_pair
            and health_sig == self._last_health_sig
            and (now_s - self._last_pub_wall_s) < 0.25
        ):
            return
        self._last_processed_pair = pair_sig
        self._last_health_sig = health_sig
        self._last_pub_wall_s = now_s
        self._epoch_id += 1
        with self._stitch_state_lock:
            self._last_sels = {}      # no pixels in the node in async mode
        frame_sel = wrist_sel if wrist_sel is not None else side_sel
        frame_stamp_ns = int(frame_sel["h_rgb"]) if frame_sel is not None else None
        robot_links = (
            self._lookup_robot_links(self.cfg.frame_id, now_s, frame_stamp_ns,
                                     stationary=self._async_last_stationary)   # dwell of the previous epoch
            if self.cfg.enable_robot_self_filter else None
        )
        views = {}
        for role, sel in (("wrist", wrist_sel), ("side", side_sel), ("third", third_sel)):
            views[role] = None if sel is None else {
                "meta": sel["meta"], "cam": sel["cam_args"], "T_tc": sel["T_tc"],
                "is_fresh": sel["is_fresh"], "is_frozen": sel["is_frozen"]}
        req = {
            "req_id": self._epoch_id, "epoch_id": self._epoch_id, "calib_epoch": self.cfg.calib_epoch,
            "now_s": now_s, "generation": self._shm_client.producer_generation, "views": views,
            "health_roles": list(cam_health.keys()), "robot_links": robot_links,
            "joints": self._async_joints, "gyro": self._async_gyro,
            "stamps": {r: (s["h_rgb"] if s is not None else -1) for r, s in zip(("wrist", "side", "third"), sels + [None] * (3 - len(sels)))},
        }
        self._async_joints, self._async_gyro = [], []
        self._async_ctx = {"req_id": self._epoch_id, "now_ns": now_ns, "cam_health": cam_health, "sels": sels,
                           "calib_epoch": self.cfg.calib_epoch,
                           "frame_stamp_ns": max((int(s["h_rgb"]) for s in sels if s is not None), default=None)}
        if not self._async.submit(req):
            self._async_ctx = None

    def _async_tick_impl(self) -> bool:
        """One overlapped tick. Returns False to run the serial tick instead (worker not ready / failed)."""
        w = self._async
        reason = w.check()
        if reason is not None:
            self.get_logger().error(f"[async tick] worker failed ({reason}); falling back to in-process ticks")
            self._async_stats["fallback"] = reason
            w.stop()
            self._async = None
            self._async_ctx = None
            self._async_joints, self._async_gyro = [], []
            self._last_processed_pair = ()       # force a fresh serial epoch
            return False
        if not w.ready:
            return False
        _tp = [("start", _time.perf_counter_ns())]
        _gc_before = getattr(self, "_gc_pause_ns", 0)
        self._drain_shm_aux()
        _tp.append(("drain_aux", _time.perf_counter_ns()))
        res = w.take_result()
        if res is None and not w.busy:
            res = w.take_result()          # landed between the two checks (slot + in_flight change under one lock)
        ctx = self._async_ctx if res is not None else None
        if res is not None:
            self._async_ctx = None
        _tp.append(("take_result", _time.perf_counter_ns()))
        if not w.busy:
            self._async_submit()           # N+1 starts in the child before we publish N
        _tp.append(("select_submit", _time.perf_counter_ns()))
        if res is None or ctx is None or ctx["req_id"] != res["req_id"]:
            self._last_tick_end_ns = self.get_clock().now().nanoseconds
            return True
        self._async_last_stationary = bool(res.get("dwell_stationary"))
        drop = async_result_drop_reason(res, ctx, self.cfg.calib_epoch, self.get_clock().now().nanoseconds * 1e-9,
                                        self._async_max_age_s)
        if drop is not None:
            self._async_stats["dropped_epoch" if drop == "calibration_epoch" else "dropped_age"] += 1
            return True
        cam_health = ctx["cam_health"]
        for role, st in res["view_status"].items():
            if role in cam_health:
                cam_health[role]["status"] = st
        for role, diag in res["calib_diag"].items():
            if role in cam_health:
                cam_health[role]["calibration"] = diag
        self._async_stats["published"] += 1
        self._tick_profile_extra = {"async": True, "child_ms": res.get("timings_ms"), "rtt_ms": res.get("rtt_ms"),
                                    "async_stats": dict(self._async_stats, **w.stats)}
        self._finish_tick(
            epoch=res["epoch"], calib_rejected=res["calib_rejected"], wrist_vi=None, side_vi=None, third_vi=None,
            side_fresh_ok=res["side_fresh_ok"], cam_health=cam_health, ext_masks=None, now_ns=ctx["now_ns"],
            epoch_id=res["epoch_id"], sels=ctx["sels"], _tp=_tp, _gc_before=_gc_before, images_ok=False,
        )
        return True

    def _cross_view_max_back_ns(self) -> int:
        # Cross-view pairing may pick an older complete pair only within the cross-view skew budget.
        return int(self.cfg.thresholds.max_cross_view_skew_s * 1e9)

    def _select_pair(self, role: str, now_s: float, target_stamp_ns: int | None = None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Select one complete RGB+depth pair for ``role``.

        ``target_stamp_ns`` (the primary wrist exposure) enables cross-view pairing: the buffered pair
        nearest that stamp is used instead of blindly the newest, so free-running cameras whose newest
        frame is one period ahead of the wrist are not rejected as ``cross_view_skew``. The watchdog
        still judges freshness of the selected frame and the skew limit is unchanged.
        """
        if self._use_cpp_ingest:
            return self._select_pair_shm(role, now_s, target_stamp_ns)
        if self._use_cpp_ingest:
            sel_new, _ = self._select_pair_shm(role, self._now_s())
            return sel_new if sel_new is not None else base
        with self._latest_lock:
            buf = self._latest[role]
            rgb, depth, cinfo = buf["rgb"], buf["depth"], buf["cinfo"]
            if not rgb or not depth or cinfo is None:
                return None, {"status": "missing_stream", "has_rgb": bool(rgb), "has_depth": bool(depth), "has_info": cinfo is not None}
            common = rgb.keys() & depth.keys()
            latest_rgb = max(rgb)
            latest_depth = max(depth)
            latest_common = max(common, default=None)
            max_skew_ns = self.cfg.thresholds.max_pair_skew_s * 1e9
            if latest_common is not None and min(latest_rgb, latest_depth) - latest_common <= max_skew_ns:
                h_rgb = h_dep = latest_common
                if target_stamp_ns is not None:
                    h_rgb = h_dep = select_nearest_stamp(common, target_stamp_ns, self._cross_view_max_back_ns())
            else:
                # Preserve tolerance for inputs whose RGB and depth stamps differ.
                h_rgb, h_dep = min(
                    ((r, d) for r in rgb for d in depth),
                    key=lambda p: (abs(p[0] - p[1]) > max_skew_ns, -min(p), abs(p[0] - p[1])),
                )
            rgb_pair, dep_pair = rgb[h_rgb], depth[h_dep]

        rx_rgb_ns, msg_rgb = rgb_pair
        _, msg_dep = dep_pair
        skew_s = abs(h_rgb - h_dep) * 1e-9
        health = self.watchdog.update(role, h_rgb, rx_rgb_ns * 1e-9, now_s, memoryview(msg_rgb.data))
        if skew_s > self.cfg.thresholds.max_pair_skew_s:
            return None, {"status": "rgb_depth_skew", "skew_s": round(skew_s, 4)}

        cam_profile = self.cfg.wrist if role == "wrist" else (self.cfg.third if role == "third" else self.cfg.side)
        cam = self.cam_cache.get(
            role,
            cinfo.width,
            cinfo.height,
            np.asarray(cinfo.k, dtype=np.float64),
            np.asarray(cinfo.d, dtype=np.float64),
            cinfo.header.frame_id or f"{role}_color_optical_frame",
            cam_profile.depth_scale_m,
        )
        # Dynamic TF lookup for wrist when /joint_states is active; when parked without FK, monitor /tf_static
        use_static_tf = (role != "wrist") or (not self._has_joint_states and self.static_tf_refresh_s is not None)
        T_tc = self._lookup_mat(
            self.cfg.frame_id,
            cam.frame_id,
            None if use_static_tf else msg_rgb.header.stamp,
            static=use_static_tf,
            timeout_s=0.0 if use_static_tf else 0.005,
        )
        if role == "third" and T_tc is None:
            return None, {"status": "missing_table_tf", "tf_valid": False}
        if (msg_rgb.height, msg_rgb.width) != (cam.height, cam.width) or (msg_dep.height, msg_dep.width) != (msg_rgb.height, msg_rgb.width):
            # Wrong profile or unaligned depth would silently mis-project every pixel: refuse the view.
            return None, {"status": "camera_info_shape_mismatch", "tf_valid": T_tc is not None}
        sel = {
            "role": role,
            "cam": cam,
            "msg_rgb": msg_rgb,
            "msg_dep": msg_dep,
            "T_tc": T_tc,
            "h_rgb": h_rgb,
            "rx_rgb_ns": rx_rgb_ns,
            "is_fresh": not health.stale,
            "is_frozen": health.frozen,
        }
        return sel, {
            "status": "frozen" if health.frozen else ("stale" if health.stale else "ok"),
            "stamp_ns": h_rgb,
            "age_ms": round((now_s - h_rgb * 1e-9) * 1000.0, 2),
            "rx_minus_hdr_ms": round((rx_rgb_ns - h_rgb) * 1e-6, 2),
            "tf_valid": T_tc is not None,
        }

    def _fresh_sel(self, role: str) -> dict[str, Any] | None:
        """Newest complete RGB+depth pair reusing tick's checked selection (no watchdog side-effects)."""
        with self._stitch_state_lock:
            base = self._last_sels.get(role)
        if base is None:
            return None
        with self._latest_lock:
            buf = self._latest[role]
            common = buf["rgb"].keys() & buf["depth"].keys()
            if not common:
                return base
            h = max(common)
            if h <= base["h_rgb"]:
                return base
            (rx_ns, msg_rgb), (_, msg_dep) = buf["rgb"][h], buf["depth"][h]
        if (msg_rgb.height, msg_rgb.width) != (base["cam"].height, base["cam"].width) or \
                (msg_dep.height, msg_dep.width) != (msg_rgb.height, msg_rgb.width):
            return base
        T_tc = base["T_tc"]
        if role == "wrist" and self._has_joint_states:
            T_tc = self._lookup_mat(self.cfg.frame_id, base["cam"].frame_id, msg_rgb.header.stamp, static=False,
                                    timeout_s=0.005)
            if T_tc is None:
                return base
        return dict(base, msg_rgb=msg_rgb, msg_dep=msg_dep, h_rgb=h, rx_rgb_ns=rx_ns, T_tc=T_tc)

    def _stitch_tick(self) -> None:
        worker = self._env_stitcher
        if worker is None:
            return
        try:
            views = {key: self._decode_view(self._fresh_sel(role))
                     for role, key in (("wrist", "wrist"), ("side", "tripod"), ("third", "third"))}
            if all(v is None for v in views.values()):
                return
            T_tw = self._lookup_mat(self.cfg.frame_id, "world", static=True)
            self._stitch_seq += 1
            worker.submit(
                views, seq=self._stitch_seq,
                stamp_ns=max(int(v.stamp_ns) for v in views.values() if v is not None),
                calib_epoch=epoch_tag(self.cfg.calib_epoch),
                q6=self._latest_q6, drive_joint=self._latest_drive, T_frame_world=T_tw,
                frame_id=self.cfg.frame_id, mode=self._stitcher_mode,
            )
            done = worker.poll()
            if done is None:
                return
            stitched, pkt, seq, st_ns = done
            msg_pc = UInt8MultiArray()
            msg_pc.data = array.array("B", pkt)
            self.pub_stitched.publish(msg_pc)
            self._last_gpu_telemetry.update({
                "advisory_mode": self._advisory_mode,
                "stitcher_ms": stitched.latency_ms,
                "stitcher_backend": stitched.backend,
                "stitched_points": int(len(stitched.pts_xyz)),
                "masked_robot_points": int(stitched.masked_robot_points),
                "stitch_seq": seq, "stitch_dropped": worker.dropped,
                "stitch_frame_age_ms": round((self.get_clock().now().nanoseconds - st_ns) / 1e6, 1),
                "stitch_hz_target": self._stitch_hz,
                "stitch_worker": getattr(worker, "mode", "thread"),
                "stitch_ipc_ms": getattr(worker, "ipc_ms", 0.0),
                "per_view_points": stitched.per_view_counts,
                "calibration_epoch_tag": epoch_tag(self.cfg.calib_epoch),
                "gpu": {k: v for k, v in self._gpu_report.items() if k != "probe"},
            })
            with self._stitch_state_lock:
                self._stitch_new = stitched
        except Exception as e:  # noqa: BLE001
            now = time.monotonic()
            if now - self._stitch_err_t > 5.0:
                self._stitch_err_t = now
                self.get_logger().error(f"stitch tick failed: {e!r}")

    def _decode_view(self, sel: dict[str, Any] | None) -> ViewInput | None:
        if sel is None:
            return None
        if "rgb_np" in sel and "dep_np" in sel:
            role = sel["role"]
            return ViewInput(
                role="tripod" if role == "side" else role,
                cam=sel["cam"],
                rgb_img=sel["rgb_np"],
                depth_raw=sel["dep_np"],
                T_table_cam=sel["T_tc"],
                stamp_ns=sel["h_rgb"],
                rx_ns=sel["rx_rgb_ns"],
                is_fresh=sel["is_fresh"],
                is_frozen=sel["is_frozen"],
                pose_frame_mode="table",
            )
        msg_rgb, msg_dep = sel["msg_rgb"], sel["msg_dep"]
        if msg_rgb.encoding == "rgb8" and msg_rgb.step == msg_rgb.width * 3:
            rgb_np = np.frombuffer(msg_rgb.data, dtype=np.uint8).reshape(msg_rgb.height, msg_rgb.width, 3).copy()
        else:
            rgb_np = np.ascontiguousarray(self.bridge.imgmsg_to_cv2(msg_rgb, desired_encoding="rgb8"), dtype=np.uint8)
        if msg_dep.encoding == "16UC1" and msg_dep.step == msg_dep.width * 2:
            dep_np = np.frombuffer(msg_dep.data, dtype=np.uint16).reshape(msg_dep.height, msg_dep.width).copy()
        else:
            dep_np = np.ascontiguousarray(self.bridge.imgmsg_to_cv2(msg_dep, desired_encoding="passthrough"))
        role = sel["role"]
        return ViewInput(
            role="tripod" if role == "side" else role,
            cam=sel["cam"],
            rgb_img=rgb_np,
            depth_raw=dep_np,
            T_table_cam=sel["T_tc"],
            stamp_ns=sel["h_rgb"],
            rx_ns=sel["rx_rgb_ns"],
            is_fresh=sel["is_fresh"],
            is_frozen=sel["is_frozen"],
            # V3.1: never fall back to a camera-local plane frame live. Without T_table_cam the epoch reports
            # status "uncalibrated" and publishes no poses under frame_id "jenga_table".
            pose_frame_mode="table",
        )

    def _build_view(self, role: str, now_s: float) -> tuple[ViewInput | None, dict[str, Any]]:
        sel, health = self._select_pair(role, now_s)
        return self._decode_view(sel), health

    def _tick(self) -> None:
        if not self._tick_lock.acquire(blocking=False):
            return
        _t_enter = _time.perf_counter_ns()
        try:
            self._tick_impl()
        finally:
            self._tick_lock.release()
            pend, self._tick_profile_pending = self._tick_profile_pending, None
            if pend is not None:
                try:
                    epoch_id, now_ns, tp, gc_before, sels = pend[:5]
                    extra = pend[5] if len(pend) > 5 else None
                    t_end = _time.perf_counter_ns()
                    stages = {tp[i][0]: round((tp[i][1] - tp[i - 1][1]) / 1e6, 3) for i in range(1, len(tp))}
                    stages["overlay_and_rest"] = round((t_end - tp[-1][1]) / 1e6, 3)
                    period = None if self._last_tick_start_ns is None else round((_t_enter - self._last_tick_start_ns) / 1e6, 3)
                    self._last_tick_start_ns = _t_enter
                    frames = {}
                    for role, sel in zip(("wrist", "side", "third"), sels):
                        if sel is not None:
                            frames[role] = {"h_rgb": int(sel.get("h_rgb", 0) or 0), "rx_rgb_ns": int(sel.get("rx_rgb_ns", 0) or 0),
                                            "h_dep": int(sel.get("h_dep", 0) or 0), "rx_dep_ns": int(sel.get("rx_dep_ns", 0) or 0)}
                    self.pub_tick_profile.publish(String(data=json.dumps({
                        "epoch_id": epoch_id, "tick_start_ros_ns": now_ns, "tick_total_ms": round((t_end - tp[0][1]) / 1e6, 3),
                        "tick_period_ms": period, "stages_ms": stages,
                        "gc_pause_ms": round((self._gc_pause_ns - gc_before) / 1e6, 3), "frames": frames,
                        **(extra or {}),
                    })))
                except Exception as exc:  # noqa: BLE001  profiling must never break the tick
                    self.get_logger().warn(f"tick profile failed: {exc}", throttle_duration_sec=10.0)
            else:
                self._last_tick_start_ns = _t_enter

    def _tick_impl(self) -> None:
        if self._async is not None and self._async_tick_impl():
            return
        _tp = [("start", _time.perf_counter_ns())]
        _gc_before = getattr(self, "_gc_pause_ns", 0)
        if self._use_cpp_ingest:
            self._drain_shm_aux()
        _tp.append(("drain_aux", _time.perf_counter_ns()))
        now_ns = self.get_clock().now().nanoseconds
        now_s = now_ns * 1e-9
        wrist_sel, wrist_h = self._select_pair("wrist", now_s)
        # Pair the fixed cameras to the wrist exposure (nearest buffered stamp) only while the wrist is usable;
        # otherwise keep newest-frame selection so the side_only fallback is never pulled back in time.
        pair_target_ns = (
            int(wrist_sel["h_rgb"])
            if wrist_sel is not None and wrist_sel.get("is_fresh") and not wrist_sel.get("is_frozen")
            else None
        )
        side_sel, side_h = self._select_pair("side", now_s, pair_target_ns)

        third_sel = None
        cam_health = {"wrist": wrist_h, "side": side_h}
        sels = [wrist_sel, side_sel]
        if self.third_ns:
            third_sel, third_h = self._select_pair("third", now_s, pair_target_ns)
            cam_health["third"] = third_h
            sels.append(third_sel)
        pair_sig = tuple(sel["h_rgb"] if sel is not None else -1 for sel in sels)
        health_sig = tuple(str(health.get("status", "")) for health in cam_health.values())
        if (
            any(stamp >= 0 for stamp in pair_sig)
            and pair_sig == self._last_processed_pair
            and health_sig == self._last_health_sig
            and (now_s - self._last_pub_wall_s) < 0.25
        ):
            # Skip redundant compute only while frame stamps AND health state remain unchanged (< 0.25 s heartbeat)
            return
        _tp.append(("select_pairs", _time.perf_counter_ns()))
        self._last_processed_pair = pair_sig
        self._last_health_sig = health_sig
        self._last_pub_wall_s = now_s
        self._epoch_id += 1
        wrist_vi = self._decode_view(wrist_sel)
        side_vi = self._decode_view(side_sel)
        third_vi = self._decode_view(third_sel)
        _tp.append(("decode_views", _time.perf_counter_ns()))
        with self._stitch_state_lock:
            self._last_sels = {"wrist": wrist_sel, "side": side_sel, "third": third_sel}

        dwell = None
        if wrist_vi is not None:
            _cpp_mod = get_cpp_core()
            if _cpp_mod is not None and wrist_vi.rgb_img.ndim == 3:
                _h, _w = wrist_vi.rgb_img.shape[:2]
                gray_w = _cpp_mod.rgb_roi_to_gray_cpp(wrist_vi.rgb_img, 0, 0, _w, _h, 2 if _w >= 960 else 1)
            else:
                gray_w = cv2.cvtColor(wrist_vi.rgb_img, cv2.COLOR_RGB2GRAY)
            dwell = self.dwell_gate.evaluate(wrist_vi.stamp_ns * 1e-9, gray_w)

        _tp.append(("dwell", _time.perf_counter_ns()))
        ext_masks = None
        if self._mask_worker is not None:
            m_res = self._mask_worker.poll_matching(self._epoch_id, self.cfg.calib_epoch, "global")
            if m_res is not None:
                ext_masks = m_res.masks_u8

        frame_stamp_ns = wrist_vi.stamp_ns if wrist_vi is not None else (side_vi.stamp_ns if side_vi is not None else None)
        robot_links = (
            self._lookup_robot_links(
                self.cfg.frame_id,
                now_s,
                frame_stamp_ns,
                stationary=bool(dwell is not None and dwell.stationary),
            )
            if self.cfg.enable_robot_self_filter
            else None
        )
        _tp.append(("robot_links_tf", _time.perf_counter_ns()))
        # V3.2 (fault #10): a camera whose depth image disagrees with its calibration is not fused.
        calib_rejected: list[str] = []
        if self.calibration_check:
            views = {"wrist": wrist_vi, "side": side_vi, "third": third_vi}
            ref = (0.5 * (self.cfg.roi_xyz_min[0] + self.cfg.roi_xyz_max[0]),
                   0.5 * (self.cfg.roi_xyz_min[1] + self.cfg.roi_xyz_max[1]), 0.0)   # workspace centre on the table
            for role, vi in views.items():
                if vi is None or role not in cam_health:
                    continue
                st = self.calib_monitor.observe(role, now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m,
                                                vi.T_table_cam, ref_xyz_table=ref)
                cam_health[role]["calibration"] = self.calib_monitor.diagnostics(role)
                if st == "mismatch":
                    calib_rejected.append(role)
            wrist_vi = None if "wrist" in calib_rejected else wrist_vi
            side_vi = None if "side" in calib_rejected else side_vi
            third_vi = None if "third" in calib_rejected else third_vi
        _tp.append(("calib_check", _time.perf_counter_ns()))
        epoch = run_perception_epoch(
            wrist=wrist_vi,
            side=side_vi,
            config=self.cfg,
            policy=self.policy,
            dwell=dwell,
            robot_links=robot_links,
            epoch_id=self._epoch_id,
            external_masks=ext_masks,
            temporal_cache=self.temporal_cache,
            third=third_vi,
        )
        _tp.append(("policy", _time.perf_counter_ns()))
        side_fresh_ok = side_vi is not None and side_vi.is_fresh and not side_vi.is_frozen and side_vi.T_table_cam is not None
        self._finish_tick(
            epoch=epoch, calib_rejected=calib_rejected, wrist_vi=wrist_vi, side_vi=side_vi, third_vi=third_vi,
            side_fresh_ok=side_fresh_ok, cam_health=cam_health, ext_masks=ext_masks, now_ns=now_ns,
            epoch_id=self._epoch_id, sels=sels, _tp=_tp, _gc_before=_gc_before, images_ok=True,
        )

    def _finish_tick(self, *, epoch, calib_rejected, wrist_vi, side_vi, third_vi, side_fresh_ok, cam_health,
                     ext_masks, now_ns, epoch_id, sels, _tp, _gc_before, images_ok: bool) -> None:
        """Tracker + advisory + publish for one computed epoch (serial tick, or an async worker result)."""
        now_s = now_ns * 1e-9
        if calib_rejected:
            epoch.evidence_log["calibration_rejected"] = list(calib_rejected)
            if epoch.status == "no_valid_stream":
                epoch.status = "calibration_mismatch"      # never "ok": the bridge keeps obstacles, WP5 no targets
        if self._mask_worker is not None and wrist_vi is not None and epoch.ambiguous_clusters:
            bbox = tuple(epoch.evidence_log.get("bbox_2d", (0, 0, wrist_vi.cam.width, wrist_vi.cam.height)))
            if len(bbox) == 4 and (bbox[2] - bbox[0]) >= 16 and (bbox[3] - bbox[1]) >= 16:
                self._mask_worker.submit(epoch_id, wrist_vi.stamp_ns, self.cfg.calib_epoch, "global", wrist_vi.rgb_img, bbox)

        tracks = self.tracker.update(
            epoch.poses,
            epoch.pose_sources,
            epoch.stamp_ns,
            now_s,
            side_fresh_global=side_fresh_ok,
            pose_side_visible=epoch.pose_side_visible,
            free_space=epoch.free_space,
        )

        _tp.append(("mask_submit_tracker", _time.perf_counter_ns()))
        if self.third_ns:
            cam_health["third"]["cut_status"] = epoch.evidence_log.get("third_cut_status", "unavailable")
            cam_health["third"]["cut_verdicts"] = epoch.evidence_log.get("third_cut_verdicts", {})

        # V4 optional GPU 3-camera stitcher + dual lightweight models (advisory/visual, never blocks 15 Hz)
        stitched = None
        if self._env_stitcher is not None and self._stitch_hz > 0.0:
            with self._stitch_state_lock:
                new_st, self._stitch_new = self._stitch_new, None
            if new_st is not None:
                stitched = new_st
        elif self._env_stitcher is not None and (wrist_vi is not None or side_vi is not None or third_vi is not None):
            T_tw = self._lookup_mat(self.cfg.frame_id, "world", static=True)
            self._stitch_seq += 1
            # hand the latest views to the background stitcher; never wait for it inside the 15 Hz tick
            self._env_stitcher.submit(
                {"wrist": wrist_vi, "tripod": side_vi, "third": third_vi},
                seq=self._stitch_seq, stamp_ns=int(getattr(epoch, "stamp_ns", 0) or self.get_clock().now().nanoseconds),
                calib_epoch=epoch_tag(self.cfg.calib_epoch),
                q6=self._latest_q6, drive_joint=self._latest_drive, T_frame_world=T_tw,
                frame_id=self.cfg.frame_id, mode=self._stitcher_mode,
            )
            done = self._env_stitcher.poll()
            if done is not None:
                stitched, pkt, seq, st_ns = done
                msg_pc = UInt8MultiArray()
                msg_pc.data = array.array("B", pkt)
                self.pub_stitched.publish(msg_pc)
                self._last_gpu_telemetry.update({
                    "stitcher_ms": stitched.latency_ms,
                    "stitcher_backend": stitched.backend,
                    "stitched_points": int(len(stitched.pts_xyz)),
                    "masked_robot_points": int(stitched.masked_robot_points),
                    "stitch_seq": seq, "advisory_mode": self._advisory_mode, "stitch_dropped": self._env_stitcher.dropped, "stitch_worker": getattr(self._env_stitcher, "mode", "thread"), "stitch_ipc_ms": getattr(self._env_stitcher, "ipc_ms", 0.0),
                    "stitch_frame_age_ms": round((self.get_clock().now().nanoseconds - st_ns) / 1e6, 1),
                    "per_view_points": stitched.per_view_counts,
                    "calibration_epoch_tag": epoch_tag(self.cfg.calib_epoch),
                    "gpu": {k: v for k, v in self._gpu_report.items() if k != "probe"},
                })
        if stitched is not None:
            if self._detector_worker is not None:
                self._detector_worker.submit(
                    epoch_id, self.cfg.calib_epoch, stitched.pts_xyz, stitched.rgb_u8,
                    {"wrist": wrist_vi, "tripod": side_vi, "third": third_vi}, tuple(tracks),
                )
                det_res = self._detector_worker.poll(self.cfg.calib_epoch)
                if det_res is not None:
                    self._last_gpu_telemetry["detector_ms"] = det_res.get("latency_ms", 0.0)
                    self._last_gpu_telemetry["detector_backend"] = det_res.get("backend", "none")
                    self._last_gpu_telemetry["semantic"] = det_res.get("learned", {})
                    self._last_gpu_telemetry["workspace_intrusion"] = det_res.get("workspace_intrusion", {"human_hand": False})
                    self.pub_gpu_dets.publish(String(data=json.dumps(det_res)))
                    gdets = det_res.get("detections", [])
                else:
                    gdets = []
            else:
                gdets = []
            if self._boundary_worker is not None:
                self._boundary_worker.submit(
                    epoch_id, self.cfg.calib_epoch, stitched.pts_xyz,
                    tuple(tracks), gdets, tuple(epoch.ambiguous_clusters), ext_masks or [],
                )
                bnd_res = self._boundary_worker.poll(self.cfg.calib_epoch)
                if bnd_res is not None:
                    self._last_gpu_telemetry["boundary_ms"] = bnd_res.get("latency_ms", 0.0)
                    self._last_gpu_telemetry["boundary_backend"] = bnd_res.get("backend", "none")
                    self.pub_boundaries.publish(String(data=json.dumps(bnd_res)))

        _tp.append(("stitch_advisory", _time.perf_counter_ns()))
        # V3.1: stamp publication after compute, so publish - observation shows the real processing delay
        # (tick start is kept separately as tick_start_ns in the health message).
        publish_ns = self.get_clock().now().nanoseconds
        payload = build_atomic_scene_payload(
            epoch,
            tracks,
            self.cfg,
            epoch_id=epoch_id,
            publish_stamp_ns=publish_ns,
            code_hash=self.code_hash,
            camera_health=cam_health,
        )
        self.pub_scene.publish(String(data=json.dumps(payload)))
        self.pub_health.publish(String(data=json.dumps({
            "epoch_id": epoch_id,
            "tick_start_ns": now_ns,
            "publish_stamp_ns": publish_ns,
            "calibration_epoch": self.cfg.calib_epoch,
            "status": epoch.status,
            "dwell_reason": epoch.dwell.reason if epoch.dwell else None,
            "fallback_mode": epoch.fallback_mode,
            "camera_health": cam_health,
            "cross_view_disagreement": (epoch.evidence_log or {}).get("cross_view_disagreement"),
            "stage_timings_ms": epoch.stage_timings_ms,
            "gpu_telemetry": self._last_gpu_telemetry,
            "tier_c": {
                "cpp_core": cpp_core_status(),
                "cpp_ingest": (self._shm_client.check_health()[1] if self._shm_client is not None else {"connected": False, "enabled": False}),
            },
        })))

        _tp.append(("json_scene_health_publish", _time.perf_counter_ns()))
        header = Header(frame_id=self.cfg.frame_id, stamp=self.get_clock().now().to_msg())
        self._publish_detections(header, tracks)
        _tp.append(("detections_publish", _time.perf_counter_ns()))
        self._publish_markers(header, tracks, epoch)
        _tp.append(("markers_publish", _time.perf_counter_ns()))
        self._tick_profile_pending = (epoch_id, now_ns, _tp, _gc_before, sels, self._tick_profile_extra)
        self._tick_profile_extra = None

        if self.pub_overlay_flag and images_ok:
            need_save = self._io_writer is not None and self.save_dir is not None and (epoch_id % 15 == 1 or epoch_id <= 3)
            need_pub = self.pub_overlay.get_subscription_count() > 0
            ov_args = (
                wrist_vi.rgb_img if wrist_vi else None,
                side_vi.rgb_img if side_vi else None,
                epoch,
                tracks,
                self.cfg.block,
            )
            ov_third = third_vi.rgb_img if third_vi else None
            ov_path = self.save_dir / "overlays" / f"overlay_{epoch_id:05d}.png" if need_save else None
            if need_pub:
                bgr = render_overlay(*ov_args, third_rgb=ov_third)
                self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(bgr, encoding="bgr8", header=header))
                if need_save:
                    self._io_writer.write_png(ov_path, bgr, copy=False)  # fresh array, never reused here
            elif need_save:
                # Nobody subscribed: render + encode + write the 3840x720 overlay entirely on the writer thread
                self._io_writer.submit_png_render(ov_path, lambda a=ov_args, t=ov_third: render_overlay(*a, third_rgb=t))

        if self._io_writer is not None:
            self._io_writer.write_jsonl(json.dumps(payload))

        if self._epoch_id >= 5:
            if not self._gc_frozen:
                gc.collect()
                gc.freeze()
                gc.disable()
                self._gc_frozen = True
                self._gc_we_disabled = True
            elif self._epoch_id % 15 == 0:
                gc.collect(0)
        self._last_tick_end_ns = self.get_clock().now().nanoseconds

    def _publish_detections(self, header: Header, tracks) -> None:
        if self._lever_skip_unsub and self.pub_detections.get_subscription_count() == 0:
            return
        arr = Detection3DArray(header=header)
        for tr in tracks:
            if tr.state not in ("MEASURED", "DISPLACED"):
                continue
            d = Detection3D(header=header, id=tr.block_name)
            d.bbox.center.position.x = float(tr.fit.xy_m[0])
            d.bbox.center.position.y = float(tr.fit.xy_m[1])
            d.bbox.center.position.z = float(tr.fit.z_center_m)
            d.bbox.center.orientation.z = float(np.sin(tr.fit.yaw_rad / 2.0))
            d.bbox.center.orientation.w = float(np.cos(tr.fit.yaw_rad / 2.0))
            length, width, height, _ = track_dimensions(tr.fit, self.cfg.block)
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = length, width, height
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = f"jenga_block:{tr.source}"
            hyp.hypothesis.score = 1.0 if tr.confirmed else 0.5
            hyp.pose.pose = d.bbox.center
            d.results = [hyp]
            arr.detections.append(d)
        self.pub_detections.publish(arr)

    def _publish_markers(self, header: Header, tracks, epoch) -> None:
        if self._lever_skip_unsub and self.pub_markers.get_subscription_count() == 0:
            return
        arr = MarkerArray()
        clr = Marker(header=header, action=Marker.DELETEALL)
        arr.markers.append(clr)
        cols = {
            "MEASURED": (0.20, 0.85, 0.40, 0.82),
            "DISPLACED": (1.00, 0.55, 0.10, 0.90),
            "OCCLUDED": (0.98, 0.80, 0.25, 0.35),
            "STALE": (0.70, 0.70, 0.70, 0.25),
            "UNKNOWN": (0.90, 0.25, 0.25, 0.25),
        }
        for tr in tracks:
            m = Marker(header=header, ns="wp3_blocks", id=tr.track_id, type=Marker.CUBE, action=Marker.ADD)
            m.pose.position.x = float(tr.fit.xy_m[0])
            m.pose.position.y = float(tr.fit.xy_m[1])
            m.pose.position.z = float(tr.fit.z_center_m)
            m.pose.orientation.z = float(np.sin(tr.fit.yaw_rad / 2.0))
            m.pose.orientation.w = float(np.cos(tr.fit.yaw_rad / 2.0))
            length, width, height, _ = track_dimensions(tr.fit, self.cfg.block)
            m.scale.x, m.scale.y, m.scale.z = length, width, height
            r, g, b, a = cols.get(tr.state, (0.5, 0.5, 0.5, 0.5))
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a
            arr.markers.append(m)

            t = Marker(header=header, ns="wp3_labels", id=tr.track_id, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            t.pose.position.x = float(tr.fit.xy_m[0])
            t.pose.position.y = float(tr.fit.xy_m[1])
            t.pose.position.z = float(tr.fit.z_top_m + 0.03)
            t.scale.z = 0.018
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.text = f"{tr.block_name}/{tr.state}"
            arr.markers.append(t)

        for idx, amb in enumerate(epoch.ambiguous_clusters, start=1):
            am = Marker(header=header, ns="wp3_ambiguous", id=1000 + idx, type=Marker.CUBE, action=Marker.ADD)
            am.pose.position.x, am.pose.position.y = float(amb.xy_m[0]), float(amb.xy_m[1])
            am.pose.position.z = float(amb.top_z_m - self.cfg.block.height_m / 2.0)
            am.pose.orientation.w = 1.0
            am.scale.x = max(0.03, amb.span_mm[0] / 1000.0 if amb.span_mm[0] else self.cfg.block.major_m)
            am.scale.y = max(0.03, amb.span_mm[1] / 1000.0 if amb.span_mm[1] else self.cfg.block.minor_m)
            am.scale.z = self.cfg.block.height_m + 0.004
            am.color.r, am.color.g, am.color.b, am.color.a = 1.0, 0.85, 0.0, 0.45
            arr.markers.append(am)
        self.pub_markers.publish(arr)

    def destroy_node(self) -> bool:
        if getattr(self, "_async", None) is not None:
            self._async.stop()
            self._async = None
        if getattr(self, "_async_gc", None) is not None:
            self.destroy_guard_condition(self._async_gc)
            self._async_gc = None
        if getattr(self, "_shm_stop", None) is not None:
            self._shm_stop.set()
        if getattr(self, "_shm_watcher_thread", None) is not None:
            self._shm_watcher_thread.join(timeout=0.5)
        if getattr(self, "_shm_client", None) is not None:
            self._shm_client.close()
        if getattr(self, "_pair_gc", None) is not None:
            self.destroy_guard_condition(self._pair_gc)
            self._pair_gc = None
        if getattr(self, "_gc_we_disabled", False):
            gc.enable()
            self._gc_we_disabled = False
        if getattr(self, "_mask_worker", None) is not None:
            self._mask_worker.stop()
            self._mask_worker = None
        if getattr(self, "_env_stitcher", None) is not None:
            self._env_stitcher.stop()
            self._env_stitcher = None
        if getattr(self, "_detector_worker", None) is not None:
            self._detector_worker.stop()
            self._detector_worker = None
        if getattr(self, "_boundary_worker", None) is not None:
            self._boundary_worker.stop()
            self._boundary_worker = None
        if getattr(self, "_advisory_hub", None) is not None:
            self._advisory_hub.stop()
            self._advisory_hub = None
        if getattr(self, "_io_writer", None) is not None:
            self._io_writer.stop()
            self._io_writer = None
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WP3LivePerceptionNode()
    executor = MultiThreadedExecutor(num_threads=4)   # sensors, perception tick, stitch timer (+1 spare)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
