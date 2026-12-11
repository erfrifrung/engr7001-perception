"""Independent visualization consumer of the Tier-C C++ capture ring."""
from __future__ import annotations

from array import array
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter_ns

# These limits belong to the cloud process, before importing NumPy or Torch.
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String, UInt8MultiArray
from tf2_ros import Buffer, TransformException, TransformListener

# In a symlink install, the shared core lives above this ROS package.
for _root in Path(__file__).resolve().parents:
    if (_root / 'wp3_live' / '__init__.py').is_file():
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        break

from wp3_live import configure_single_thread_libs, load_runtime_config
from wp3_live.geometry_cache import CameraModelCache
from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher, encode_wp3c_binary, epoch_tag
from wp3_live.layered_cloud import LayeredCloud, depth_frame_matches, select_cloud_pairs
from wp3_live.rocm_venv_bridge import select_gpu_backend
from wp3_live.shm_ingest_client import ShmIngestClient
from wp3_live.affinity import pin_current_process

configure_single_thread_libs()


class LayeredCloudNode(Node):
    def __init__(self) -> None:
        super().__init__('wp3_layered_cloud')
        defaults = {
            'config': '', 'shm_name': '', 'roles': ['wrist', 'tripod', 'third'],
            'wrist_ns': '/perception/wrist', 'side_ns': '/perception/tripod', 'third_ns': '/perception/third',
            'gpu_mode': 'auto', 'stride': 3, 'poll_hz': 120.0,
            'view_skew_ms': 35.0, 'max_input_age_ms': 120.0, 'max_output_age_ms': 200.0,
            'background_period_s': 0.5, 'background_ttl_s': 3.0,
            'workspace_points': 48000, 'background_points': 12000,
            'min_views': 1, 'require_pose_epoch': True, 'cloud_topic': '/wp3_live/stitched_cloud_bin',
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        options = {key: self.get_parameter(key).value for key in defaults}
        self.roles = tuple(options['roles'])
        if not self.roles or len(set(self.roles)) != len(self.roles) or not set(self.roles) <= {'wrist', 'tripod', 'third'}:
            raise ValueError('roles must contain distinct entries from wrist, tripod and third')
        self._min_views = options['min_views']
        if not 1 <= self._min_views <= len(self.roles):
            raise ValueError('min_views must be between one and the number of configured roles')
        for key in ('poll_hz', 'view_skew_ms', 'max_input_age_ms', 'max_output_age_ms',
                    'background_period_s', 'background_ttl_s'):
            if not math.isfinite(options[key]) or options[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if options['max_output_age_ms'] < options['max_input_age_ms'] or not 1 <= options['stride'] <= 8:
            raise ValueError('output age must be at least the input age and stride must be between 1 and 8')

        self.cfg = load_runtime_config(options['config'])
        self._profiles = {'wrist': self.cfg.wrist, 'tripod': self.cfg.side, 'third': self.cfg.third}
        self._fixed_roles = set(self.roles) - {'wrist'}
        self._skew_ns = int(options['view_skew_ms'] * 1e6)
        self._input_age_ns = int(options['max_input_age_ms'] * 1e6)
        self._output_age_ns = int(options['max_output_age_ms'] * 1e6)
        self._input_pair_ms = self.cfg.thresholds.max_pair_skew_s * 1000.0
        self._client = ShmIngestClient(options['shm_name'])
        self._joint_history = deque(maxlen=64)
        self._scene_lock = Lock()
        self._latched_info: dict[str, CameraInfo] = {}
        self._calibration_subscriptions = {}
        self._last_calibration_lookup = {}
        namespaces = {'wrist': options['wrist_ns'], 'tripod': options['side_ns'], 'third': options['third_ns']}
        self._camera_info_topics = {role: namespace.rstrip('/') + '/color/camera_info'
                                    for role, namespace in namespaces.items() if namespace}
        self._cam_cache = CameraModelCache()
        self._scene = (None if options['require_pose_epoch'] else self.cfg.calib_epoch, frozenset(), 0)
        self._sequence = 0
        self._last_anchor = 0
        self._generation = 0
        self._last_clock = 0
        self._last_status_ns = 0
        self._last_depth_by_role = {}
        self._owned_pixels = {}

        gpu_mode = options['gpu_mode']
        probe_mode = {'auto': 'auto', 'rocm': 'on', 'gpu': 'on', 'cpu': 'off'}.get(gpu_mode)
        if probe_mode is None:
            raise ValueError('gpu_mode must be auto, rocm, gpu or cpu')
        backend = select_gpu_backend(probe_mode)
        if not backend['ok']:
            raise RuntimeError(backend['reason'])
        if gpu_mode == 'rocm' and backend['active'] != 'torch_rocm':
            raise RuntimeError('gpu_mode=rocm requires a working ROCm PyTorch backend')
        if backend['use_gpu']:
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        stitcher = MultiViewEnvironmentStitcher(
            use_gpu=backend['use_gpu'], stride=options['stride'], max_points=120_000,
            roi_max=(0.18, 0.18, 0.55),
        )
        if probe_mode == 'on' and stitcher.backend != backend['active']:
            raise RuntimeError('GPU probe passed but cloud stitcher could not initialize the GPU')
        self._layered = LayeredCloud(
            stitcher, workspace_points=options['workspace_points'], background_points=options['background_points'],
            background_period_ns=int(options['background_period_s'] * 1e9),
            background_ttl_ns=int(options['background_ttl_s'] * 1e9),
        )

        self._tf = Buffer(node=self)
        self._tf_listener = TransformListener(self._tf, self)
        self.create_subscription(String, '/wp3_live/scene_observation', self._on_scene, 1)
        display_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._pub_cloud = self.create_publisher(UInt8MultiArray, options['cloud_topic'], display_qos)
        self._pub_metrics = self.create_publisher(String, '/wp3_live/layered_cloud_metrics', 20)
        self._render_group = MutuallyExclusiveCallbackGroup()
        self._render_guard = os.environ.get('WP3_TICK_GUARD', '1').strip().lower() not in ('0', 'false', 'off', 'no')
        self._render_errors_in_row = 0
        self.create_timer(1.0 / options['poll_hz'], self._render_guarded, callback_group=self._render_group)
        self.get_logger().info(f'Layered cloud: {stitcher.backend}, stride={stitcher.stride}, '
                               f'ROI voxel={stitcher.voxel_roi_m * 1000:g} mm, '
                               f'context voxel={stitcher.voxel_env_m * 1000:g} mm, one compute callback')

    def _on_scene(self, message: String) -> None:
        try:
            data = json.loads(message.data)
            epoch = data['calibration_epoch']
            health = data.get('camera_health', {})
            if not isinstance(epoch, str) or not epoch:
                return
            rejected = frozenset(
                'tripod' if role == 'side' else role for role, status in health.items()
                if status.get('status') == 'frozen' or status.get('calibration', {}).get('status') == 'mismatch'
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        with self._scene_lock:
            previous_epoch, _, usable_after = self._scene
            if previous_epoch is not None and previous_epoch != epoch:
                usable_after = self.get_clock().now().nanoseconds
            self._scene = epoch, rejected, usable_after

    def _transform(self, source: str, stamp_ns: int = 0) -> np.ndarray | None:
        try:
            stamp = Time(nanoseconds=stamp_ns, clock_type=self.get_clock().clock_type)
            transform = self._tf.lookup_transform(self.cfg.frame_id, source, stamp).transform
            q, t = transform.rotation, transform.translation
            matrix = np.eye(4, dtype=np.float32)
            matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            matrix[:3, 3] = (t.x, t.y, t.z)
            return matrix if np.isfinite(matrix).all() else None
        except (TransformException, ValueError):
            return None

    def _on_camera_info(self, role: str, message: CameraInfo) -> None:
        with self._scene_lock:
            self._latched_info[role] = message

    def _subscribe_retained_calibration(self, role: str) -> None:
        # Ingest already handles live CameraInfo. Discover a compatible durable
        # publisher only when the ring had no calibration for this role.
        topic = self._camera_info_topics.get(role)
        if topic is None or role in self._calibration_subscriptions:
            return
        now = perf_counter_ns()
        if now - self._last_calibration_lookup.get(role, 0) < 1_000_000_000:
            return
        self._last_calibration_lookup[role] = now
        durable = [publisher.qos_profile for publisher in self.get_publishers_info_by_topic(topic)
                   if publisher.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL]
        if not durable:
            return
        reliability = ReliabilityPolicy.RELIABLE if any(
            qos.reliability == ReliabilityPolicy.RELIABLE for qos in durable
        ) else ReliabilityPolicy.BEST_EFFORT
        qos = QoSProfile(depth=1, reliability=reliability, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._calibration_subscriptions[role] = self.create_subscription(
            CameraInfo, topic, lambda msg: self._on_camera_info(role, msg), qos,
        )

    def _read_view(self, role: str, meta: dict) -> tuple[dict | None, dict]:
        def rejected(reason, **details):
            return None, {'status': reason, **details}

        camera, info_source = None, 'shared_memory'
        try:
            camera = self._client.read_camera_model(role)
            if camera is None:
                with self._scene_lock:
                    info = self._latched_info.get(role)
                if info is None:
                    self._subscribe_retained_calibration(role)
                    return rejected('missing_camera_info', fallback_topic=self._camera_info_topics.get(role),
                                    waiting_for_retained_info=role in self._calibration_subscriptions)
                camera = self._cam_cache.get(role, info.width, info.height, info.k, info.d, info.header.frame_id,
                                             self._profiles[role].depth_scale_m)
                info_source = 'latched_camera_info'
        except (ValueError, cv2.error) as exc:
            return rejected('invalid_camera_info', detail=str(exc)[:200])
        if not camera.frame_id or not camera.optical_frame_ok:
            return rejected('invalid_optical_frame', camera_frame=camera.frame_id, info_source=info_source)
        # Fixed brackets use the same latest calibrated TF policy as the pose
        # node. A moving wrist still needs a transform at its depth capture.
        tf_stamp = 0 if role in self._fixed_roles else meta['h_dep']
        transform = self._transform(camera.frame_id, tf_stamp)
        if transform is None:
            return rejected('missing_table_tf', camera_frame=camera.frame_id, target_frame=self.cfg.frame_id,
                            query_stamp_ns=tf_stamp, info_source=info_source)
        capture_id = (meta['rgb_seq'], meta['depth_seq'], meta['h_rgb'], meta['h_dep'])
        key = (meta['rgb_slot'], meta['depth_slot'], *capture_id)
        cached = self._owned_pixels.get(role)
        if cached is not None and cached[0] == key:
            _, rgb, depth = cached
        else:
            try:
                rgb, depth = self._client.copy_pair_arrays(meta, copy_pixels=False)
            except ValueError as exc:
                return rejected('invalid_pixel_payload', detail=str(exc)[:200])
            if rgb is None or depth is None:
                return rejected('pixel_payload_unavailable')
            if (rgb['seq'], depth['seq'], rgb['stamp_ns'], depth['stamp_ns']) != capture_id:
                return rejected('capture_slot_changed')
            self._owned_pixels[role] = key, rgb, depth
        shape = camera.height, camera.width
        if rgb['array'].shape[:2] != shape or depth['array'].shape != shape:
            return rejected('camera_info_shape_mismatch', model_shape=list(shape),
                            rgb_shape=list(rgb['array'].shape[:2]), depth_shape=list(depth['array'].shape),
                            info_source=info_source)
        if (rgb['frame_id'] and rgb['frame_id'] != camera.frame_id) or not depth_frame_matches(
            camera.frame_id, depth['frame_id'],
        ):
            return rejected('image_frame_mismatch', rgb_frame=rgb['frame_id'], depth_frame=depth['frame_id'],
                            camera_frame=camera.frame_id)
        return {
            'T_table_cam': transform, 'depth_raw': depth['array'], 'rgb_img': rgb['array'],
            'rays_f32': camera.rays_f32, 'depth_scale_m': self._profiles[role].depth_scale_m,
        }, {'status': 'accepted', 'info_source': info_source, 'camera_frame': camera.frame_id,
            'depth_frame': depth['frame_id'], 'query_stamp_ns': tf_stamp, 'reused_pixels': bool(cached and cached[0] == key)}

    def _robot_at(self, stamp_ns: int) -> tuple[list[float] | None, float, np.ndarray | None]:
        self._joint_history.extend(self._client.drain_joint_states())
        if not self._joint_history:
            return None, 0.0, None
        sample = min(self._joint_history, key=lambda item: abs(item['stamp_ns'] - stamp_ns))
        if abs(sample['stamp_ns'] - stamp_ns) > 50_000_000:
            return None, 0.0, None
        positions = dict(zip(sample['name'], sample['position']))
        q6 = [positions.get(f'joint{index}', math.nan) for index in range(1, 7)]
        drive = positions.get('drive_joint', 0.0)
        world = np.eye(4, dtype=np.float32) if self.cfg.frame_id == 'world' else self._transform('world', stamp_ns)
        if not all(map(math.isfinite, (*q6, drive))) or world is None:
            return None, 0.0, None
        return q6, drive, world

    def _report(self, status: str, **fields) -> None:
        now_ns = perf_counter_ns()
        if status == 'published' or now_ns - self._last_status_ns >= 1_000_000_000:
            self._last_status_ns = now_ns
            self._pub_metrics.publish(String(data=json.dumps({'status': status, **fields})))

    def _reset_frames(self) -> None:
        self._layered.reset()
        self._joint_history.clear()
        self._last_depth_by_role.clear()
        self._owned_pixels.clear()
        self._last_anchor = 0

    def _render_guarded(self) -> None:
        """11 Dec: an exception in the timer callback used to end executor.spin() and the cloud process with it
        (a GPU error, a frame changing size). Now that render is skipped and reported ('render_error'); 200 in a
        row (about 2 s at 120 Hz) still stops the process. WP3_TICK_GUARD=0 restores the old behaviour."""
        try:
            self._render_latest()
            self._render_errors_in_row = 0
        except Exception as exc:  # noqa: BLE001
            if not self._render_guard:
                raise
            self._render_errors_in_row += 1
            self.get_logger().error(f'cloud render failed ({self._render_errors_in_row} in a row): {exc!r}',
                                    throttle_duration_sec=2.0)
            try:
                self._report('render_error', error=repr(exc)[:200], in_row=self._render_errors_in_row)
            except Exception:  # noqa: BLE001
                pass
            if self._render_errors_in_row >= 200:
                raise

    def _render_latest(self) -> None:
        started = perf_counter_ns()
        now = self.get_clock().now().nanoseconds
        if now < self._last_clock:
            self._reset_frames()
            with self._scene_lock:
                self._scene = self._scene[0], self._scene[1], 0
        self._last_clock = now
        alive, telemetry = self._client.check_health()
        if not alive:
            self._report('waiting_for_ingest', ingest=telemetry)
            return
        generation = self._client.producer_generation
        if generation != self._generation:
            self._reset_frames()
            self._generation = generation
        with self._scene_lock:
            scene = self._scene
        epoch, rejected, usable_after = scene
        if epoch is None:
            self._report('waiting_for_pose_epoch')
            return

        candidates = {role: self._client.read_pair_candidates(role, self._input_pair_ms)
                      for role in self.roles if role not in rejected}
        eligible_age_ns = min(self._input_age_ns, max(0, now - usable_after))
        anchor, pairs = select_cloud_pairs(candidates, now, max_age_ns=eligible_age_ns, view_skew_ns=self._skew_ns)
        health = {}
        for role in self.roles:
            recent = candidates.get(role, ())
            details = {'candidate_pairs': len(recent)}
            if role in rejected:
                status = 'rejected_by_pose_health'
            elif not recent:
                status = 'no_rgb_depth_pair'
            elif role in pairs:
                status = 'selected'
            else:
                fresh = any(now - eligible_age_ns <= min(pair['h_rgb'], pair['h_dep'])
                            and max(pair['h_rgb'], pair['h_dep']) <= now for pair in recent)
                status = 'cross_view_skew' if fresh else 'outside_capture_age_window'
            health[role] = {'status': status, **details}
        if anchor <= self._last_anchor:
            self._report('no_new_fresh_exposure', camera_status=health)
            return
        if len(pairs) < self._min_views:
            self._report('insufficient_fresh_views', camera_status=health, min_views=self._min_views)
            return
        views = {}
        for role, meta in pairs.items():
            view, details = self._read_view(role, meta)
            health[role].update(details)
            if view is not None:
                views[role] = view
        if len(views) < self._min_views:
            self._report('insufficient_calibrated_views', camera_status=health, min_views=self._min_views)
            return
        frames = {role: pairs[role] for role in views}
        newest = max(meta['h_dep'] for meta in frames.values())
        oldest = min(min(meta['h_dep'], meta['h_rgb']) for meta in frames.values())
        if all(meta['h_dep'] == self._last_depth_by_role.get(role) for role, meta in frames.items()):
            return
        self._last_anchor = anchor
        q6, drive, world = self._robot_at(newest)
        stitching = perf_counter_ns()
        cache_epoch = json.dumps((epoch, sorted(rejected)))
        environment = self._layered.stitch(
            views, anchor, cache_epoch, refresh_background=bool(self._fixed_roles) and self._fixed_roles <= views.keys(),
            frame_id=self.cfg.frame_id, world_transform=world, joints=q6, drive_joint=drive,
        )
        encoded_at = perf_counter_ns()
        for role in self.roles:
            environment.per_view_counts.setdefault(role, 0)
        contributing = sorted(role for role, points in environment.per_view_counts.items() if points > 0)
        for role in views.keys() - set(contributing):
            health[role]['status'] = 'no_projectable_points'
        if self._min_views > 1 and len(contributing) < self._min_views:
            self._report('insufficient_view_contributions', camera_status=health, min_views=self._min_views)
            return
        payload = encode_wp3c_binary(environment, seq=self._sequence + 1, stamp_ns=newest, calib_epoch=epoch_tag(epoch))
        message = UInt8MultiArray(data=array('B', payload))
        published_ns = self.get_clock().now().nanoseconds
        with self._scene_lock:
            if scene != self._scene or not 0 <= published_ns - oldest <= self._output_age_ns:
                self._report('expired_before_publish', oldest_age_ms=(published_ns - oldest) * 1e-6)
                return
            self._pub_cloud.publish(message)
        reused = [role for role, meta in frames.items() if self._last_depth_by_role.get(role) == meta['h_dep']]
        self._last_depth_by_role.update((role, meta['h_dep']) for role, meta in frames.items())
        self._sequence += 1
        self._report(
            'published', seq=self._sequence, backend=environment.backend, publish_ns=published_ns,
            anchor_depth_ns=anchor, newest_depth_ns=newest, oldest_sample_ns=oldest,
            missing_views=sorted(set(self.roles) - set(contributing)), contributing_views=contributing,
            camera_status=health,
            reused_views=reused, robot_mask=q6 is not None,
            frames={role: {key: meta[key] for key in ('h_rgb', 'h_dep', 'rx_rgb_ns', 'rx_dep_ns', 'rgb_seq', 'depth_seq')}
                    for role, meta in frames.items()},
            handoff_age_ms=(now - oldest) * 1e-6, oldest_age_ms=(published_ns - oldest) * 1e-6,
            prepare_ms=(stitching - started) * 1e-6, stitch_ms=(encoded_at - stitching) * 1e-6,
            encode_and_publish_ms=(perf_counter_ns() - encoded_at) * 1e-6,
            workspace_points=self._layered.live_count, background_points=self._layered.background_count,
            background_stamp_ns=self._layered.background_stamp_ns, background_refreshed=self._layered.background_refreshed,
        )

    def destroy_node(self) -> bool:
        self._client.close()
        return super().destroy_node()


def main(args=None) -> None:
    # Lever 3: pin the cloud process before rclpy/DDS start their threads (WP3_CPU_CLOUD="2-4,8-10").
    # The C++ stitcher then uses one worker per pinned CPU unless WP3_CLOUD_THREADS says otherwise.
    cpus = pin_current_process('cloud')
    if cpus and 'WP3_CLOUD_THREADS' not in os.environ:
        os.environ['WP3_CLOUD_THREADS'] = str(len(cpus))
    rclpy.init(args=args)
    executor = MultiThreadedExecutor(num_threads=2)
    node = None
    try:
        node = LayeredCloudNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
