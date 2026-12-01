"""Lightweight GPU/CPU multi-view object detector & classifier (ROCm HIP / ONNX / NumPy fallback)."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import queue
import threading
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


@dataclass
class GPUDetection:
    det_id: int
    class_name: str               # jenga_block | wooden_cube | jenga_tower | checkerboard | gripper | hand_or_obstacle
    material: str                 # natural_wood | printed_pla | paper_board | metal_plastic | skin_obstacle
    confidence: float
    xyz_m: list[float]            # 3D centroid in table/world frame
    dims_m: list[float]           # [L, W, H] estimate
    yaw_rad: float
    bbox_2d: list[int]            # [x0, y0, x1, y1] in primary camera
    camera_role: str
    corroborated: bool = False


GEOMETRY_METHOD = 'geometry_footprint_v1'
# Classes the geometry method can support from fused 3D footprints alone (dimensions + height). Colour/material is an
# attribute, never a class. Hands are NOT a geometry class: an unexplained occupied cluster is `unknown_obstacle`.
GEOMETRY_CLASSES = ('jenga_block', 'wooden_cube', 'jenga_tower', 'checkerboard', 'unknown_obstacle')


def load_model_manifest(weights_path: str) -> tuple[dict | None, str]:
    """A learned model is only usable with `<weights>.manifest.json`: {model_id, sha256, licence, classes:
    {index: name}}; the file hash must match. Returns (manifest, '') or (None, reason)."""
    import hashlib
    import json
    import os
    if not weights_path:
        return None, 'no_weights_configured'
    if not os.path.isfile(weights_path):
        return None, f'weights_missing:{weights_path}'
    mpath = weights_path + '.manifest.json'
    if not os.path.isfile(mpath):
        return None, 'manifest_missing (model_id, sha256, licence, class map required)'
    try:
        man = json.loads(open(mpath, encoding='utf-8').read())
    except Exception as exc:
        return None, f'manifest_unreadable:{exc}'
    for k in ('model_id', 'sha256', 'licence', 'classes'):
        if k not in man:
            return None, f'manifest_missing_{k}'
    h = hashlib.sha256()
    with open(weights_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != str(man['sha256']).lower():
        return None, 'weights_hash_mismatch'
    return man, ''


class GPUObjectDetector:
    """Object proposals from the fused 3-camera cloud.

    * Geometry path (always available): occupancy-grid clusters -> OBB footprint -> class by measured dimensions
      (`method: geometry_footprint_v1`). Runs on torch (ROCm/CUDA) when available, else NumPy.
    * Learned path (optional): only when weights + a verified manifest exist and a runtime is installed; class names
      come from the manifest's class map. Otherwise `learned.available = false` with the reason.
    """

    def __init__(
        self,
        *,
        weights_path: str | None = None,
        use_gpu: bool = True,
        min_conf: float = 0.40,
    ) -> None:
        self.weights_path = weights_path or ''
        self.min_conf = float(min_conf)
        self._yolo = None
        self._ort = None
        self._torch = None
        self._device = None
        self.backend = 'cpu_numpy'
        self.manifest, why = load_model_manifest(self.weights_path)
        self.learned = {'available': False, 'reason': why, 'model_id': None, 'backend': None}

        if self.manifest is not None and importlib.util.find_spec('ultralytics') is not None:
            try:
                from ultralytics import YOLO
                self._yolo = YOLO(weights_path)
                # Loading is verified; per-view inference + manifest class mapping is NOT wired in this release
                # (no licensed custom weights were available to test it), so the capability stays unavailable.
                self.learned.update(available=False, reason='weights_verified_but_inference_not_wired',
                                    model_id=self.manifest['model_id'], backend='ultralytics')
            except Exception as exc:
                self._yolo = None
                self.learned['reason'] = f'ultralytics_load_failed:{exc}'
        elif self.manifest is not None:
            self.learned['reason'] = 'no_runtime (ultralytics not installed)'

        if use_gpu and importlib.util.find_spec('torch') is not None:
            try:
                import torch
                self._torch = torch
                if torch.cuda.is_available():
                    self._device = torch.device('cuda')
                    self.backend = 'torch_rocm' if getattr(torch.version, 'hip', None) else 'torch_gpu'
                else:
                    self._device = torch.device('cpu')
                    self.backend = 'torch_cpu'
            except Exception:
                self._torch = None

    @staticmethod
    def _classify_material_and_class(rgb_patch: np.ndarray, dims_m: tuple[float, float, float], z_top_m: float) -> tuple[str, str, float]:
        """Geometry classification by measured footprint/height; colour gives only a material ATTRIBUTE.
        `conf` is a dimension-fit score in [0, 1], not a calibrated probability."""
        dx, dy, dz = sorted((dims_m[0], dims_m[1]), reverse=True) + [dims_m[2]]
        mat = 'unknown'
        if len(rgb_patch):
            hsv = cv2.cvtColor(rgb_patch.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
            h_med, s_med = float(np.median(hsv[:, 0])), float(np.median(hsv[:, 1]))
            mat = 'wood_like' if (10 <= h_med <= 28 and 35 <= s_med <= 150) else 'non_wood_colour'
        if z_top_m > 0.055 and dx < 0.13:
            return 'jenga_tower', mat, 0.70
        if 0.034 <= dx <= 0.060 and 0.032 <= dy <= 0.060 and dz >= 0.028:
            return 'wooden_cube', mat, 0.80
        if 0.055 <= dx <= 0.095 and 0.016 <= dy <= 0.042:
            return 'jenga_block', mat, (0.85 if (0.065 <= dx <= 0.085 and 0.018 <= dy <= 0.032) else 0.65)
        if dx > 0.11 and dz < 0.012:
            return 'checkerboard', mat, 0.60
        return 'unknown_obstacle', mat, 0.50

    def detect_from_points_and_views(
        self,
        pts_tbl: np.ndarray,
        rgb_u8: np.ndarray,
        *,
        views: Mapping[str, Any] | None = None,
        tracks: Sequence[Any] = (),
        grid_step_m: float = 0.003,
        min_height_m: float = 0.006,
        max_height_m: float = 0.25,
    ) -> dict[str, Any]:
        """Run fast 2D/3D object proposal + classification and correlate with geometric tracks."""
        t0 = time.perf_counter()
        detections: list[GPUDetection] = []

        if len(pts_tbl) >= 12:
            above = (pts_tbl[:, 2] >= min_height_m) & (pts_tbl[:, 2] <= max_height_m)
            # Restrict to tabletop ROI [-0.22..0.22, -0.22..0.22]
            roi = above & (np.abs(pts_tbl[:, 0]) <= 0.22) & (np.abs(pts_tbl[:, 1]) <= 0.22)
            p = pts_tbl[roi]
            c = rgb_u8[roi]
            if len(p) >= 8:
                x0, y0 = -0.22, -0.22
                n = int(round(0.44 / grid_step_m)) + 1
                if self._torch is not None and self._device is not None and self._device.type == 'cuda':
                    torch = self._torch
                    dev = self._device
                    pt = torch.as_tensor(p, dtype=torch.float32, device=dev)
                    ix = torch.clamp(((pt[:, 0] - x0) / grid_step_m).to(torch.int64), 0, n - 1)
                    iy = torch.clamp(((pt[:, 1] - y0) / grid_step_m).to(torch.int64), 0, n - 1)
                    occ_t = torch.zeros((n, n), dtype=torch.uint8, device=dev)
                    occ_t[iy, ix] = 1
                    occ = occ_t.cpu().numpy()
                else:
                    ix = np.clip(((p[:, 0] - x0) / grid_step_m).astype(np.int32), 0, n - 1)
                    iy = np.clip(((p[:, 1] - y0) / grid_step_m).astype(np.int32), 0, n - 1)
                    occ = np.zeros((n, n), dtype=np.uint8)
                    occ[iy, ix] = 1

                occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
                n_lbl, labels = cv2.connectedComponents(occ)
                if self._torch is not None and self._device is not None and self._device.type == 'cuda':
                    ix_np = ix.cpu().numpy()
                    iy_np = iy.cpu().numpy()
                else:
                    ix_np, iy_np = ix, iy

                pt_lbls = labels[iy_np, ix_np]
                track_xy = []
                for tr in tracks:
                    xy = getattr(getattr(tr, 'fit', None), 'xy_m', None)
                    if xy is not None:
                        track_xy.append((float(xy[0]), float(xy[1])))

                det_id = 1
                for cid in range(1, n_lbl):
                    m = pt_lbls == cid
                    if int(np.count_nonzero(m)) < 10:
                        continue
                    pc = p[m]
                    cc = c[m]
                    # Compute 2D oriented bounding box in XY
                    rect = cv2.minAreaRect(pc[:, :2].astype(np.float32))
                    (cx, cy), (w_r, h_r), ang_deg = rect
                    if w_r < h_r:
                        w_r, h_r = h_r, w_r
                        ang_deg += 90.0
                    z_top = float(np.percentile(pc[:, 2], 95))
                    z_bot = max(0.0, float(np.percentile(pc[:, 2], 5)))
                    dz = max(0.012, z_top)
                    cls_name, mat, conf = self._classify_material_and_class(cc, (float(w_r), float(h_r), dz), z_top)
                    if conf < self.min_conf:
                        continue
                    corrob = any(math.hypot(cx - tx, cy - ty) < 0.030 for tx, ty in track_xy)
                    detections.append(GPUDetection(
                        det_id=det_id,
                        class_name=cls_name,
                        material=mat,
                        confidence=round(conf, 3),
                        xyz_m=[round(float(cx), 4), round(float(cy), 4), round(float(z_top * 0.5), 4)],
                        dims_m=[round(float(w_r), 4), round(float(h_r), 4), round(float(dz), 4)],
                        yaw_rad=round(float(math.radians(ang_deg)), 4),
                        bbox_2d=[0, 0, 0, 0],
                        camera_role='multi_view',
                        corroborated=corrob,
                    ))
                    det_id += 1

        # Optional 2D checkerboard & YOLO check on primary RGB if views provided
        if views:
            primary_role = 'wrist' if views.get('wrist') is not None else ('third' if views.get('third') is not None else 'tripod')
            pv = views.get(primary_role)
            if pv is not None:
                rgb_img = pv['rgb_img'] if isinstance(pv, Mapping) else pv.rgb_img
                T_tc = pv.get('T_table_cam') if isinstance(pv, Mapping) else pv.T_table_cam
                cam = pv.get('cam') if isinstance(pv, Mapping) else getattr(pv, 'cam', None)
                if T_tc is not None and cam is not None and detections:
                    T_ct = np.linalg.inv(np.asarray(T_tc, dtype=np.float64))
                    rvec, _ = cv2.Rodrigues(T_ct[:3, :3])
                    tvec = T_ct[:3, 3]
                    for d in detections:
                        hx, hy, hz = d.dims_m[0] * 0.5, d.dims_m[1] * 0.5, d.dims_m[2] * 0.5
                        c_arr = np.array([
                            [d.xyz_m[0] + sx * hx, d.xyz_m[1] + sy * hy, d.xyz_m[2] + sz * hz]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
                        ], dtype=np.float64)
                        uv, _ = cv2.projectPoints(c_arr, rvec, tvec, cam.K_f64, cam.D_f64)
                        uv = uv.reshape(-1, 2)
                        x0 = max(0, int(np.floor(uv[:, 0].min())))
                        y0 = max(0, int(np.floor(uv[:, 1].min())))
                        x1 = min(cam.width, int(np.ceil(uv[:, 0].max())))
                        y1 = min(cam.height, int(np.ceil(uv[:, 1].max())))
                        d.bbox_2d = [x0, y0, x1, y1]
                        d.camera_role = primary_role

        out_dets = []
        for d in detections:
            row = dict(d.__dict__)
            row['method'] = GEOMETRY_METHOD
            row['tier'] = 'geometry_corroborated' if d.corroborated else 'geometry_uncorroborated'
            row['provenance'] = {'source': 'fused_cloud', 'views': sorted(k for k, v in (views or {}).items() if v is not None)}
            out_dets.append(row)
        return {
            'schema': 'wp3_gpu_detections_v1',
            'frame_id': 'jenga_table',
            'units': 'm, rad',
            'backend': self.backend,
            'geometry_method': GEOMETRY_METHOD,
            'supported_classes': list(GEOMETRY_CLASSES),
            'learned': dict(self.learned),
            'latency_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            'count': len(out_dets),
            'detections': out_dets,
            'advisory_only': True,
        }


class AsyncDetectorWorker:
    """Bounded 1-slot asynchronous detector worker (never stalls 15 Hz control/perception)."""

    def __init__(self, detector: GPUObjectDetector) -> None:
        self.detector = detector
        self._q: queue.Queue[tuple[int, str, np.ndarray, np.ndarray, dict, tuple]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, name='wp3_async_gpu_detector', daemon=True)
        self._thr.start()

    def submit(self, epoch_id: int, calib_epoch: str, pts_tbl: np.ndarray, rgb_u8: np.ndarray, views: dict, tracks: tuple) -> None:
        item = (int(epoch_id), str(calib_epoch), pts_tbl.copy(), rgb_u8.copy(), views, tracks)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ep, calib, pts, rgb, views, tracks = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            res = self.detector.detect_from_points_and_views(pts, rgb, views=views, tracks=tracks)
            res['epoch_id'] = ep
            res['calib_epoch'] = calib
            with self._lock:
                self._latest = res

    def poll(self, calib_epoch: str) -> dict[str, Any] | None:
        with self._lock:
            res = self._latest
        if res is None or res.get('calib_epoch') != calib_epoch:
            return None
        return res

    def stop(self) -> None:
        self._stop.set()
        if self._thr.is_alive():
            self._thr.join(timeout=0.5)


import math  # noqa: E402
