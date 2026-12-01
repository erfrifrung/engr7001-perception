"""Model 2: GPU/CPU 3D object boundary, contour, antipodal grasp-axis & safety-shell generator."""
from __future__ import annotations

import importlib.util
import math
import queue
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np

MAX_GRIP_WIDTH_M = 0.085


def _offset_polygon_2d(poly_xy: np.ndarray, margin_m: float) -> np.ndarray:
    """Outward polygon offset around centroid by `margin_m` preserving winding."""
    if len(poly_xy) < 3 or margin_m == 0.0:
        return poly_xy
    c = poly_xy.mean(axis=0)
    dirs = poly_xy - c[None, :]
    lens = np.linalg.norm(dirs, axis=1, keepdims=True)
    unit = dirs / np.maximum(lens, 1e-6)
    return poly_xy + margin_m * unit


def _simplify_hull_xy(pts_xy: np.ndarray, max_verts: int = 20) -> np.ndarray:
    if len(pts_xy) < 3:
        return pts_xy
    hull = cv2.convexHull(pts_xy.astype(np.float32)).reshape(-1, 2)
    if len(hull) <= max_verts:
        return hull
    eps = 0.002
    for _ in range(6):
        approx = cv2.approxPolyDP(hull.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
        if len(approx) <= max_verts:
            return approx
        eps *= 1.5
    return hull[:max_verts]


class GPUBoundaryGenerator:
    """Model 2: Generates tight 3D footprints, OBBs, seams, antipodal grasp axes & safety clearance shells."""

    def __init__(
        self,
        *,
        use_gpu: bool = True,
        shell_margins_mm: Sequence[float] = (5.0, 15.0),
        grid_step_m: float = 0.002,
    ) -> None:
        self.shell_margins_m = [float(m) * 0.001 for m in shell_margins_mm]
        self.grid_step_m = float(grid_step_m)
        self._torch = None
        self._device = None
        self.backend = 'cpu_geom'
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

    def _depth_edge_seams(self, pts: np.ndarray, roi_xy_half: float = 0.20) -> list[list[list[float]]]:
        """Detect internal height/depth gradient seams between touching blocks on a 2 mm grid."""
        if len(pts) < 25:
            return []
        n = int(round((2.0 * roi_xy_half) / self.grid_step_m)) + 1
        ix = np.clip(np.floor((pts[:, 0] + roi_xy_half) / self.grid_step_m).astype(np.int32), 0, n - 1)
        iy = np.clip(np.floor((pts[:, 1] + roi_xy_half) / self.grid_step_m).astype(np.int32), 0, n - 1)
        hmap = np.zeros((n, n), dtype=np.float32)
        np.maximum.at(hmap, (iy, ix), pts[:, 2])

        if self._torch is not None and self._device is not None and self._device.type == 'cuda':
            torch = self._torch
            ht = torch.as_tensor(hmap, device=self._device).unsqueeze(0).unsqueeze(0)
            kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=self._device).view(1, 1, 3, 3)
            ky = kx.transpose(2, 3)
            gx = torch.nn.functional.conv2d(ht, kx, padding=1)
            gy = torch.nn.functional.conv2d(ht, ky, padding=1)
            mag = torch.sqrt(gx * gx + gy * gy).squeeze().cpu().numpy()
        else:
            gx = cv2.Sobel(hmap, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(hmap, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)

        # Crease valleys inside elevated regions (height > 6 mm with gradient ridge 2..8 mm)
        ridge = ((hmap > 0.006) & (mag > 0.003) & (mag < 0.025)).astype(np.uint8)
        lines = cv2.HoughLinesP(ridge, 1.0, np.pi / 180.0, threshold=8, minLineLength=6, maxLineGap=2)
        seams: list[list[list[float]]] = []
        if lines is not None:
            for ln in lines[:12]:
                x1, y1, x2, y2 = ln[0]
                p1 = [round(x1 * self.grid_step_m - roi_xy_half, 4), round(y1 * self.grid_step_m - roi_xy_half, 4), 0.015]
                p2 = [round(x2 * self.grid_step_m - roi_xy_half, 4), round(y2 * self.grid_step_m - roi_xy_half, 4), 0.015]
                seams.append([p1, p2])
        return seams

    @staticmethod
    def _obb_from_footprint(cx: float, cy: float, zc: float, L: float, W: float, H: float, yaw: float) -> dict[str, Any]:
        hy = 0.5 * yaw
        return {
            'center_xyz_m': [round(cx, 5), round(cy, 5), round(zc, 5)],
            'extent_xyz_m': [round(L, 5), round(W, 5), round(H, 5)],
            'yaw_rad': round(yaw, 5),
            'pitch_rad': 0.0,
            'roll_rad': 0.0,
            'quat_xyzw': [0.0, 0.0, round(math.sin(hy), 6), round(math.cos(hy), 6)],
        }

    @staticmethod
    def _antipodal_grasp_axes(cx: float, cy: float, z_top: float, L: float, W: float, H: float, yaw: float) -> list[dict[str, Any]]:
        """Rank antipodal jaw axes across the minor (preferred) and major block widths."""
        ux, uy = math.cos(yaw), math.sin(yaw)
        vx, vy = -uy, ux
        axes = []
        for axis_vec, jaw_w, score in (((vx, vy), W, 0.95), ((ux, uy), L, 0.72)):
            if jaw_w <= MAX_GRIP_WIDTH_M:
                axes.append({
                    'center_xyz_m': [round(cx, 4), round(cy, 4), round(max(0.004, z_top - 0.5 * H), 4)],
                    'axis_unit_xy': [round(axis_vec[0], 4), round(axis_vec[1], 4)],
                    'jaw_width_mm': round(jaw_w * 1000.0, 1),
                    'finger_clearance_ok': jaw_w <= 0.075,
                    'score': score,
                })
        return axes

    def generate(
        self,
        pts_tbl: np.ndarray,
        *,
        tracks: Sequence[Any] = (),
        gpu_detections: Sequence[Mapping[str, Any]] = (),
        ambiguous_clusters: Sequence[Any] = (),
        external_masks: Sequence[np.ndarray] = (),
        block_dims_m: tuple[float, float, float] = (0.075, 0.025, 0.015),
    ) -> dict[str, Any]:
        """Produce tight 3D footprints, OBBs, seams, grasp axes, and safety shells."""
        t0 = time.perf_counter()
        objects: list[dict[str, Any]] = []
        used_centers: list[tuple[float, float]] = []

        # 1. Geometry-proven WP3 tracks (green tier)
        for tr in tracks:
            fit = tr.fit
            cx, cy = float(fit.xy_m[0]), float(fit.xy_m[1])
            z_top = float(fit.z_top_m)
            z_ctr = float(fit.z_center_m)
            dims = tuple(getattr(fit, 'dims_mm', ()) or ())
            L = float(dims[0]) * 0.001 if len(dims) >= 2 else block_dims_m[0]
            W = float(dims[1]) * 0.001 if len(dims) >= 2 else block_dims_m[1]
            H = max(0.010, 2.0 * (z_top - z_ctr))
            yaw = float(fit.yaw_rad)
            used_centers.append((cx, cy))

            # Collect nearby 3D points for tight concave/convex hull footprint if available
            local_pts = np.zeros((0, 3), dtype=np.float32)
            if len(pts_tbl) > 0:
                d_xy = np.hypot(pts_tbl[:, 0] - cx, pts_tbl[:, 1] - cy)
                m = (d_xy <= max(L, W) * 0.72) & (pts_tbl[:, 2] >= 0.004)
                local_pts = pts_tbl[m]

            if len(local_pts) >= 12:
                hull_xy = _simplify_hull_xy(local_pts[:, :2])
            else:
                ca, sa = math.cos(yaw), math.sin(yaw)
                hx, hy = 0.5 * L, 0.5 * W
                corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float32)
                hull_xy = corners @ np.array([[ca, sa], [-sa, ca]], dtype=np.float32) + np.array([cx, cy], dtype=np.float32)

            shells = {}
            for mg in self.shell_margins_m:
                sh = _offset_polygon_2d(hull_xy, mg)
                shells[f'shell_{int(round(mg * 1000))}mm_xyz'] = [
                    [round(float(x), 4), round(float(y), 4), round(z_top, 4)] for x, y in sh
                ]

            objects.append({
                'id': f'track_{tr.track_id}',
                'label': tr.block_name,
                'tier': 'geometry_proven',
                'state': tr.state,
                'obb': self._obb_from_footprint(cx, cy, z_ctr, L, W, H, yaw),
                'footprint_xyz': [[round(float(x), 4), round(float(y), 4), round(z_top, 4)] for x, y in hull_xy],
                'grasp_axes': self._antipodal_grasp_axes(cx, cy, z_top, L, W, H, yaw),
                'safety_shells': shells,
            })

        # 2. Ambiguous clusters (amber tier — advisory only, never hard MoveIt obstacles)
        for idx, amb in enumerate(ambiguous_clusters, start=1):
            cx, cy = float(amb.xy_m[0]), float(amb.xy_m[1])
            sx = max(0.03, float(amb.span_mm[0]) * 0.001)
            sy = max(0.03, float(amb.span_mm[1]) * 0.001)
            z_top = float(amb.top_z_m)
            used_centers.append((cx, cy))
            hx, hy = 0.5 * sx, 0.5 * sy
            hull_xy = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]], dtype=np.float32)
            shells = {
                f'shell_{int(round(mg * 1000))}mm_xyz': [
                    [round(float(x), 4), round(float(y), 4), round(z_top, 4)]
                    for x, y in _offset_polygon_2d(hull_xy, mg)
                ]
                for mg in self.shell_margins_m
            }
            objects.append({
                'id': f'amb_{idx}',
                'label': f'ambiguous_cluster({amb.n_est})',
                'tier': 'ambiguous_cluster',
                'state': 'AMBIGUOUS',
                'obb': self._obb_from_footprint(cx, cy, z_top - 0.5 * block_dims_m[2], sx, sy, block_dims_m[2], 0.0),
                'footprint_xyz': [[round(float(x), 4), round(float(y), 4), round(z_top, 4)] for x, y in hull_xy],
                'grasp_axes': [],
                'safety_shells': shells,
            })

        # 3. Uncorroborated GPU detections (cyan tier — visual + advisory only)
        for d in gpu_detections:
            cx, cy = float(d['xyz_m'][0]), float(d['xyz_m'][1])
            if any(math.hypot(cx - ux, cy - uy) < 0.025 for ux, uy in used_centers):
                continue
            L, W, H = [float(v) for v in d['dims_m']]
            yaw = float(d.get('yaw_rad', 0.0))
            z_top = float(d['xyz_m'][2]) + 0.5 * H
            ca, sa = math.cos(yaw), math.sin(yaw)
            hx, hy = 0.5 * L, 0.5 * W
            corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float32)
            hull_xy = corners @ np.array([[ca, sa], [-sa, ca]], dtype=np.float32) + np.array([cx, cy], dtype=np.float32)
            shells = {
                f'shell_{int(round(mg * 1000))}mm_xyz': [
                    [round(float(x), 4), round(float(y), 4), round(z_top, 4)]
                    for x, y in _offset_polygon_2d(hull_xy, mg)
                ]
                for mg in self.shell_margins_m
            }
            objects.append({
                'id': f'gpu_{d["det_id"]}',
                'label': d['class_name'],
                'tier': 'gpu_detected',
                'state': 'ADVISORY',
                'obb': self._obb_from_footprint(cx, cy, float(d['xyz_m'][2]), L, W, H, yaw),
                'footprint_xyz': [[round(float(x), 4), round(float(y), 4), round(z_top, 4)] for x, y in hull_xy],
                'grasp_axes': self._antipodal_grasp_axes(cx, cy, z_top, L, W, H, yaw),
                'safety_shells': shells,
            })

        seams = self._depth_edge_seams(pts_tbl) if len(pts_tbl) > 0 else []
        return {
            'backend': self.backend,
            'latency_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            'external_mask_count': len(external_masks) if external_masks else 0,
            'seam_segments': seams,
            'objects': objects,
        }


class AsyncBoundaryWorker:
    """Bounded 1-slot asynchronous 3D boundary worker."""

    def __init__(self, generator: GPUBoundaryGenerator) -> None:
        self.generator = generator
        self._q: queue.Queue[tuple[int, str, np.ndarray, tuple, list, tuple, list]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, name='wp3_async_boundary', daemon=True)
        self._thr.start()

    def submit(self, epoch_id: int, calib_epoch: str, pts_tbl: np.ndarray, tracks: tuple, gpu_dets: list, ambs: tuple, ext_masks: list) -> None:
        item = (int(epoch_id), str(calib_epoch), pts_tbl.copy(), tracks, list(gpu_dets), ambs, list(ext_masks))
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
                ep, calib, pts, tracks, gdets, ambs, masks = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            res = self.generator.generate(
                pts, tracks=tracks, gpu_detections=gdets, ambiguous_clusters=ambs, external_masks=masks
            )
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
