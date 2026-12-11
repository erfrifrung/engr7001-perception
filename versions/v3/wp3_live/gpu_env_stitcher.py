"""GPU/CPU 3-camera RGB-D environment stitcher & WP3C binary stream codec (ROCm HIP + NumPy fallback)."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import struct
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .cpp_policy import blas_dot3_codes, cloud_kernels, cloud_threads
from .arm_fk_mask import (
    compute_arm_capsules,
    filter_points_outside_capsules_np,
    filter_points_outside_capsules_torch,
)

WP3C_MAGIC = b'WP3C'
# v1 (decode only): magic, ver, mode, flags, n_points, bmin xyz, bmax xyz, n_tris                       -> 40 B
WP3C_HEADER_FMT = '<4sBBHIffffffI'
WP3C_HEADER_BYTES = struct.calcsize(WP3C_HEADER_FMT)
# v2 (written): v1 fields + seq u32, source stamp ns u64, calibration epoch i32 (-1 unknown), dropped views u8,
# active-view bitmask u8 (1=wrist 2=tripod 4=third), reserved u16                                         -> 60 B
WP3C_V2_HEADER_FMT = '<4sBBHIffffffIIQiBBH'
WP3C_V2_HEADER_BYTES = struct.calcsize(WP3C_V2_HEADER_FMT)
WP3C_VERSION = 2
WP3C_MAX_POINTS = 120_000          # hard payload bound: 60 B + 12 B/pt -> < 1.5 MB per frame
VIEW_BITS = {'wrist': 1, 'tripod': 2, 'third': 4}
WP3C_POINT_DTYPE = np.dtype([
    ('x', '<u2'), ('y', '<u2'), ('z', '<u2'),
    ('r', 'u1'), ('g', 'u1'), ('b', 'u1'),
    ('nx', 'i1'), ('ny', 'i1'), ('conf_nz', 'u1'),
])  # 12 bytes per point

FLAG_FRAME_WORLD = 0x01


def epoch_tag(calib_epoch) -> int:
    """31-bit tag of WP3's string calibration epoch (e.g. 'abc123#r2') for the WP3C header; -1 if unknown."""
    import zlib
    if calib_epoch is None or str(calib_epoch) == '':
        return -1
    return zlib.crc32(str(calib_epoch).encode('utf-8')) & 0x7FFFFFFF


@dataclass
class StitchedEnvironment:
    pts_xyz: np.ndarray          # (N, 3) float32
    rgb_u8: np.ndarray           # (N, 3) uint8
    normals: np.ndarray          # (N, 3) float32
    conf_f32: np.ndarray         # (N,) float32 in [0, 1]
    triangles_u32: np.ndarray    # (M, 3) uint32 (empty unless mode == 'mesh')
    frame_id: str
    mode: str                    # 'splats' | 'mesh'
    backend: str
    latency_ms: float
    per_view_counts: dict[str, int]
    masked_robot_points: int
    workspace_count: int = 0  # prefix of the splat arrays before the context tier


def _pack_header(mode_id, flags, n, bmin, bmax, n_tris, seq, stamp_ns, calib_epoch, per_view) -> bytes:
    active = 0
    dropped = 0
    for role, bit in VIEW_BITS.items():
        if (per_view or {}).get(role, 0) > 0:
            active |= bit
        elif role in (per_view or {}):
            dropped += 1
    return struct.pack(
        WP3C_V2_HEADER_FMT, WP3C_MAGIC, WP3C_VERSION, mode_id, flags, n,
        float(bmin[0]), float(bmin[1]), float(bmin[2]), float(bmax[0]), float(bmax[1]), float(bmax[2]),
        n_tris, int(seq) & 0xFFFFFFFF, int(stamp_ns) & 0xFFFFFFFFFFFFFFFF,
        int(calib_epoch) if calib_epoch is not None else -1, dropped, active, 0,
    )


def encode_wp3c_binary(env: StitchedEnvironment, *, seq: int = 0, stamp_ns: int = 0,
                       calib_epoch: int | None = None) -> bytes:
    """Quantize stitched point cloud / surface mesh into a WP3C v2 frame (60 B header + 12 B/pt [+ 12 B/tri]).

    Quantisation: uint16 per axis over the frame's own [bmin, bmax] box (resolution = span / 65535, e.g. 13 um over
    0.84 m), normals int8 x/y + sign of z, 7-bit confidence. Points beyond WP3C_MAX_POINTS are decimated."""
    pts = np.asarray(env.pts_xyz, dtype=np.float32)
    keep = None
    if len(pts) > WP3C_MAX_POINTS:
        keep = np.linspace(0, len(pts) - 1, WP3C_MAX_POINTS).astype(np.int64)
        pts = pts[keep]
    n = int(len(pts))
    mode_id = 1 if env.mode == 'mesh' and len(env.triangles_u32) > 0 and keep is None else 0
    flags = FLAG_FRAME_WORLD if env.frame_id == 'world' else 0
    tris = np.asarray(env.triangles_u32, dtype=np.uint32).reshape(-1, 3) if mode_id == 1 else np.zeros((0, 3), dtype=np.uint32)
    n_tris = int(len(tris))
    hdr_args = dict(seq=seq, stamp_ns=stamp_ns, calib_epoch=calib_epoch, per_view=env.per_view_counts)

    if n == 0:
        return _pack_header(mode_id, flags, 0, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 0, **hdr_args)

    ck = cloud_kernels() if keep is None and mode_id == 0 else None
    if ck is not None:
        bmin, bmax, rec_u8 = ck.encode_wp3c_records(pts, np.asarray(env.rgb_u8, np.uint8), np.asarray(env.normals, np.float32),
                                                    np.asarray(env.conf_f32, np.float32), cloud_threads())
        return _pack_header(mode_id, flags, n, bmin, bmax, n_tris, **hdr_args) + rec_u8.tobytes()
    bmin = pts.min(axis=0)
    bmax = np.maximum(pts.max(axis=0), bmin + 1e-3)
    span = bmax - bmin
    q_xyz = np.clip(np.rint((pts - bmin) / span * 65535.0), 0, 65535).astype('<u2')

    rec = np.empty(n, dtype=WP3C_POINT_DTYPE)
    rec['x'] = q_xyz[:, 0]
    rec['y'] = q_xyz[:, 1]
    rec['z'] = q_xyz[:, 2]
    sel = (lambda a: np.asarray(a)[keep]) if keep is not None else (lambda a: np.asarray(a))
    rgb = sel(env.rgb_u8).astype(np.uint8)
    rec['r'] = rgb[:, 0]
    rec['g'] = rgb[:, 1]
    rec['b'] = rgb[:, 2]
    nrm = sel(env.normals).astype(np.float32)
    rec['nx'] = np.clip(np.rint(nrm[:, 0] * 127.0), -127, 127).astype(np.int8)
    rec['ny'] = np.clip(np.rint(nrm[:, 1] * 127.0), -127, 127).astype(np.int8)
    # Pack sign of nz into MSB (0x80) and 7-bit confidence [0..127] into lower 7 bits
    conf7 = np.clip(np.rint(sel(env.conf_f32).astype(np.float32) * 127.0), 0, 127).astype(np.uint8)
    nz_sign = np.where(nrm[:, 2] < 0.0, np.uint8(0x80), np.uint8(0))
    rec['conf_nz'] = conf7 | nz_sign

    hdr = _pack_header(mode_id, flags, n, bmin, bmax, n_tris, **hdr_args)
    if n_tris > 0:
        return hdr + rec.tobytes() + tris.astype('<u4').tobytes()
    return hdr + rec.tobytes()


def decode_wp3c_binary(payload: bytes) -> dict[str, Any]:
    """Decode WP3C binary packet back to float32 XYZ, uint8 RGB, float32 normals, and triangles."""
    if len(payload) < WP3C_HEADER_BYTES:
        raise ValueError('Truncated WP3C header')
    if payload[:4] != WP3C_MAGIC:
        raise ValueError(f'Bad WP3C magic: {payload[:4]!r}')
    ver = payload[4]
    meta = {'seq': None, 'stamp_ns': None, 'calib_epoch': None, 'dropped_views': None, 'active_views': None}
    if ver >= 2:
        if len(payload) < WP3C_V2_HEADER_BYTES:
            raise ValueError('Truncated WP3C v2 header')
        (_, ver, mode_id, flags, n, x0, y0, z0, x1, y1, z1, n_tris, seq, stamp_ns, epoch, dropped, active,
         _r) = struct.unpack(WP3C_V2_HEADER_FMT, payload[:WP3C_V2_HEADER_BYTES])
        hdr_len = WP3C_V2_HEADER_BYTES
        meta = {'seq': seq, 'stamp_ns': stamp_ns, 'calib_epoch': None if epoch < 0 else epoch,
                'dropped_views': dropped, 'active_views': [r for r, b in VIEW_BITS.items() if active & b]}
    else:
        _, ver, mode_id, flags, n, x0, y0, z0, x1, y1, z1, n_tris = struct.unpack(
            WP3C_HEADER_FMT, payload[:WP3C_HEADER_BYTES])
        hdr_len = WP3C_HEADER_BYTES
    pt_end = hdr_len + n * WP3C_POINT_DTYPE.itemsize
    if len(payload) < pt_end + n_tris * 12:
        raise ValueError('Truncated WP3C payload')
    rec = np.frombuffer(payload[hdr_len:pt_end], dtype=WP3C_POINT_DTYPE)
    if n == 0:
        pts = np.zeros((0, 3), dtype=np.float32)
        rgb = np.zeros((0, 3), dtype=np.uint8)
        normals = np.zeros((0, 3), dtype=np.float32)
        conf = np.zeros((0,), dtype=np.float32)
    else:
        bmin = np.array([x0, y0, z0], dtype=np.float32)
        span = np.array([x1 - x0, y1 - y0, z1 - z0], dtype=np.float32)
        q_xyz = np.column_stack((rec['x'], rec['y'], rec['z'])).astype(np.float32)
        pts = bmin + (q_xyz / 65535.0) * span
        rgb = np.column_stack((rec['r'], rec['g'], rec['b'])).astype(np.uint8)
        nx = rec['nx'].astype(np.float32) / 127.0
        ny = rec['ny'].astype(np.float32) / 127.0
        nz_mag = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
        nz = np.where((rec['conf_nz'] & 0x80) != 0, -nz_mag, nz_mag)
        normals = np.column_stack((nx, ny, nz)).astype(np.float32)
        conf = (rec['conf_nz'] & 0x7F).astype(np.float32) / 127.0

    tris = (
        np.frombuffer(payload[pt_end: pt_end + n_tris * 12], dtype='<u4').reshape(n_tris, 3).copy()
        if n_tris > 0
        else np.zeros((0, 3), dtype=np.uint32)
    )
    return {
        'version': ver,
        **meta,
        'mode': 'mesh' if mode_id == 1 else 'splats',
        'frame_id': 'world' if (flags & FLAG_FRAME_WORLD) else 'jenga_table',
        'pts_xyz': pts,
        'rgb_u8': rgb,
        'normals': normals,
        'conf_f32': conf,
        'triangles_u32': tris,
    }


def _edge_veil_mask(d_m: np.ndarray, jump_m: float = 0.018) -> np.ndarray:
    """Suppress flying depth pixels along sharp occlusion edges (3x3 max neighbor jump)."""
    h, w = d_m.shape
    valid = (d_m > 0.14) & (d_m < 1.85) & np.isfinite(d_m)
    if h < 3 or w < 3:
        return valid
    c = d_m[1:-1, 1:-1]
    max_diff = np.maximum.reduce([
        np.abs(c - d_m[:-2, 1:-1]),
        np.abs(c - d_m[2:, 1:-1]),
        np.abs(c - d_m[1:-1, :-2]),
        np.abs(c - d_m[1:-1, 2:]),
    ])
    ok_inner = valid[1:-1, 1:-1] & (max_diff < jump_m)
    out = np.zeros_like(valid)
    out[1:-1, 1:-1] = ok_inner
    return out


class MultiViewEnvironmentStitcher:
    """Fuses wrist + tripod + third RGB-D streams into a self-masked, voxel-fused 3D environment."""

    def __init__(
        self,
        *,
        use_gpu: bool = True,
        stride: int = 2,
        voxel_roi_m: float = 0.003,
        voxel_env_m: float = 0.008,
        max_points: int = 45000,
        bounds_min: tuple[float, float, float] = (-0.28, -0.42, -0.04),
        bounds_max: tuple[float, float, float] = (0.28, 0.42, 0.55),
        roi_min: tuple[float, float, float] = (-0.18, -0.18, -0.02),
        roi_max: tuple[float, float, float] = (0.18, 0.18, 0.25),
    ) -> None:
        self.stride = max(1, int(stride))
        self.voxel_roi_m = float(voxel_roi_m)
        self.voxel_env_m = float(voxel_env_m)
        self.max_points = int(max_points)
        self.bounds_min = np.asarray(bounds_min, dtype=np.float32)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float32)
        self.roi_min = np.asarray(roi_min, dtype=np.float32)
        self.roi_max = np.asarray(roi_max, dtype=np.float32)
        # Optional detail overrides from the environment (twin.sh --pc-detail high sets these). Bounded so a typo can
        # neither starve the 15 Hz tick nor exceed the WP3C payload cap.
        _env = __import__('os').environ
        def _num(name, cast, lo, hi, cur):
            try:
                return min(hi, max(lo, cast(_env[name]))) if name in _env else cur
            except ValueError:
                return cur
        self.stride = _num('WP3_STITCH_STRIDE', int, 1, 8, self.stride)
        self.voxel_roi_m = _num('WP3_STITCH_VOXEL_ROI_MM', float, 1.0, 20.0, self.voxel_roi_m * 1000.0) / 1000.0
        self.voxel_env_m = _num('WP3_STITCH_VOXEL_ENV_MM', float, 2.0, 30.0, self.voxel_env_m * 1000.0) / 1000.0
        self.max_points = _num('WP3_STITCH_MAX_POINTS', int, 5000, WP3C_MAX_POINTS, self.max_points)

        self._torch = None
        self._device = None
        self._rays_cache: dict[str, tuple[np.ndarray, int, Any]] = {}
        self._bounds_min_t = None
        self._bounds_max_t = None
        self._roi_min_t = None
        self._roi_max_t = None
        self.backend = 'cpu_numpy'
        if use_gpu and importlib.util.find_spec('torch') is not None:
            try:
                import torch
                if torch.cuda.is_available():
                    self._torch = torch
                    self._device = torch.device('cuda')
                    self._bounds_min_t = torch.as_tensor(self.bounds_min, dtype=torch.float32, device=self._device)
                    self._bounds_max_t = torch.as_tensor(self.bounds_max, dtype=torch.float32, device=self._device)
                    self._roi_min_t = torch.as_tensor(self.roi_min, dtype=torch.float32, device=self._device)
                    self._roi_max_t = torch.as_tensor(self.roi_max, dtype=torch.float32, device=self._device)
                    hip = getattr(torch.version, 'hip', None)
                    self.backend = 'torch_rocm' if hip else 'torch_gpu'
                else:
                    self._torch = torch
                    self._device = torch.device('cpu')
                    self.backend = 'torch_cpu'
            except Exception:
                self._torch = None

    def _get_rays_torch(self, rays_f32: np.ndarray, role: str):
        s = self.stride
        cached = self._rays_cache.get(role)
        if cached is not None and cached[0] is rays_f32 and cached[1] == s:
            return cached[2]
        r_sub = np.ascontiguousarray(rays_f32[::s, ::s], dtype=np.float32)
        rt = self._torch.as_tensor(r_sub, dtype=self._torch.float32, device=self._device)
        self._rays_cache[role] = rays_f32, s, rt
        return rt

    def _extract_view_torch(self, role: str, view: Any, *, workspace_only: bool = False):
        """ROCm/GPU back-projection, 3x3 edge-veil suppression, normals, grazing weights & bounds crop."""
        if isinstance(view, Mapping):
            depth_raw, rgb_img, rays_f32 = view['depth_raw'], view['rgb_img'], view['rays_f32']
            scale = float(view.get('depth_scale_m', 0.001))
            T_tc = view.get('T_table_cam')
        else:
            depth_raw, rgb_img, rays_f32 = view.depth_raw, view.rgb_img, view.cam.rays_f32
            scale = float(view.cam.depth_scale_m)
            T_tc = view.T_table_cam
        if T_tc is None or depth_raw is None or rgb_img is None:
            return None

        torch = self._torch
        dev = self._device
        s = self.stride
        d_sub = np.ascontiguousarray(np.asarray(depth_raw)[::s, ::s])
        c_sub = np.ascontiguousarray(np.asarray(rgb_img)[::s, ::s])
        r_t = self._get_rays_torch(rays_f32, role)

        d_raw_t = torch.as_tensor(d_sub, device=dev)
        if d_raw_t.is_floating_point():
            d_m = d_raw_t.to(torch.float32)
        else:
            d_m = d_raw_t.to(torch.float32) * scale

        h, w = d_m.shape
        valid = (d_m > 0.14) & (d_m < 1.85) & torch.isfinite(d_m)
        if h >= 3 and w >= 3:
            c = d_m[1:-1, 1:-1]
            j0 = torch.abs(c - d_m[:-2, 1:-1])
            j1 = torch.abs(c - d_m[2:, 1:-1])
            j2 = torch.abs(c - d_m[1:-1, :-2])
            j3 = torch.abs(c - d_m[1:-1, 2:])
            max_j = torch.maximum(torch.maximum(j0, j1), torch.maximum(j2, j3))
            mask = torch.zeros_like(valid)
            mask[1:-1, 1:-1] = valid[1:-1, 1:-1] & (max_j < 0.018)
        else:
            mask = valid
        pts_cam = r_t * d_m.unsqueeze(-1)
        nrm_cam = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
        if h >= 3 and w >= 3:
            dx = pts_cam[1:-1, 2:] - pts_cam[1:-1, :-2]
            dy = pts_cam[2:, 1:-1] - pts_cam[:-2, 1:-1]
            cr = torch.linalg.cross(dy, dx, dim=-1)
            cr = cr / (torch.linalg.norm(cr, dim=-1, keepdim=True) + 1e-6)
            cr = torch.where(cr[:, :, 2:3] > 0.0, -cr, cr)
            nrm_cam[1:-1, 1:-1] = cr
        else:
            nrm_cam[:, :, 2] = -1.0

        cos_view = torch.clamp(-nrm_cam[:, :, 2], 0.0, 1.0)
        mask = mask & (cos_view > 0.25)
        rows = mask.reshape(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return None

        c_t = torch.as_tensor(c_sub, dtype=torch.uint8, device=dev)
        p_c = pts_cam.reshape(-1, 3).index_select(0, rows)
        n_c = nrm_cam.reshape(-1, 3).index_select(0, rows)
        rgb = c_t.reshape(-1, 3).index_select(0, rows).to(torch.float32)
        cv = cos_view.reshape(-1).index_select(0, rows)
        w_conf = cv * torch.sqrt(cv)

        T = torch.as_tensor(np.asarray(T_tc, dtype=np.float32).reshape(4, 4), device=dev)
        R_T = T[:3, :3].T
        p_t = p_c @ R_T + T[:3, 3]
        n_t = n_c @ R_T

        bmin, bmax = self._bounds_min_t, self._bounds_max_t
        if workspace_only:
            bmin = torch.maximum(bmin, self._roi_min_t)
            bmax = torch.minimum(bmax, self._roi_max_t)
        in_b = (
            (p_t[:, 0] >= bmin[0]) & (p_t[:, 0] <= bmax[0])
            & (p_t[:, 1] >= bmin[1]) & (p_t[:, 1] <= bmax[1])
            & (p_t[:, 2] >= bmin[2]) & (p_t[:, 2] <= bmax[2])
        )
        rows = in_b.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return None
        return tuple(value.index_select(0, rows) for value in (p_t, rgb, n_t, w_conf))

    def _extract_view(self, view: Any, *, workspace_only: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Back-project one ViewInput (or dict) into target-frame XYZ, RGB, normals, and grazing weights."""
        if isinstance(view, Mapping):
            depth_raw = view['depth_raw']
            rgb_img = view['rgb_img']
            rays_f32 = view['rays_f32']
            scale = float(view.get('depth_scale_m', 0.001))
            T_tc = view.get('T_table_cam')
        else:
            depth_raw = view.depth_raw
            rgb_img = view.rgb_img
            rays_f32 = view.cam.rays_f32
            scale = float(view.cam.depth_scale_m)
            T_tc = view.T_table_cam
        if T_tc is None or depth_raw is None or rgb_img is None:
            return None

        s = self.stride
        d_sub = np.asarray(depth_raw)[::s, ::s]
        d_m = d_sub.astype(np.float32) * (np.float32(scale) if np.issubdtype(d_sub.dtype, np.integer) else np.float32(1.0))
        r_sub = rays_f32[::s, ::s]
        c_sub = np.asarray(rgb_img)[::s, ::s]

        mask = _edge_veil_mask(d_m)
        if not np.any(mask):
            return None

        pts_cam = r_sub * d_m[:, :, None]
        # Finite-difference camera-frame surface normals
        h, w = d_m.shape
        nrm_cam = np.zeros((h, w, 3), dtype=np.float32)
        if h >= 3 and w >= 3:
            dx = pts_cam[1:-1, 2:] - pts_cam[1:-1, :-2]
            dy = pts_cam[2:, 1:-1] - pts_cam[:-2, 1:-1]
            cr = np.cross(dy, dx)
            norm = np.linalg.norm(cr, axis=2, keepdims=True) + 1e-6
            cr /= norm
            # Orient toward camera (-Z_cam)
            flip = cr[:, :, 2:3] > 0.0
            cr = np.where(flip, -cr, cr)
            nrm_cam[1:-1, 1:-1] = cr
        else:
            nrm_cam[:, :, 2] = -1.0

        # Grazing-angle confidence weight: cos(theta)^1.5, suppress > 75 deg grazing flying pixels
        cos_view = np.clip(-nrm_cam[:, :, 2], 0.0, 1.0)
        mask &= cos_view > 0.25
        if not np.any(mask):
            return None

        vv, uu = np.nonzero(mask)
        p_c = pts_cam[vv, uu]
        n_c = nrm_cam[vv, uu]
        rgb = c_sub[vv, uu]
        c_v = cos_view[vv, uu]
        w_conf = (c_v * np.sqrt(c_v)).astype(np.float32)

        T = np.asarray(T_tc, dtype=np.float32).reshape(4, 4)
        R = T[:3, :3]
        t = T[:3, 3]
        p_t = p_c @ R.T + t
        n_t = n_c @ R.T

        bmin = np.maximum(self.bounds_min, self.roi_min) if workspace_only else self.bounds_min
        bmax = np.minimum(self.bounds_max, self.roi_max) if workspace_only else self.bounds_max
        in_b = np.all((p_t >= bmin) & (p_t <= bmax), axis=1)
        if not np.any(in_b):
            return None
        return p_t[in_b], rgb[in_b], n_t[in_b], w_conf[in_b]

    def _voxel_fuse_tier(
        self,
        pts: np.ndarray,
        rgb: np.ndarray,
        nrm: np.ndarray,
        conf: np.ndarray,
        voxel_m: float,
        *,
        split_normals: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(pts) == 0:
            return pts, rgb, nrm, conf

        if self._torch is not None and self._device is not None and self._device.type == 'cuda':
            torch = self._torch
            dev = self._device
            pt = torch.as_tensor(pts, dtype=torch.float32, device=dev)
            rgbt = torch.as_tensor(rgb, dtype=torch.float32, device=dev)
            nrmt = torch.as_tensor(nrm, dtype=torch.float32, device=dev)
            wt = torch.as_tensor(conf, dtype=torch.float32, device=dev).clamp_min(0.05)

            q = torch.floor((pt - torch.as_tensor(self.bounds_min, device=dev)) / voxel_m).to(torch.int64)
            keys = (q[:, 0] * 1_048_576) + (q[:, 1] * 1024) + q[:, 2]
            uniq, inv = torch.unique(keys, return_inverse=True)
            m = uniq.shape[0]
            w_sum = torch.zeros(m, dtype=torch.float32, device=dev)
            w_sum.index_add_(0, inv, wt)
            inv_w = 1.0 / w_sum.clamp_min(1e-6)

            p_out = torch.zeros((m, 3), dtype=torch.float32, device=dev)
            p_out.index_add_(0, inv, pt * wt[:, None])
            p_out *= inv_w[:, None]

            c_out = torch.zeros((m, 3), dtype=torch.float32, device=dev)
            c_out.index_add_(0, inv, rgbt * wt[:, None])
            c_out = torch.clamp(c_out * inv_w[:, None], 0.0, 255.0).to(torch.uint8)

            n_out = torch.zeros((m, 3), dtype=torch.float32, device=dev)
            n_out.index_add_(0, inv, nrmt * wt[:, None])
            n_out = n_out / torch.linalg.norm(n_out, dim=1, keepdim=True).clamp_min(1e-6)

            cf_out = torch.clamp(w_sum / 2.0, 0.1, 1.0)
            return p_out.cpu().numpy(), c_out.cpu().numpy(), n_out.cpu().numpy(), cf_out.cpu().numpy()

        # Vectorized NumPy CPU voxel fusion
        q = np.floor((pts - self.bounds_min) / voxel_m).astype(np.int64)
        keys = (q[:, 0] * 1_048_576) + (q[:, 1] * 1024) + q[:, 2]
        if split_normals:
            axis = np.abs(nrm).argmax(axis=1, keepdims=True)
            negative = np.take_along_axis(nrm, axis, axis=1)[:, 0] < 0
            keys = keys * 6 + axis[:, 0] * 2 + negative
        _, inv = np.unique(keys, return_inverse=True)
        m = int(inv.max()) + 1
        w = np.maximum(conf, 0.05)
        w_sum = np.bincount(inv, weights=w, minlength=m).astype(np.float32)
        inv_w = 1.0 / np.maximum(w_sum, 1e-6)

        p_out = np.column_stack([
            np.bincount(inv, weights=pts[:, j] * w, minlength=m) for j in range(3)
        ]).astype(np.float32) * inv_w[:, None]
        rgb_f = rgb.astype(np.float32)
        c_out = np.clip(
            np.column_stack([np.bincount(inv, weights=rgb_f[:, j] * w, minlength=m) for j in range(3)]) * inv_w[:, None],
            0.0, 255.0,
        ).astype(np.uint8)
        n_out = np.column_stack([
            np.bincount(inv, weights=nrm[:, j] * w, minlength=m) for j in range(3)
        ]).astype(np.float32)
        n_out /= np.maximum(np.linalg.norm(n_out, axis=1, keepdims=True), 1e-6)
        cf_out = np.clip(w_sum * 0.5, 0.1, 1.0).astype(np.float32)
        return p_out, c_out, n_out, cf_out

    def _build_surface_mesh(
        self,
        pts: np.ndarray,
        rgb: np.ndarray,
        nrm: np.ndarray,
        conf: np.ndarray,
        grid_step_m: float = 0.004,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert fused points into a 2.5D tabletop grid mesh (triangles skip steep > 35 mm steps)."""
        if len(pts) < 16:
            return pts, rgb, nrm, conf, np.zeros((0, 3), dtype=np.uint32)
        x0, y0 = float(self.bounds_min[0]), float(self.bounds_min[1])
        x1, y1 = float(self.bounds_max[0]), float(self.bounds_max[1])
        nx = max(4, int(math.ceil((x1 - x0) / grid_step_m)))
        ny = max(4, int(math.ceil((y1 - y0) / grid_step_m)))
        ix = np.clip(np.floor((pts[:, 0] - x0) / grid_step_m).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor((pts[:, 1] - y0) / grid_step_m).astype(np.int32), 0, ny - 1)
        cell = iy * nx + ix

        # Vectorized highest-z sample selection per 2.5D XY grid cell
        order = np.argsort(-pts[:, 2])
        _, first_idx = np.unique(cell[order], return_index=True)
        sel = order[first_idx]
        v_pts = np.ascontiguousarray(pts[sel], dtype=np.float32)
        v_rgb = np.ascontiguousarray(rgb[sel], dtype=np.uint8)
        v_nrm = np.ascontiguousarray(nrm[sel], dtype=np.float32)
        v_cnf = np.ascontiguousarray(conf[sel], dtype=np.float32)
        grid_vid = np.full((ny, nx), -1, dtype=np.int32)
        grid_vid[iy[sel], ix[sel]] = np.arange(len(sel), dtype=np.int32)

        a = grid_vid[:-1, :-1]
        b = grid_vid[:-1, 1:]
        c = grid_vid[1:, :-1]
        d = grid_vid[1:, 1:]
        tris = []
        for p0, p1, p2 in ((a, b, c), (b, d, c)):
            valid = (p0 >= 0) & (p1 >= 0) & (p2 >= 0)
            if not np.any(valid):
                continue
            i0, i1, i2 = p0[valid], p1[valid], p2[valid]
            z0, z1, z2 = v_pts[i0, 2], v_pts[i1, 2], v_pts[i2, 2]
            dz = np.maximum.reduce([np.abs(z0 - z1), np.abs(z1 - z2), np.abs(z0 - z2)])
            ok = dz < 0.035
            if np.any(ok):
                tris.append(np.column_stack((i0[ok], i1[ok], i2[ok])).astype(np.uint32))
        tri_arr = np.vstack(tris) if tris else np.zeros((0, 3), dtype=np.uint32)
        return v_pts, v_rgb, v_nrm, v_cnf, tri_arr

    def _voxel_fuse_tier_torch(self, pt, rgbt, nrmt, wt, voxel_m: float, *, split_normals: bool = False):
        torch = self._torch
        dev = self._device
        if pt.shape[0] == 0:
            return pt, rgbt.to(torch.uint8), nrmt, wt
        q = torch.floor((pt - self._bounds_min_t) / voxel_m).to(torch.int64)
        keys = (q[:, 0] * 1_048_576) + (q[:, 1] * 1024) + q[:, 2]
        if split_normals:
            axis = nrmt.abs().argmax(dim=1, keepdim=True)
            negative = nrmt.gather(1, axis).squeeze(1) < 0
            keys = keys * 6 + axis.squeeze(1) * 2 + negative
        uniq, inv = torch.unique(keys, return_inverse=True)
        m = uniq.shape[0]
        wt_c = wt.clamp_min(0.05)
        w_sum = torch.zeros(m, dtype=torch.float32, device=dev)
        w_sum.index_add_(0, inv, wt_c)
        inv_w = 1.0 / w_sum.clamp_min(1e-6)

        p_out = torch.zeros((m, 3), dtype=torch.float32, device=dev)
        p_out.index_add_(0, inv, pt * wt_c[:, None])
        p_out *= inv_w[:, None]

        c_out = torch.zeros((m, 3), dtype=torch.float32, device=dev)
        c_out.index_add_(0, inv, rgbt * wt_c[:, None])
        c_out = torch.clamp(c_out * inv_w[:, None], 0.0, 255.0).to(torch.uint8)

        n_out = torch.zeros((m, 3), dtype=torch.float32, device=dev)
        n_out.index_add_(0, inv, nrmt * wt_c[:, None])
        n_out = n_out / torch.linalg.norm(n_out, dim=1, keepdim=True).clamp_min(1e-6)
        cf_out = torch.clamp(w_sum * 0.5, 0.1, 1.0)
        return p_out, c_out, n_out, cf_out

    def stitch(
        self,
        views: Mapping[str, Any],
        *,
        q6: Sequence[float] | None = None,
        drive_joint: float = 0.0,
        T_frame_world: np.ndarray | None = None,
        frame_id: str = 'jenga_table',
        mode: str = 'splats',
        include_background: bool = True,
        split_normals: bool = False,
        batch_readback: bool = False,
        workspace_point_limit: int | None = None,
        background_point_limit: int | None = None,
    ) -> StitchedEnvironment:
        t0 = time.perf_counter()
        all_pts, all_rgb, all_nrm, all_conf = [], [], [], []
        per_view: dict[str, int] = {}
        on_gpu = self._torch is not None and self._device is not None and self._device.type == 'cuda'
        ck = None if on_gpu else cloud_kernels()
        if ck is not None:
            return self._stitch_cpp(ck, views, t0, q6=q6, drive_joint=drive_joint, T_frame_world=T_frame_world,
                                    frame_id=frame_id, mode=mode, include_background=include_background,
                                    split_normals=split_normals, workspace_point_limit=workspace_point_limit,
                                    background_point_limit=background_point_limit)

        for role, v in views.items():
            if v is None:
                continue
            ext = (self._extract_view_torch(role, v, workspace_only=not include_background) if on_gpu else
                   self._extract_view(v, workspace_only=not include_background))
            if ext is None:
                per_view[role] = 0
                continue
            p, c, n, w = ext
            per_view[role] = int(len(p))
            all_pts.append(p)
            all_rgb.append(c)
            all_nrm.append(n)
            all_conf.append(w)

        if not all_pts:
            return StitchedEnvironment(
                pts_xyz=np.zeros((0, 3), dtype=np.float32),
                rgb_u8=np.zeros((0, 3), dtype=np.uint8),
                normals=np.zeros((0, 3), dtype=np.float32),
                conf_f32=np.zeros((0,), dtype=np.float32),
                triangles_u32=np.zeros((0, 3), dtype=np.uint32),
                frame_id=frame_id,
                mode=mode,
                backend=self.backend,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                per_view_counts=per_view,
                masked_robot_points=0,
            )

        capsules = compute_arm_capsules(q6, T_target_world=T_frame_world, drive_joint=drive_joint)
        masked_count = 0

        if on_gpu:
            torch = self._torch
            pt_t = torch.cat(all_pts, dim=0)
            rgb_t = torch.cat(all_rgb, dim=0)
            nrm_t = torch.cat(all_nrm, dim=0)
            conf_t = torch.cat(all_conf, dim=0)
            if capsules:
                keep_t = filter_points_outside_capsules_torch(pt_t, capsules)
                rows = keep_t.nonzero(as_tuple=True)[0]
                masked_count = len(pt_t) - rows.numel()
                pt_t, rgb_t, nrm_t, conf_t = (value.index_select(0, rows) for value in (pt_t, rgb_t, nrm_t, conf_t))
            if pt_t.shape[0] == 0:
                pts_f = np.zeros((0, 3), dtype=np.float32)
                rgb_f = np.zeros((0, 3), dtype=np.uint8)
                nrm_f = np.zeros((0, 3), dtype=np.float32)
                cnf_f = np.zeros((0,), dtype=np.float32)
            else:
                points = (pt_t, rgb_t, nrm_t, conf_t)
                workspace = points
                if include_background:
                    in_roi = torch.all((pt_t >= self._roi_min_t) & (pt_t <= self._roi_max_t), dim=1)
                    rows = in_roi.nonzero(as_tuple=True)[0]
                    workspace = tuple(value.index_select(0, rows) for value in points)
                layers = self._voxel_fuse_tier_torch(*workspace, self.voxel_roi_m, split_normals=split_normals)
                layers = _sample_points(layers, workspace_point_limit, torch=torch)
                n_roi_pts = len(layers[0])
                if include_background:
                    rows = (~in_roi).nonzero(as_tuple=True)[0]
                    outside = tuple(value.index_select(0, rows) for value in points)
                    background = self._voxel_fuse_tier_torch(*outside, self.voxel_env_m)
                    background = _sample_points(background, background_point_limit, torch=torch)
                    layers = tuple(torch.cat((live, static), dim=0) for live, static in zip(layers, background))
                if batch_readback:
                    pts_f, rgb_f, nrm_f, cnf_f = _readback_cloud_tensors(torch, layers)
                else:
                    pts_f, rgb_f, nrm_f, cnf_f = (value.cpu().numpy() for value in layers)
        else:
            pts = np.vstack(all_pts)
            rgb = np.vstack(all_rgb)
            nrm = np.vstack(all_nrm)
            conf = np.concatenate(all_conf)

            # Robot self-masking (removes moving manipulator links & gripper from stitched point cloud)
            if capsules:
                keep = filter_points_outside_capsules_np(pts, capsules)
                masked_count = int(len(pts) - np.count_nonzero(keep))
                pts, rgb, nrm, conf = pts[keep], rgb[keep], nrm[keep], conf[keep]

            if len(pts) == 0:
                return StitchedEnvironment(
                    pts_xyz=pts, rgb_u8=rgb, normals=nrm, conf_f32=conf,
                    triangles_u32=np.zeros((0, 3), dtype=np.uint32),
                    frame_id=frame_id, mode=mode, backend=self.backend,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    per_view_counts=per_view, masked_robot_points=masked_count,
                )

            points = (pts, rgb, nrm, conf)
            workspace = points
            if include_background:
                in_roi = np.all((pts >= self.roi_min) & (pts <= self.roi_max), axis=1)
                workspace = tuple(value[in_roi] for value in points)
            layers = self._voxel_fuse_tier(
                *workspace, self.voxel_roi_m, split_normals=split_normals,
            )
            layers = _sample_points(layers, workspace_point_limit)
            n_roi_pts = len(layers[0])
            if include_background:
                outside = tuple(value[~in_roi] for value in points)
                background = self._voxel_fuse_tier(*outside, self.voxel_env_m)
                background = _sample_points(background, background_point_limit)
                layers = tuple(np.concatenate((live, static)) for live, static in zip(layers, background))
            pts_f, rgb_f, nrm_f, cnf_f = layers

        return self._finish(pts_f, rgb_f, nrm_f, cnf_f, n_roi_pts, t0, frame_id=frame_id, mode=mode,
                            per_view=per_view, masked_count=masked_count)

    def _stitch_cpp(self, ck, views, t0, *, q6, drive_joint, T_frame_world, frame_id, mode, include_background,
                    split_normals, workspace_point_limit, background_point_limit) -> StitchedEnvironment:
        """Lever 4: the CPU path above in one multi-core C++ call (cpp/wp3_cloud_kernels.cpp)."""
        per_view: dict[str, int] = {}
        items = []
        for role, v in views.items():
            if v is None:
                continue
            if isinstance(v, Mapping):
                d = {'depth_raw': v['depth_raw'], 'rgb_img': v['rgb_img'], 'rays_f32': v['rays_f32'],
                     'depth_scale_m': float(v.get('depth_scale_m', 0.001)), 'T_table_cam': v.get('T_table_cam')}
            else:
                d = {'depth_raw': v.depth_raw, 'rgb_img': v.rgb_img, 'rays_f32': v.cam.rays_f32,
                     'depth_scale_m': float(v.cam.depth_scale_m), 'T_table_cam': v.T_table_cam}
            if d['T_table_cam'] is None or d['depth_raw'] is None or d['rgb_img'] is None:
                per_view[role] = 0
                continue
            items.append((role, d))
        caps = []
        for a, b, r in compute_arm_capsules(q6, T_target_world=T_frame_world, drive_joint=drive_joint):
            a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
            ab = b32 - a32
            caps.append((a32.tolist(), b32.tolist(), float(np.dot(ab, ab)), float(r)))
        if not items:
            return self._finish(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros((0, 3), np.float32),
                                np.zeros((0,), np.float32), 0, t0, frame_id=frame_id, mode=mode, per_view=per_view,
                                masked_count=0)
        tup = lambda a: (float(a[0]), float(a[1]), float(a[2]))  # noqa: E731
        pts_f, rgb_f, nrm_f, cnf_f, n_roi_pts, pv, masked, self.last_cpp_timing = ck.stitch_cloud(
            items, caps, tup(self.bounds_min), tup(self.bounds_max), tup(self.roi_min), tup(self.roi_max),
            int(self.stride), float(self.voxel_roi_m), float(self.voxel_env_m), bool(include_background),
            bool(split_normals), -1 if workspace_point_limit is None else int(workspace_point_limit),
            -1 if background_point_limit is None else int(background_point_limit), cloud_threads(),
            *blas_dot3_codes(),
        )
        per_view.update(pv)
        if not any(pv.values()):
            masked = 0     # NumPy path: no extracted view -> early return with masked_robot_points=0
        return self._finish(pts_f, rgb_f, nrm_f, cnf_f, int(n_roi_pts), t0, frame_id=frame_id, mode=mode,
                            per_view=per_view, masked_count=int(masked))

    def _finish(self, pts_f, rgb_f, nrm_f, cnf_f, n_roi_pts, t0, *, frame_id, mode, per_view, masked_count):
        if len(pts_f) > self.max_points:
            # 4 Dec 2026 (twin lab): the point budget goes to the workspace first (fine ROI voxels kept whole), the
            # coarse environment fills what is left; before, both were thinned evenly, blurring the workspace.
            n_env_pts = len(pts_f) - n_roi_pts
            roi_cap = self.max_points if n_env_pts == 0 else int(0.8 * self.max_points)   # env keeps >= 20 %
            roi_idx = np.arange(n_roi_pts)
            if n_roi_pts > roi_cap:
                roi_idx = roi_idx[::max(1, -(-n_roi_pts // roi_cap))][:roi_cap]
            room = self.max_points - len(roi_idx)
            env_idx = np.arange(n_roi_pts, len(pts_f))
            if room <= 0:
                env_idx = env_idx[:0]
            elif n_env_pts > room:
                env_idx = env_idx[::max(1, -(-n_env_pts // room))][:room]
            keep = np.concatenate([roi_idx, env_idx])
            pts_f, rgb_f, nrm_f, cnf_f = pts_f[keep], rgb_f[keep], nrm_f[keep], cnf_f[keep]
            n_roi_pts = len(roi_idx)

        tris = np.zeros((0, 3), dtype=np.uint32)
        if mode == 'mesh':
            pts_f, rgb_f, nrm_f, cnf_f, tris = self._build_surface_mesh(pts_f, rgb_f, nrm_f, cnf_f)

        return StitchedEnvironment(
            pts_xyz=np.ascontiguousarray(pts_f, dtype=np.float32),
            rgb_u8=np.ascontiguousarray(rgb_f, dtype=np.uint8),
            normals=np.ascontiguousarray(nrm_f, dtype=np.float32),
            conf_f32=np.ascontiguousarray(cnf_f, dtype=np.float32),
            triangles_u32=tris,
            frame_id=frame_id,
            mode=mode,
            backend=self.backend,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            per_view_counts=per_view,
            masked_robot_points=masked_count,
            workspace_count=n_roi_pts if mode == 'splats' else 0,
        )


def _sample_points(arrays, limit, *, torch=None):
    if limit is None or len(arrays[0]) <= limit:
        return arrays
    if limit <= 0:
        return tuple(value[:0] for value in arrays)
    if torch is not None:
        indices = torch.arange(limit, device=arrays[0].device) * len(arrays[0]) // limit
        return tuple(value.index_select(0, indices) for value in arrays)
    indices = np.arange(limit, dtype=np.int64) * len(arrays[0]) // limit
    return tuple(value[indices] for value in arrays)


def _readback_cloud_tensors(torch, tensors):
    """Read one contiguous byte buffer, then expose arrays in their original dtypes."""
    # Keep all float arrays aligned by putting the RGB bytes last.
    order = (0, 2, 3, 1)
    dtypes = (np.float32, np.uint8, np.float32, np.float32)
    byte_arrays = [tensors[index].contiguous().view(torch.uint8).reshape(-1) for index in order]
    host = torch.cat(byte_arrays).cpu().numpy()
    offset = 0
    result = [None] * len(tensors)
    for index, byte_array in zip(order, byte_arrays):
        end = offset + byte_array.numel()
        result[index] = host[offset:end].view(dtypes[index]).reshape(tuple(tensors[index].shape))
        offset = end
    return tuple(result)


class AsyncStitchWorker:
    """Latest-frame-only background stitcher: the 15 Hz perception tick hands views over and never waits.

    submit() replaces any unprocessed job (counted in `dropped`); poll() returns the newest finished packet once."""

    def __init__(self, stitcher: MultiViewEnvironmentStitcher) -> None:
        import threading
        self.stitcher = stitcher
        self._lock = threading.Lock()
        self._job = None
        self._result = None
        self._ev = threading.Event()
        self._stop = threading.Event()
        self.dropped = 0
        self.done = 0
        self._thr = threading.Thread(target=self._loop, name='wp3_async_stitcher', daemon=True)
        self._thr.start()

    def submit(self, views, *, seq, stamp_ns, calib_epoch, **kw) -> None:
        with self._lock:
            if self._job is not None:
                self.dropped += 1
            self._job = (views, seq, stamp_ns, calib_epoch, kw)
        self._ev.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._ev.wait(timeout=0.1):
                continue
            self._ev.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                continue
            views, seq, stamp_ns, epoch, kw = job
            env = self.stitcher.stitch(views, **kw)
            pkt = encode_wp3c_binary(env, seq=seq, stamp_ns=stamp_ns, calib_epoch=epoch)
            with self._lock:
                self._result = (env, pkt, seq, stamp_ns)
                self.done += 1

    def poll(self):
        with self._lock:
            res, self._result = self._result, None
        return res

    def stop(self) -> None:
        self._stop.set()
        self._ev.set()
        if self._thr.is_alive():
            self._thr.join(timeout=0.5)


import math  # noqa: E402
