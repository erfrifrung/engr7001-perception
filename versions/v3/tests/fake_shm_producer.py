"""Test-only Python stand-in for wp3_cpp_ingest: writes the layout ``ShmIngestClient`` reads (offsets in header).

Always use a unique test-only segment name. ``close()`` unlinks it.
"""
from __future__ import annotations

import mmap
import os
import struct
import time

import numpy as np

from wp3_live.shm_ingest_client import (_CINFO_FMT, _GYRO_FMT, _HDR_FMT, _HDR_SIZE, _JOINT_RING, _GYRO_RING,
                                        _LAYOUT_VERSION, _MAGIC, _MAX_CAMS, _MAX_JOINTS, _NUM_SLOTS, _ROLE_TO_IDX,
                                        _SLOT_META_FMT)


def _al(x: int, a: int = 64) -> int:
    return (x + a - 1) // a * a


class FakeIngestProducer:
    def __init__(self, name: str, width: int, height: int, *, directory=None) -> None:
        basename = name.lstrip("/")
        if not basename.startswith("wp3_test_async_") or "/" in basename:
            raise ValueError("Expected a unique test-only segment name")
        self.name = "/" + basename
        self.path = os.path.join(directory or "/dev/shm", basename)
        self.w, self.h = width, height
        self.off_rgb_data = 128
        self.stride_rgb = _al(self.off_rgb_data + width * height * 3)
        self.off_depth_data = 128
        self.stride_depth = _al(self.off_depth_data + width * height * 2)
        self.off_cam_cinfo = 0
        self.off_cam_rgb = 512
        self.off_cam_depth = self.off_cam_rgb + _NUM_SLOTS * self.stride_rgb
        self.stride_cam = _al(self.off_cam_depth + _NUM_SLOTS * self.stride_depth, 4096)
        self.off_cams = 4096
        self.stride_joint = 32 + _MAX_JOINTS * 32 + 2 * _MAX_JOINTS * 8
        self.off_joints = self.off_cams + _MAX_CAMS * self.stride_cam
        self.stride_gyro = 64
        self.off_gyro = self.off_joints + _JOINT_RING * self.stride_joint
        self.total = _al(self.off_gyro + _GYRO_RING * self.stride_gyro, 4096)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
        os.ftruncate(fd, self.total)
        self.mm = mmap.mmap(fd, self.total)
        os.close(fd)
        self.gen = 1
        self.gseq = 0
        self.slot_seq: dict[tuple, int] = {}
        self.next_slot: dict[tuple, int] = {}
        self.jidx = 0
        self.jseq = [0] * _JOINT_RING
        self._write_header()

    def _write_header(self) -> None:
        struct.pack_into(_HDR_FMT, self.mm, 0, _MAGIC, _LAYOUT_VERSION, _HDR_SIZE, 0, self.total, os.getpid(),
                         self.gen, 1, 0, self.gseq, time.monotonic_ns(), self.jidx, 0,
                         self.off_cams, self.stride_cam, self.off_cam_cinfo, self.off_cam_rgb, self.stride_rgb,
                         self.off_rgb_data, self.off_cam_depth, self.stride_depth, self.off_depth_data,
                         self.off_joints, self.stride_joint, self.off_gyro, self.stride_gyro)

    def heartbeat(self) -> None:
        self._write_header()

    def set_camera_info(self, role: str, K: np.ndarray, frame_id: str) -> None:
        base = self.off_cams + _ROLE_TO_IDX[role] * self.stride_cam + self.off_cam_cinfo
        K = np.asarray(K, dtype=np.float64).reshape(-1)
        struct.pack_into(_CINFO_FMT, self.mm, base, 2, 1, self.w, self.h, 0, *K.tolist(), *([0.0] * 8),
                         frame_id.encode())

    def _write_slot(self, cam: int, kind: str, stamp_ns: int, arr: np.ndarray, enc: int, step: int) -> int:
        key = (cam, kind)
        s_i = self.next_slot.get(key, 0)
        self.next_slot[key] = (s_i + 1) % _NUM_SLOTS
        base = self.off_cams + cam * self.stride_cam + (self.off_cam_rgb if kind == "rgb" else self.off_cam_depth)
        off = base + s_i * (self.stride_rgb if kind == "rgb" else self.stride_depth)
        data_off = self.off_rgb_data if kind == "rgb" else self.off_depth_data
        seq = self.slot_seq.get((cam, kind, s_i), 0)
        struct.pack_into("<Q", self.mm, off, seq + 1)                  # odd = writing
        raw = np.ascontiguousarray(arr).tobytes()
        self.mm[off + data_off: off + data_off + len(raw)] = raw
        struct.pack_into(_SLOT_META_FMT, self.mm, off, seq + 1, stamp_ns, stamp_ns + 2_000_000, time.monotonic_ns(),
                         self.w, self.h, step, len(raw), enc, 0, b"frame")
        struct.pack_into("<Q", self.mm, off, seq + 2)
        self.slot_seq[(cam, kind, s_i)] = seq + 2
        return s_i

    def publish(self, role: str, rgb: np.ndarray, depth: np.ndarray, stamp_ns: int) -> None:
        cam = _ROLE_TO_IDX[role]
        self._write_slot(cam, "rgb", stamp_ns, rgb.astype(np.uint8), 1, self.w * 3)
        self._write_slot(cam, "depth", stamp_ns, depth.astype(np.uint16), 3, self.w * 2)
        self.gseq += 1
        self._write_header()

    def push_joint_state(self, stamp_ns: int, q6) -> None:
        idx = self.jidx % _JOINT_RING
        off = self.off_joints + idx * self.stride_joint
        seq = self.jseq[idx]
        struct.pack_into("<Q", self.mm, off, seq + 1)
        names = [f"joint{i + 1}" for i in range(6)]
        struct.pack_into("<qqI", self.mm, off + 8, stamp_ns, stamp_ns, 6)
        for k, n in enumerate(names):
            self.mm[off + 32 + k * 32: off + 32 + k * 32 + len(n)] = n.encode()
        struct.pack_into("<6d", self.mm, off + 32 + _MAX_JOINTS * 32, *[float(v) for v in q6])
        struct.pack_into("<Q", self.mm, off, seq + 2)
        self.jseq[idx] = seq + 2
        self.jidx += 1
        self._write_header()

    def close(self) -> None:
        try:
            self.mm.close()
        finally:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
