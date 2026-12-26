"""Lock-free POSIX Shared Memory reader for the native C++ wp3_cpp_ingest daemon.

Safety & correctness guarantees:
- Validates magic ("WP3I"), layout_version == 1, total_bytes, ready == 1, and CLOCK_MONOTONIC heartbeat.
- Detects producer restarts immediately via ``producer_generation`` changes.
- Copies out payload bytes and verifies ``seq_before == seq_after`` and ``(seq & 1) == 0`` (bounded retries,
  drops instead of spinning, never retains a raw SHM memoryview after returning).
- Preserves exact original ROS header ``stamp_ns`` and receipt ``rx_ns`` (never refreshes age on SHM read).
"""
from __future__ import annotations

import mmap
import os
import struct
import time
from typing import Any, Iterator

import numpy as np

from .geometry_cache import CameraModel

_MAGIC = 0x57503349
_LAYOUT_VERSION = 1
_MAX_CAMS = 3
_NUM_SLOTS = 4
_JOINT_RING = 64
_GYRO_RING = 64
_MAX_JOINTS = 16

_ENC_MAP = {
    1: "rgb8",
    2: "bgr8",
    3: "16UC1",
    4: "32FC1",
}

_ROLE_TO_IDX = {"wrist": 0, "side": 1, "tripod": 1, "third": 2}

# ShmHeader layout matches wp3_ingest_shm.hpp exactly (all little-endian x86_64/arm64)
# uint32 magic, layout_version, header_bytes, _pad0
# uint64 total_bytes, producer_pid, producer_generation
# uint32 ready, _pad1
# uint64 global_frame_seq; int64 producer_heartbeat_mono_ns; uint64 joint_write_idx, gyro_write_idx
# 13x uint64 offsets/strides
_HDR_FMT = "<IIIIQQQIIQqQQ13Q"
_HDR_SIZE = struct.calcsize(_HDR_FMT)

# RgbSlot / DepthSlot metadata prefix (before frame_id[64] and data[]):
# uint64 seq, int64 stamp_ns, rx_ns, rx_mono_ns, uint32 width, height, step, data_bytes, encoding_code, _pad0
_SLOT_META_FMT = "<QqqqIIIIII64s"
_SLOT_META_SIZE = struct.calcsize(_SLOT_META_FMT)

# CameraInfoSlot: uint64 seq, uint32 valid, width, height, _pad0, 9x double K, 8x double D, 64s frame_id
_CINFO_FMT = "<QIIII9d8d64s"
_CINFO_SIZE = struct.calcsize(_CINFO_FMT)

# GyroSlot: uint64 seq, int64 stamp_ns, rx_ns, 3x double wx, wy, wz
_GYRO_FMT = "<Qqq3d"
_GYRO_SIZE = struct.calcsize(_GYRO_FMT)


def default_shm_name() -> str:
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return f"/wp3_ingest_v1_d{dom}"


def _decode_cstr(raw: bytes) -> str:
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("utf-8", errors="ignore")


class ShmIngestClient:
    """Read-only POSIX SHM consumer for ``wp3_cpp_ingest_node``."""

    def __init__(self, shm_name: str = "", heartbeat_timeout_s: float = 1.5, max_retries: int = 3) -> None:
        name = shm_name.strip() if shm_name else default_shm_name()
        if not name.startswith("/"):
            name = "/" + name
        self.shm_name = name
        self.shm_path = f"/dev/shm{name}"
        self.heartbeat_timeout_ns = int(heartbeat_timeout_s * 1e9)
        self.max_retries = max(1, int(max_retries))

        self._fd: int = -1
        self._mm: mmap.mmap | None = None
        self._offsets: dict[str, int] = {}
        self._producer_generation: int = 0
        self._producer_pid: int = 0

        # Track last consumed cursors & stats
        self._last_joint_seq_seen: dict[int, int] = {}
        self._last_gyro_seq_seen: dict[int, int] = {}
        self._cam_models: dict[int, tuple[int, CameraModel]] = {}
        self._retired: list[tuple[int, mmap.mmap]] = []
        self.torn_retries: int = 0
        self.torn_drops: int = 0
        self.generation_changes: int = 0

    @property
    def is_connected(self) -> bool:
        return self._mm is not None

    @property
    def producer_generation(self) -> int:
        return self._producer_generation

    def close(self) -> None:
        for fd, mm in self._retired:
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass
        self._retired.clear()
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = -1

    def connect(self) -> bool:
        """Attach to /dev/shm segment if ready and header-valid. Non-blocking."""
        if not os.path.exists(self.shm_path):
            return False
        try:
            st = os.stat(self.shm_path)
            if st.st_size < _HDR_SIZE:
                return False
            fd = os.open(self.shm_path, os.O_RDONLY)
            mm = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_READ)
        except OSError:
            return False

        vals = struct.unpack_from(_HDR_FMT, mm, 0)
        magic, ver, hdr_b, _, total_b, pid, gen, ready = vals[:8]
        if magic != _MAGIC or ver != _LAYOUT_VERSION or total_b > st.st_size or ready != 1:
            mm.close()
            os.close(fd)
            return False

        # 11 Dec: on a producer restart keep the old mapping alive until close(). Another thread (the node's
        # wake-up watcher, the health publisher) may be reading it right now; closing it under them raised
        # "mmap closed or invalid" and killed that thread. The old mapping is the same /dev/shm object anyway.
        if self._mm is not None:
            self._retired.append((self._fd, self._mm))
            while len(self._retired) > 4:     # bounded: free the oldest fd (its mapping is closed by GC)
                old_fd, _ = self._retired.pop(0)
                try:
                    os.close(old_fd)
                except OSError:
                    pass
        self._fd = fd
        self._mm = mm
        self._producer_pid = int(pid)
        if self._producer_generation and self._producer_generation != int(gen):
            self.generation_changes += 1
        self._producer_generation = int(gen)
        off_names = (
            "off_cams", "stride_cam", "off_cam_cinfo",
            "off_cam_rgb", "stride_rgb", "off_rgb_data",
            "off_cam_depth", "stride_depth", "off_depth_data",
            "off_joints", "stride_joint", "off_gyro", "stride_gyro",
        )
        self._offsets = dict(zip(off_names, vals[13:26]))
        self._cam_models.clear()
        self._last_joint_seq_seen.clear()
        self._last_gyro_seq_seen.clear()
        return True

    def check_health(self) -> tuple[bool, dict[str, Any]]:
        """Return (is_alive_and_ready, telemetry_dict). Reconnects if producer restarted."""
        if self._mm is None:
            if not self.connect():
                return False, {"connected": False, "reason": "shm_not_found_or_not_ready", "shm": self.shm_path}
        assert self._mm is not None
        vals = struct.unpack_from(_HDR_FMT, self._mm, 0)
        magic, ver, _, _, _, pid, gen, ready, _, gseq, hb_mono_ns = vals[:11]
        now_mono = time.monotonic_ns()
        hb_age_ms = (now_mono - int(hb_mono_ns)) * 1e-6
        if magic != _MAGIC or ver != _LAYOUT_VERSION or ready != 1:
            self.close()
            return False, {"connected": False, "reason": f"producer_ready={ready}", "shm": self.shm_path}
        if int(gen) != self._producer_generation:
            # Producer restarted cleanly with a new generation!
            self.connect()
        alive = hb_age_ms <= (self.heartbeat_timeout_ns * 1e-6)
        return alive, {
            "connected": True,
            "alive": alive,
            "producer_pid": int(pid),
            "producer_generation": int(gen),
            "global_frame_seq": int(gseq),
            "heartbeat_age_ms": round(hb_age_ms, 2),
            "torn_retries": self.torn_retries,
            "torn_drops": self.torn_drops,
            "generation_changes": self.generation_changes,
            "shm": self.shm_path,
        }

    def view_status(self, role: str, max_age_ms: float = 1000.0, now_mono_ns: int | None = None) -> dict[str, Any]:
        """Per-camera readiness straight from shared memory (11 Dec 2026; no ROS needed).

        Mirrors the C++ ``/wp3_live/ingest_health`` test: a view is ``ready`` when its newest RGB and depth frames
        were received within ``max_age_ms`` (producer CLOCK_MONOTONIC) and valid CameraInfo was written. Adds the
        receive counters so a camera that never sent anything (``rgb_rx == 0``), sent oversize frames or stalled
        can be told apart. Read-only; never changes the stream.
        """
        out: dict[str, Any] = {"role": role, "ready": False}
        idx = _ROLE_TO_IDX.get(role)
        if self._mm is None or idx is None:
            out["reason"] = "not_connected" if idx is not None else "unknown_role"
            return out
        now = time.monotonic_ns() if now_mono_ns is None else int(now_mono_ns)
        cam_base = self._offsets["off_cams"] + idx * self._offsets["stride_cam"]
        rgb_rx, dep_rx, oversize = struct.unpack_from("<QQQ", self._mm, cam_base + 16)
        cinfo_valid = struct.unpack_from("<I", self._mm, cam_base + self._offsets["off_cam_cinfo"] + 8)[0] == 1

        def newest_age_ms(kind: str) -> float | None:
            arr_off = cam_base + self._offsets["off_cam_rgb" if kind == "rgb" else "off_cam_depth"]
            stride = self._offsets["stride_rgb" if kind == "rgb" else "stride_depth"]
            newest = 0
            for s_i in range(_NUM_SLOTS):
                seq, stamp_ns, _rx, rx_mono = struct.unpack_from("<Qqqq", self._mm, arr_off + s_i * stride)
                if seq >= 2 and (seq & 1) == 0 and stamp_ns > 0:
                    newest = max(newest, int(rx_mono))
            return None if newest <= 0 else round((now - newest) * 1e-6, 1)

        rgb_age, dep_age = newest_age_ms("rgb"), newest_age_ms("depth")
        rgb_ok = rgb_age is not None and rgb_age <= max_age_ms
        dep_ok = dep_age is not None and dep_age <= max_age_ms
        missing = [k for k, ok in (("rgb", rgb_ok), ("depth", dep_ok), ("camera_info", cinfo_valid)) if not ok]
        out.update({
            "ready": not missing, "missing": missing, "rgb_age_ms": rgb_age, "depth_age_ms": dep_age,
            "camera_info": bool(cinfo_valid), "rgb_rx": int(rgb_rx), "depth_rx": int(dep_rx),
            "dropped_oversize": int(oversize),
        })
        if missing:
            if oversize and (not rgb_ok or not dep_ok):
                out["reason"] = "frames_dropped_oversize"  # above 1280x720: change the camera profile
            elif rgb_rx == 0 and dep_rx == 0:
                out["reason"] = "no_frames_received"      # topic never arrived: camera node down or wrong namespace
            elif not rgb_ok or not dep_ok:
                out["reason"] = "stream_stalled"           # frames came, then stopped (USB drop / node crash)
            else:
                out["reason"] = "waiting_camera_info"
        return out

    def global_frame_seq(self) -> int:
        mm = self._mm
        if mm is None:
            return 0
        try:
            return int(struct.unpack_from("<Q", mm, 48)[0])
        except (ValueError, TypeError):      # closed by another thread (producer gone): no new frames
            return 0

    def read_camera_model(self, role: str) -> CameraModel | None:
        if self._mm is None:
            return None
        idx = _ROLE_TO_IDX.get(role)
        if idx is None:
            return None
        base = self._offsets["off_cams"] + idx * self._offsets["stride_cam"] + self._offsets["off_cam_cinfo"]
        for _ in range(self.max_retries):
            s1 = struct.unpack_from("<Q", self._mm, base)[0]
            if s1 == 0 or (s1 & 1):
                self.torn_retries += 1
                continue
            cached = self._cam_models.get(idx)
            if cached is not None and cached[0] == s1:
                return cached[1]
            vals = struct.unpack_from(_CINFO_FMT, self._mm, base)
            s2 = struct.unpack_from("<Q", self._mm, base)[0]
            if s1 != s2 or (s2 & 1):
                self.torn_retries += 1
                continue
            valid, w, h = vals[1], vals[2], vals[3]
            if not valid or w == 0 or h == 0:
                return None
            K = np.array(vals[5:14], dtype=np.float64).reshape(3, 3)
            D = np.array(vals[14:22], dtype=np.float64)
            fid = _decode_cstr(vals[22])
            cm = CameraModel(camera_id=role, width=int(w), height=int(h), K=K, D=D, frame_id=fid)
            self._cam_models[idx] = (int(s1), cm)
            return cm
        self.torn_drops += 1
        return None

    def _read_slot_meta_all(self, cam_idx: int, kind: str) -> list[tuple[int, int, int, int]]:
        """Return [(slot_i, seq, stamp_ns, rx_ns), ...] for all valid even slots."""
        assert self._mm is not None
        cam_base = self._offsets["off_cams"] + cam_idx * self._offsets["stride_cam"]
        arr_off = cam_base + self._offsets["off_cam_rgb" if kind == "rgb" else "off_cam_depth"]
        stride = self._offsets["stride_rgb" if kind == "rgb" else "stride_depth"]
        out: list[tuple[int, int, int, int]] = []
        for s_i in range(_NUM_SLOTS):
            off = arr_off + s_i * stride
            seq, stamp_ns, rx_ns = struct.unpack_from("<Qqq", self._mm, off)
            if seq >= 2 and (seq & 1) == 0 and stamp_ns > 0:
                out.append((s_i, int(seq), int(stamp_ns), int(rx_ns)))
        return out

    def _copy_slot_image(self, cam_idx: int, kind: str, slot_i: int, *, copy_pixels: bool = True) -> dict[str, Any] | None:
        """Copy out a single slot and verify seq_before == seq_after (never retains SHM view)."""
        assert self._mm is not None
        cam_base = self._offsets["off_cams"] + cam_idx * self._offsets["stride_cam"]
        arr_off = cam_base + self._offsets["off_cam_rgb" if kind == "rgb" else "off_cam_depth"]
        stride = self._offsets["stride_rgb" if kind == "rgb" else "stride_depth"]
        data_off = self._offsets["off_rgb_data" if kind == "rgb" else "off_depth_data"]
        off = arr_off + slot_i * stride

        for _ in range(self.max_retries):
            s1 = struct.unpack_from("<Q", self._mm, off)[0]
            if s1 < 2 or (s1 & 1):
                self.torn_retries += 1
                continue
            vals = struct.unpack_from(_SLOT_META_FMT, self._mm, off)
            _, stamp_ns, rx_ns, rx_mono_ns, w, h, step, data_bytes, enc_code, _, fid_b = vals
            if w == 0 or h == 0 or data_bytes == 0:
                return None
            # Copy raw bytes out of SHM (safe owned buffer)
            raw = self._mm[off + data_off : off + data_off + data_bytes]
            s2 = struct.unpack_from("<Q", self._mm, off)[0]
            if s1 != s2 or (s2 & 1):
                self.torn_retries += 1
                continue
            enc = _ENC_MAP.get(int(enc_code), "unknown")
            if kind == "rgb":
                if enc == "rgb8" and step == w * 3:
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                elif enc == "bgr8" and step == w * 3:
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)[:, :, ::-1]
                else:
                    return None
            else:
                if enc == "16UC1" and step == w * 2:
                    arr = np.frombuffer(raw, dtype=np.uint16).reshape(h, w)
                elif enc == "32FC1" and step == w * 4:
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(h, w)
                else:
                    return None
            return {
                "seq": int(s1),
                "stamp_ns": int(stamp_ns),
                "rx_ns": int(rx_ns),
                "rx_mono_ns": int(rx_mono_ns),
                "width": int(w),
                "height": int(h),
                "encoding": enc,
                "frame_id": _decode_cstr(fid_b),
                "array": arr.copy() if copy_pixels else arr,
            }
        self.torn_drops += 1
        return None

    def read_latest_pair_meta(
        self,
        role: str,
        max_skew_ms: float = 40.0,
        target_stamp_ns: int | None = None,
        max_back_ns: int | None = None,
    ) -> dict[str, Any] | None:
        """Find best timestamp-paired (rgb_slot, depth_slot) WITHOUT copying pixels yet.

        Default: the newest RGB frame that has a depth partner within ``max_skew_ms`` (the pose pipeline's policy).
        With ``target_stamp_ns`` (cross-view pairing): among complete pairs no older than
        ``newest_pair - max_back_ns``, pick the one whose RGB stamp is nearest the target.
        Freshness is still judged on the selected frame by the caller's watchdog.
        """
        if target_stamp_ns is None:
            return next(self._iter_pair_candidates(role, max_skew_ms), None)
        pairs = list(self._iter_pair_candidates(role, max_skew_ms))
        if not pairs:
            return None
        return select_nearest_stamp(pairs, int(target_stamp_ns), max_back_ns, key=lambda p: int(p["h_rgb"]))

    def read_pair_candidates(self, role: str, max_skew_ms: float = 40.0) -> list[dict[str, Any]]:
        """Return recent matching pairs newest RGB first, without reading frame payloads."""
        return list(self._iter_pair_candidates(role, max_skew_ms))

    def _iter_pair_candidates(self, role: str, max_skew_ms: float) -> Iterator[dict[str, Any]]:
        if self._mm is None:
            return
        cam_idx = _ROLE_TO_IDX.get(role)
        if cam_idx is None:
            return
        rgbs = self._read_slot_meta_all(cam_idx, "rgb")
        deps = self._read_slot_meta_all(cam_idx, "depth")
        if not rgbs or not deps:
            return
        # Newest RGB first; find closest depth within max_skew_ms
        rgbs.sort(key=lambda x: x[2], reverse=True)
        for r_i, r_seq, r_st, r_rx in rgbs:
            best_d = None
            best_dt = 1e18
            for d_i, d_seq, d_st, d_rx in deps:
                dt_ms = abs(r_st - d_st) * 1e-6
                if dt_ms < best_dt:
                    best_dt = dt_ms
                    best_d = (d_i, d_seq, d_st, d_rx)
            if best_d is not None and best_dt <= max_skew_ms:
                yield {
                    "cam_idx": cam_idx,
                    "role": role,
                    "rgb_slot": r_i,
                    "rgb_seq": r_seq,
                    "h_rgb": r_st,
                    "rx_rgb_ns": r_rx,
                    "depth_slot": best_d[0],
                    "depth_seq": best_d[1],
                    "h_dep": best_d[2],
                    "rx_dep_ns": best_d[3],
                    "pair_skew_ms": best_dt,
                }

    def copy_pair_arrays(
        self, pair_meta: dict[str, Any], *, copy_pixels: bool = True,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Copy stable slots. The optional read-only arrays reference owned bytes, never SHM."""
        cam_idx = int(pair_meta["cam_idx"])
        rgb = self._copy_slot_image(cam_idx, "rgb", int(pair_meta["rgb_slot"]), copy_pixels=copy_pixels)
        dep = self._copy_slot_image(cam_idx, "depth", int(pair_meta["depth_slot"]), copy_pixels=copy_pixels)
        if rgb is None or dep is None:
            return None, None
        return rgb, dep

    def read_pair_signature(self, pair_meta: dict[str, Any]) -> dict[str, Any] | None:
        """Async-tick (WP3_ASYNC_TICK=1) helper: slot shapes + a ~1 KB strided RGB sample, WITHOUT copying pixels.

        The sample is the same bytes ``StreamWatchdog.update`` would sample from a full rgb8 copy, so the
        frozen-stream check keeps working in the parent while the pixel copy happens in the tick worker.
        Returns None when either slot no longer holds the selected frame (seq changed) or is being written.
        """
        if self._mm is None:
            return None
        cam_idx = int(pair_meta["cam_idx"])
        out: dict[str, Any] = {}
        for kind, slot_key, seq_key in (("rgb", "rgb_slot", "rgb_seq"), ("depth", "depth_slot", "depth_seq")):
            cam_base = self._offsets["off_cams"] + cam_idx * self._offsets["stride_cam"]
            arr_off = cam_base + self._offsets["off_cam_rgb" if kind == "rgb" else "off_cam_depth"]
            stride = self._offsets["stride_rgb" if kind == "rgb" else "stride_depth"]
            data_off = self._offsets["off_rgb_data" if kind == "rgb" else "off_depth_data"]
            off = arr_off + int(pair_meta[slot_key]) * stride
            vals = struct.unpack_from(_SLOT_META_FMT, self._mm, off)
            s1, w, h, data_bytes = int(vals[0]), int(vals[4]), int(vals[5]), int(vals[7])
            stamp = pair_meta["h_rgb" if kind == "rgb" else "h_dep"]
            if (s1 < 2 or s1 != int(pair_meta[seq_key]) or (s1 & 1) or int(vals[1]) != stamp
                    or w == 0 or h == 0 or data_bytes == 0 or data_bytes > stride - data_off):
                return None
            if kind == "rgb":
                step = max(1, data_bytes // 1024)
                sample = self._mm[off + data_off: off + data_off + data_bytes: step]
                out["rgb_sample"] = sample
            if struct.unpack_from("<Q", self._mm, off)[0] != s1:
                self.torn_retries += 1
                return None
            out[f"{kind}_hw"] = (h, w)
        return out

    def drain_joint_states(self) -> list[dict[str, Any]]:
        """Return newly published /joint_states samples since last drain, sorted by stamp_ns."""
        if self._mm is None:
            return []
        base0 = self._offsets["off_joints"]
        stride = self._offsets["stride_joint"]
        out: list[dict[str, Any]] = []
        for idx in range(_JOINT_RING):
            off = base0 + idx * stride
            s1 = struct.unpack_from("<Q", self._mm, off)[0]
            if s1 < 2 or (s1 & 1) or s1 <= self._last_joint_seq_seen.get(idx, 0):
                continue
            stamp_ns, rx_ns, nj = struct.unpack_from("<qqI", self._mm, off + 8)
            nj = min(_MAX_JOINTS, int(nj))
            names_off = off + 32
            pos_off = names_off + _MAX_JOINTS * 32
            vel_off = pos_off + _MAX_JOINTS * 8
            names = [_decode_cstr(self._mm[names_off + k * 32 : names_off + (k + 1) * 32]) for k in range(nj)]
            pos = list(struct.unpack_from(f"<{nj}d", self._mm, pos_off)) if nj else []
            vel = list(struct.unpack_from(f"<{nj}d", self._mm, vel_off)) if nj else []
            s2 = struct.unpack_from("<Q", self._mm, off)[0]
            if s1 != s2 or (s2 & 1):
                self.torn_retries += 1
                continue
            self._last_joint_seq_seen[idx] = int(s1)
            out.append({"stamp_ns": int(stamp_ns), "rx_ns": int(rx_ns), "name": names, "position": pos, "velocity": vel})
        out.sort(key=lambda x: x["stamp_ns"])
        return out

    def drain_gyro_samples(self) -> list[dict[str, Any]]:
        """Return newly published /gyro/sample readings since last drain, sorted by stamp_ns."""
        if self._mm is None:
            return []
        base0 = self._offsets["off_gyro"]
        stride = self._offsets["stride_gyro"]
        out: list[dict[str, Any]] = []
        for idx in range(_GYRO_RING):
            off = base0 + idx * stride
            s1 = struct.unpack_from("<Q", self._mm, off)[0]
            if s1 < 2 or (s1 & 1) or s1 <= self._last_gyro_seq_seen.get(idx, 0):
                continue
            _, stamp_ns, rx_ns, wx, wy, wz = struct.unpack_from(_GYRO_FMT, self._mm, off)
            s2 = struct.unpack_from("<Q", self._mm, off)[0]
            if s1 != s2 or (s2 & 1):
                self.torn_retries += 1
                continue
            self._last_gyro_seq_seen[idx] = int(s1)
            out.append({"stamp_ns": int(stamp_ns), "rx_ns": int(rx_ns), "wx": float(wx), "wy": float(wy), "wz": float(wz)})
        out.sort(key=lambda x: x["stamp_ns"])
        return out


def select_nearest_stamp(items, target_ns: int, max_back_ns: int | None, key=lambda x: int(x)):
    """Cross-view pairing helper: the item whose stamp is nearest ``target_ns``.

    Only items no older than ``newest - max_back_ns`` are considered, so pairing can never pull a
    stream further back than the cross-view skew budget. Ties go to the newer item.
    """
    items = list(items)
    if not items:
        return None
    newest = max(key(it) for it in items)
    if max_back_ns is not None:
        items = [it for it in items if key(it) >= newest - int(max_back_ns)]
    return min(items, key=lambda it: (abs(key(it) - int(target_ns)), -key(it)))
