"""Lever 5: run ``run_perception_epoch`` in a pinned worker process, overlapped with the node's own tick.

Opt-in with ``WP3_SHM_TICK=1`` (or the node parameter ``shm_tick:=true``); off by default.

How it works
------------
* The node keeps frame selection, decoding, the calibration check, the tracker and publishing. Only the
  perception epoch (the heavy part) moves to one worker process, so it no longer shares the GIL with the
  ROS callbacks, the stitcher hand-off or the overlay writer.
* The RGB and depth images of every view are copied into a ring of slots in one POSIX shared-memory segment
  (``/dev/shm/wp3_tick_<pid>_<rand>``). Only small metadata (intrinsics, transforms, stamps, dwell, robot
  links) goes through the pipe. The camera models are rebuilt once in the worker from K/D (deterministic,
  so the ray grids are the same bits).
* Up to ``max_inflight`` epochs (default 1) can be queued. While the worker computes epoch N the node is free
  to select and pre-process frame N+1. ``poll()`` returns finished epochs in order.
* There is exactly one worker, and it owns the ``EpochTemporalCache``, so every epoch sees the same state and
  inputs as the inline path: the poses are bit-identical. The only difference is that the tracker
  receives an epoch up to one tick later (throughput goes up; per-frame latency does not drop).

Clean-up of /dev/shm
--------------------
The segment is created by the node and unlinked by ``close()``, by an ``atexit`` hook and by a SIGTERM/SIGINT
chain handler. On start, segments named ``wp3_tick_<pid>_*`` whose pid is no longer alive are removed
(crash leftovers). The worker only attaches; it never unlinks, and it exits when the pipe closes.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import secrets
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SHM_PREFIX = "wp3_tick_"
_ALIGN = 64


def shm_tick_enabled() -> bool:
    return os.environ.get("WP3_SHM_TICK", "0").strip().lower() in ("1", "true", "yes", "on")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale_segments(shm_dir: str = "/dev/shm") -> list[str]:
    """Remove ``wp3_tick_<pid>_*`` segments left behind by processes that no longer exist."""
    removed: list[str] = []
    d = Path(shm_dir)
    if not d.is_dir():
        return removed
    for p in d.glob(SHM_PREFIX + "*"):
        try:
            pid = int(p.name[len(SHM_PREFIX):].split("_", 1)[0])
        except ValueError:
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            try:
                p.unlink()
                removed.append(p.name)
            except OSError:
                pass
    return removed


def _round_up(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


@dataclass
class _CamSpec:
    camera_id: str
    width: int
    height: int
    K: tuple
    D: tuple
    frame_id: str
    depth_scale_m: float


def _cam_spec(cam) -> _CamSpec:
    return _CamSpec(cam.camera_id, int(cam.width), int(cam.height),
                    tuple(np.asarray(cam.K, dtype=np.float64).ravel().tolist()),
                    tuple(np.asarray(cam.D, dtype=np.float64).ravel().tolist()),
                    cam.frame_id, float(cam.depth_scale_m))


def _strip_result(ep) -> None:
    """Drop the image copies held by the projection contexts before pickling the result back.

    The overlay only uses their projection (K, D, rvec, tvec); the node still holds the images themselves.
    """
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    for name in ("primary_img_ctx", "side_img_ctx", "third_img_ctx"):
        ctx = getattr(ep, name, None)
        if ctx is not None:
            ctx.bgr_img = empty
            ctx.rgb_img = empty
            ctx._gray = None


# --------------------------------------------------------------------------- worker process

def _worker_main(conn, shm_name: str, config, cpu_list: list[int] | None) -> None:  # pragma: no cover - subprocess
    from multiprocessing import shared_memory

    from .fast_ops import configure_single_thread_libs
    from .geometry_cache import CameraModel
    from .policies import ViewInput, run_perception_epoch
    from .temporal_cache import EpochTemporalCache

    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # the parent owns shutdown
    except (ValueError, OSError):
        pass
    if cpu_list:
        try:
            os.sched_setaffinity(0, cpu_list)
        except (AttributeError, OSError):
            pass
    # Attach without tracking (3.13+). On 3.12 the attach registers the name again with the parent's resource
    # tracker, which keeps a set, so that is a no-op; the parent's unlink() is still the only clean-up.
    try:
        shm = shared_memory.SharedMemory(name=shm_name, create=False, track=False)
    except TypeError:
        shm = shared_memory.SharedMemory(name=shm_name, create=False)
    configure_single_thread_libs()        # same 1-thread BLAS/OpenCV setup as the node
    cams: dict[tuple, Any] = {}
    temporal = EpochTemporalCache()
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if msg is None:
                break
            if msg.get("op") == "reset":
                temporal = EpochTemporalCache()
                continue
            t0 = time.perf_counter()
            views: dict[str, Any] = {}
            for key, vm in msg["views"].items():
                if vm is None:
                    views[key] = None
                    continue
                cs: _CamSpec = vm["cam"]
                ck = (cs.camera_id, cs.width, cs.height, cs.K, cs.D, cs.frame_id, cs.depth_scale_m)
                cam = cams.get(ck)
                if cam is None:
                    cam = CameraModel(cs.camera_id, cs.width, cs.height, np.asarray(cs.K).reshape(3, 3),
                                      np.asarray(cs.D), cs.frame_id, cs.depth_scale_m)
                    cams[ck] = cam
                rgb = np.ndarray(vm["rgb_shape"], dtype=np.uint8, buffer=shm.buf, offset=vm["rgb_off"])
                depth = np.ndarray(vm["depth_shape"], dtype=np.dtype(vm["depth_dtype"]), buffer=shm.buf,
                                   offset=vm["depth_off"])
                views[key] = ViewInput(vm["role"], cam, rgb, depth, vm["T"], vm["stamp_ns"], vm["rx_ns"],
                                       vm["is_fresh"], vm["is_frozen"], vm["pose_frame_mode"])
            try:
                if msg.get("config") is not None:
                    config = msg["config"]
                ep = run_perception_epoch(
                    wrist=views.get("wrist"), side=views.get("side"), third=views.get("third"),
                    config=config, policy=msg["policy"], dwell=msg["dwell"],
                    robot_links=msg["robot_links"], epoch_id=msg["epoch_id"], external_masks=msg["external_masks"],
                    temporal_cache=temporal,
                )
                _strip_result(ep)
                # nothing may keep a view into the slot once the result has been sent
                views.clear()
                conn.send({"epoch_id": msg["epoch_id"], "slot": msg["slot"], "epoch": ep,
                           "worker_ms": (time.perf_counter() - t0) * 1e3})
            except Exception as exc:  # report, keep serving
                views.clear()
                conn.send({"epoch_id": msg["epoch_id"], "slot": msg["slot"], "error": repr(exc)})
    finally:
        try:
            shm.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- parent side

_LIVE: "set[ShmTickWorker]" = set()
_PREV_HANDLERS: dict[int, Any] = {}


def _close_all() -> None:
    for w in list(_LIVE):
        w.close()


def _chain_signal(signum, frame):  # pragma: no cover - signal path
    _close_all()
    prev = _PREV_HANDLERS.get(signum)
    if callable(prev):
        prev(signum, frame)
    elif prev == signal.SIG_DFL:
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)


def _install_cleanup_hooks() -> None:
    if _PREV_HANDLERS or threading.current_thread() is not threading.main_thread():
        return
    atexit.register(_close_all)
    for sig in (signal.SIGTERM,):
        try:
            _PREV_HANDLERS[sig] = signal.getsignal(sig)
            signal.signal(sig, _chain_signal)
        except (ValueError, OSError):
            pass


class ShmTickWorker:
    """One perception-epoch worker process fed through a shared-memory slot ring."""

    def __init__(self, config, *, max_inflight: int = 1, cpu_list: list[int] | None = None,
                 slot_bytes: int | None = None, start_method: str = "spawn") -> None:
        from multiprocessing import shared_memory

        sweep_stale_segments()
        _install_cleanup_hooks()
        self.max_inflight = max(1, int(max_inflight))
        self.n_slots = self.max_inflight + 1
        # default slot: three 1280x720 RGB + uint16 depth views
        self.slot_bytes = int(slot_bytes or 3 * _round_up(1280 * 720 * 5) + 4 * _ALIGN)
        self.name = f"{SHM_PREFIX}{os.getpid()}_{secrets.token_hex(4)}"
        self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.slot_bytes * self.n_slots)
        self._config = config
        self._sent_calib = getattr(config, "calib_epoch", None)
        ctx = mp.get_context(start_method)
        self._conn, child = ctx.Pipe(duplex=True)
        self._proc = ctx.Process(target=_worker_main, args=(child, self.name, config, cpu_list),
                                 name="wp3_shm_tick", daemon=True)
        self._proc.start()
        child.close()
        self._free = deque(range(self.n_slots))
        self._inflight: deque[int] = deque()
        self._closed = False
        self.dropped = 0
        self.last_worker_ms = 0.0
        self.last_ipc_ms = 0.0
        _LIVE.add(self)

    # -- submit / poll ------------------------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return len(self._inflight) >= self.max_inflight

    @property
    def inflight(self) -> int:
        return len(self._inflight)

    def submit(self, *, wrist, side, third, policy: str, dwell, robot_links, epoch_id: int, external_masks=None,
               config=None) -> bool:
        """Queue one epoch. Returns False (and counts a drop) when the worker is still busy."""
        if self._closed or not self._proc.is_alive():
            raise RuntimeError("shm tick worker is not running")
        if self.busy or not self._free:
            self.dropped += 1
            return False
        t0 = time.perf_counter()
        slot = self._free.popleft()
        base = slot * self.slot_bytes
        off = base
        metas: dict[str, Any] = {}
        buf = self._shm.buf
        for key, vi in (("wrist", wrist), ("side", side), ("third", third)):
            if vi is None:
                metas[key] = None
                continue
            rgb = np.ascontiguousarray(vi.rgb_img, dtype=np.uint8)
            depth = np.ascontiguousarray(vi.depth_raw)
            need = _round_up(rgb.nbytes) + _round_up(depth.nbytes)
            if off + need > base + self.slot_bytes:
                self._free.appendleft(slot)
                raise ValueError(f"views need more than slot_bytes={self.slot_bytes}; raise slot_bytes")
            np.ndarray(rgb.shape, np.uint8, buffer=buf, offset=off)[...] = rgb
            rgb_off = off
            off += _round_up(rgb.nbytes)
            np.ndarray(depth.shape, depth.dtype, buffer=buf, offset=off)[...] = depth
            depth_off = off
            off += _round_up(depth.nbytes)
            metas[key] = {
                "role": vi.role, "cam": _cam_spec(vi.cam), "T": None if vi.T_table_cam is None else np.array(vi.T_table_cam),
                "stamp_ns": int(vi.stamp_ns), "rx_ns": int(vi.rx_ns), "is_fresh": bool(vi.is_fresh),
                "is_frozen": bool(vi.is_frozen), "pose_frame_mode": vi.pose_frame_mode,
                "rgb_off": rgb_off, "rgb_shape": rgb.shape, "depth_off": depth_off, "depth_shape": depth.shape,
                "depth_dtype": depth.dtype.str,
            }
        # the config is re-sent only when it changes (another object, or a new calibration epoch)
        send_cfg = None
        if config is not None and (config is not self._config or getattr(config, "calib_epoch", None) != self._sent_calib):
            send_cfg = config
            self._config = config
            self._sent_calib = getattr(config, "calib_epoch", None)
        self._conn.send({"op": "epoch", "slot": slot, "views": metas, "policy": policy, "dwell": dwell,
                         "robot_links": robot_links, "epoch_id": int(epoch_id), "external_masks": external_masks,
                         "config": send_cfg})
        self._inflight.append(slot)
        self.last_ipc_ms = (time.perf_counter() - t0) * 1e3
        return True

    def poll(self, timeout_s: float = 0.0):
        """Return the oldest finished ``(epoch_id, EpochResult, worker_ms)`` or None. Raises on worker errors."""
        if not self._inflight:
            return None
        if not self._conn.poll(timeout_s):
            if not self._proc.is_alive():
                raise RuntimeError("shm tick worker died")
            return None
        res = self._conn.recv()
        slot = self._inflight.popleft()
        self._free.append(slot)
        if "error" in res:
            raise RuntimeError(f"shm tick worker failed on epoch {res['epoch_id']}: {res['error']}")
        self.last_worker_ms = float(res.get("worker_ms", 0.0))
        return res["epoch_id"], res["epoch"], self.last_worker_ms

    def reset_temporal(self) -> None:
        """Clear the worker's EpochTemporalCache (e.g. after a calibration change)."""
        if not self._closed:
            self._conn.send({"op": "reset"})

    # -- shutdown -----------------------------------------------------------------------------------------------
    def close(self, timeout_s: float = 1.0) -> None:
        if self._closed:
            return
        self._closed = True
        _LIVE.discard(self)
        try:
            self._conn.send(None)
        except Exception:
            pass
        try:
            self._proc.join(timeout_s)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(0.5)
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass
        try:
            self._shm.close()
        except Exception:
            pass
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
