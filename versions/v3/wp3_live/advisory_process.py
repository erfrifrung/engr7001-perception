"""Out-of-process parallel YOLOE + semantic/geometric detector & boundary worker (Tier-C).

Why: Running YOLOE (~400-800 ms) or GPUBoundaryGenerator in a thread inside ``wp3_live_node``
shares the Python GIL with the 30 Hz block-pose tick and duplicates ROCm/HIP overhead.
Moving BOTH advisory stages into ONE dedicated child process:
1. Isolates the 30 Hz pose solver's Python GIL completely (zero tick stalls).
2. Shares a single ROCm/HIP context between detector + boundary (saves ~1.5-2 GB VRAM on 8 GB RX 7650 GRE).
3. Uses a depth-1 drop-oldest latest-frame queue so latency never accumulates a backlog.
4. Supports an optional cross-process ``fcntl.flock`` GPU mutex (``WP3_GPU_LOCK=1``) shared with
   ``stitch_process.py`` so heavy GPU ops never collide in ROCm command queues or OOM.
5. Survives child SIGKILL cleanly: parent marks the worker degraded and never blocks the 30 Hz tick.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import pickle
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from .gpu_boundary_generator import AsyncBoundaryWorker, GPUBoundaryGenerator
from .gpu_object_detector import AsyncDetectorWorker, GPUObjectDetector

_STARTUP_TIMEOUT_S = float(os.environ.get("WP3_ADVISORY_PROCESS_STARTUP_S", "60"))


def gpu_lock_path() -> str:
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return os.environ.get("WP3_GPU_LOCK_PATH", f"/tmp/wp3_rocm_gpu_d{dom}.lock")


@contextlib.contextmanager
def optional_gpu_lock(enabled: bool | None = None):
    """Cross-process advisory GPU mutex shared between stitch_process and advisory_process."""
    if enabled is None:
        enabled = os.environ.get("WP3_GPU_LOCK", "1").strip().lower() not in ("0", "false", "off", "no")
    if not enabled:
        yield
        return
    path = gpu_lock_path()
    fd = -1
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if fd >= 0:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass


def _pack_views_light(views: dict[str, Any] | None) -> dict[str, Any]:
    """Serialize only what GPUObjectDetector needs (downsampled RGB + camera/T metadata)."""
    if not views:
        return {}
    packed: dict[str, Any] = {}
    for role, vi in views.items():
        if vi is None:
            continue
        if isinstance(vi, dict):
            packed[role] = vi
            continue
        packed[role] = {
            "role": getattr(vi, "role", role),
            "rgb_img": np.ascontiguousarray(vi.rgb_img, dtype=np.uint8) if getattr(vi, "rgb_img", None) is not None else None,
            "depth_raw": np.ascontiguousarray(vi.depth_raw) if getattr(vi, "depth_raw", None) is not None else None,
            "T_table_cam": np.asarray(vi.T_table_cam, dtype=np.float64) if getattr(vi, "T_table_cam", None) is not None else None,
            "cam_K": np.asarray(vi.cam.K, dtype=np.float64) if getattr(vi, "cam", None) is not None else None,
            "cam_D": np.asarray(vi.cam.D, dtype=np.float64) if getattr(vi, "cam", None) is not None else None,
            "cam_w": int(vi.cam.width) if getattr(vi, "cam", None) is not None else 0,
            "cam_h": int(vi.cam.height) if getattr(vi, "cam", None) is not None else 0,
            "depth_scale_m": float(vi.cam.depth_scale_m) if getattr(vi, "cam", None) is not None else 0.001,
            "frame_id": str(vi.cam.frame_id) if getattr(vi, "cam", None) is not None else "",
            "stamp_ns": int(getattr(vi, "stamp_ns", 0)),
        }
    return packed


def _unpack_views(packed: dict[str, Any]) -> dict[str, Any]:
    from .geometry_cache import CameraModel
    from .policies import ViewInput

    out: dict[str, Any] = {}
    for role, d in packed.items():
        if not isinstance(d, dict) or d.get("cam_K") is None:
            continue
        cam = CameraModel(
            camera_id=role,
            width=int(d["cam_w"]),
            height=int(d["cam_h"]),
            K=np.asarray(d["cam_K"], dtype=np.float64).reshape(3, 3),
            D=np.asarray(d["cam_D"], dtype=np.float64),
            frame_id=str(d.get("frame_id", "")),
            depth_scale_m=float(d.get("depth_scale_m", 0.001)),
        )
        out[role] = ViewInput(
            role=str(d.get("role", role)),
            cam=cam,
            rgb_img=d["rgb_img"],
            depth_raw=d["depth_raw"],
            T_table_cam=d["T_table_cam"],
            stamp_ns=int(d.get("stamp_ns", 0)),
            rx_ns=int(d.get("stamp_ns", 0)),
            is_fresh=True,
            is_frozen=False,
            pose_frame_mode="table",
        )
    return out


def _send_obj(conn: Connection, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.send_bytes(data)


def _recv_obj(conn: Connection) -> Any:
    data = conn.recv_bytes()
    return pickle.loads(data)


def _child_main(rx_fd: int, tx_fd: int) -> int:
    rx = Connection(rx_fd, writable=False)
    tx = Connection(tx_fd, readable=False)
    try:
        try:
            os.nice(int(os.environ.get("WP3_ADVISORY_PROCESS_NICE", "5")))
        except Exception:
            pass
        cfg = _recv_obj(rx)
        try:
            import torch
            torch.set_num_threads(max(1, int(os.environ.get("WP3_ADVISORY_PROCESS_THREADS", "2"))))
        except Exception:
            pass

        detector = None
        if cfg.get("enable_detector"):
            detector = GPUObjectDetector(
                weights_path=cfg.get("weights_path"),
                use_gpu=bool(cfg.get("use_gpu", False)),
                prompts=cfg.get("prompts"),
                visual_prompts_path=cfg.get("visual_prompts_path"),
                semantic_min_period_s=float(cfg.get("semantic_min_period_s", 0.0)),
                zbuffer_tol_m=cfg.get("zbuffer_tol_m"),
            )
        boundary = None
        if cfg.get("enable_boundary"):
            boundary = GPUBoundaryGenerator(use_gpu=bool(cfg.get("use_gpu", False)))

        use_lock = bool(cfg.get("use_gpu", False))
        _send_obj(tx, {
            "kind": "ready",
            "pid": os.getpid(),
            "detector_learned": dict(detector.learned) if detector is not None else {},
            "detector_backend": getattr(detector, "backend", "none") if detector is not None else "none",
            "boundary_backend": getattr(boundary, "backend", "none") if boundary is not None else "none",
        })

        while True:
            try:
                msg = _recv_obj(rx)
            except (EOFError, OSError):
                return 0
            kind = msg.get("kind")
            if kind == "stop":
                return 0
            if kind == "detect" and detector is not None:
                try:
                    t0 = time.perf_counter()
                    views = _unpack_views(msg.get("views") or {})
                    with optional_gpu_lock(use_lock):
                        res = detector.detect_from_points_and_views(
                            msg["pts_tbl"],
                            msg["rgb_u8"],
                            views=views,
                            tracks=msg["tracks"],
                        )
                    res["epoch_id"] = msg["epoch_id"]
                    res["calib_epoch"] = msg["calib_epoch"]
                    res["worker_mode"] = "process"
                    res["child_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    _send_obj(tx, {"kind": "detect_res", "calib_epoch": msg["calib_epoch"], "res": res})
                except Exception as exc:
                    _send_obj(tx, {"kind": "detect_err", "error": repr(exc)})
            elif kind == "boundary" and boundary is not None:
                try:
                    t0 = time.perf_counter()
                    with optional_gpu_lock(use_lock):
                        res = boundary.generate(
                            msg["pts_tbl"],
                            tracks=msg["tracks"],
                            gpu_detections=msg["gpu_dets"],
                            ambiguous_clusters=msg["ambs"],
                            external_masks=msg["ext_masks"],
                        )
                    res["epoch_id"] = msg["epoch_id"]
                    res["calib_epoch"] = msg["calib_epoch"]
                    res["worker_mode"] = "process"
                    res["child_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    _send_obj(tx, {"kind": "boundary_res", "calib_epoch": msg["calib_epoch"], "res": res})
                except Exception as exc:
                    _send_obj(tx, {"kind": "boundary_err", "error": repr(exc)})
    except Exception as exc:
        try:
            _send_obj(tx, {"kind": "fatal", "error": repr(exc)})
        except Exception:
            pass
        return 1
    finally:
        try:
            rx.close()
        except Exception:
            pass
        try:
            tx.close()
        except Exception:
            pass


class _WorkerProxy:
    """Drop-in proxy matching AsyncDetectorWorker / AsyncBoundaryWorker API."""

    def __init__(self, hub: "ProcessAdvisoryHub", kind: str) -> None:
        self._hub = hub
        self._kind = kind

    @property
    def mode(self) -> str:
        return self._hub.mode

    @property
    def dropped(self) -> int:
        return self._hub.dropped_det if self._kind == "detect" else self._hub.dropped_bnd

    def submit(self, *args, **kwargs) -> None:
        if self._kind == "detect":
            self._hub.submit_detect(*args, **kwargs)
        else:
            self._hub.submit_boundary(*args, **kwargs)

    def poll(self, calib_epoch: str) -> dict[str, Any] | None:
        if self._kind == "detect":
            return self._hub.poll_detect(calib_epoch)
        return self._hub.poll_boundary(calib_epoch)

    def stop(self) -> None:
        self._hub.stop()


class ProcessAdvisoryHub:
    """Single isolated child process hosting BOTH YOLOE detector & boundary generator."""

    def __init__(
        self,
        *,
        enable_detector: bool,
        enable_boundary: bool,
        use_gpu: bool,
        weights_path: str | None = None,
        prompts: str | None = None,
        visual_prompts_path: str | None = None,
        semantic_min_period_s: float = 0.0,
        zbuffer_tol_m: float | None = None,
        log=None,
    ) -> None:
        self._log = log or (lambda _m: None)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._dead = False
        self._pending_detect: dict[str, Any] | None = None
        self._pending_boundary: dict[str, Any] | None = None
        self._latest_detect: tuple[str, dict[str, Any]] | None = None
        self._latest_boundary: tuple[str, dict[str, Any]] | None = None
        self.dropped_det = 0
        self.dropped_bnd = 0
        self.ipc_ms = 0.0
        self.child_pid = 0
        self.detector_learned: dict[str, Any] = {}
        self.mode = "process"

        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)

        env = dict(os.environ)
        env["WP3_ADVISORY_CHILD"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "wp3_live.advisory_process", str(p2c_r), str(c2p_w)],
            pass_fds=(p2c_r, c2p_w),
            close_fds=True,
            env=env,
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self._tx = Connection(p2c_w, readable=False)
        self._rx = Connection(c2p_r, writable=False)

        _send_obj(self._tx, {
            "enable_detector": enable_detector,
            "enable_boundary": enable_boundary,
            "use_gpu": use_gpu,
            "weights_path": weights_path,
            "prompts": prompts,
            "visual_prompts_path": visual_prompts_path,
            "semantic_min_period_s": semantic_min_period_s,
            "zbuffer_tol_m": zbuffer_tol_m,
        })

        if not self._rx.poll(_STARTUP_TIMEOUT_S):
            self.stop()
            raise TimeoutError("advisory_process child startup timed out")
        ready = _recv_obj(self._rx)
        if ready.get("kind") != "ready":
            self.stop()
            raise RuntimeError(f"advisory_process startup failed: {ready!r}")
        self.child_pid = int(ready.get("pid", 0))
        self.detector_learned = dict(ready.get("detector_learned", {}))
        self._log(
            f"advisory_process READY (pid={self.child_pid}, "
            f"det={ready.get('detector_backend')}, bnd={ready.get('boundary_backend')}, off-GIL)"
        )
        self._io_thread = threading.Thread(target=self._io_loop, name="wp3_advisory_ipc", daemon=True)
        self._io_thread.start()

        self.detector_worker = _WorkerProxy(self, "detect") if enable_detector else None
        self.boundary_worker = _WorkerProxy(self, "boundary") if enable_boundary else None

    def submit_detect(self, epoch_id: int, calib_epoch: str, pts_tbl: np.ndarray, rgb_u8: np.ndarray, views: dict, tracks: tuple) -> None:
        if self._dead or self._stop:
            return
        job = {
            "kind": "detect",
            "epoch_id": int(epoch_id),
            "calib_epoch": str(calib_epoch),
            "pts_tbl": np.ascontiguousarray(pts_tbl, dtype=np.float32),
            "rgb_u8": np.ascontiguousarray(rgb_u8, dtype=np.uint8),
            "views": _pack_views_light(views),
            "tracks": tuple(tracks),
        }
        with self._cond:
            if self._pending_detect is not None:
                self.dropped_det += 1
            self._pending_detect = job
            self._cond.notify()

    def submit_boundary(self, epoch_id: int, calib_epoch: str, pts_tbl: np.ndarray, tracks: tuple, gpu_dets: list, ambs: tuple, ext_masks: list) -> None:
        if self._dead or self._stop:
            return
        job = {
            "kind": "boundary",
            "epoch_id": int(epoch_id),
            "calib_epoch": str(calib_epoch),
            "pts_tbl": np.ascontiguousarray(pts_tbl, dtype=np.float32),
            "tracks": tuple(tracks),
            "gpu_dets": list(gpu_dets),
            "ambs": tuple(ambs),
            "ext_masks": list(ext_masks),
        }
        with self._cond:
            if self._pending_boundary is not None:
                self.dropped_bnd += 1
            self._pending_boundary = job
            self._cond.notify()

    def poll_detect(self, calib_epoch: str) -> dict[str, Any] | None:
        with self._lock:
            if self._latest_detect is None:
                return None
            ce, res = self._latest_detect
            if ce != calib_epoch:
                return None
            self._latest_detect = None
            return res

    def poll_boundary(self, calib_epoch: str) -> dict[str, Any] | None:
        with self._lock:
            if self._latest_boundary is None:
                return None
            ce, res = self._latest_boundary
            if ce != calib_epoch:
                return None
            self._latest_boundary = None
            return res

    def _io_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._pending_detect is None and self._pending_boundary is None:
                    self._cond.wait(timeout=0.2)
                if self._stop:
                    return
                job = self._pending_detect
                if job is not None:
                    self._pending_detect = None
                else:
                    job = self._pending_boundary
                    self._pending_boundary = None
            try:
                t0 = time.perf_counter()
                _send_obj(self._tx, job)
                reply = _recv_obj(self._rx)
                self.ipc_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except (EOFError, BrokenPipeError, OSError) as exc:
                self._dead = True
                self.mode = "dead"
                self._log(f"advisory_process child exited ({exc!r}); 30 Hz pose solver unaffected")
                return
            rkind = reply.get("kind")
            with self._lock:
                if rkind == "detect_res":
                    self._latest_detect = (str(reply["calib_epoch"]), reply["res"])
                elif rkind == "boundary_res":
                    self._latest_boundary = (str(reply["calib_epoch"]), reply["res"])

    def stop(self) -> None:
        with self._cond:
            if self._stop:
                return
            self._stop = True
            self._cond.notify_all()
        try:
            _send_obj(self._tx, {"kind": "stop"})
        except Exception:
            pass
        if getattr(self, "_io_thread", None) is not None and self._io_thread.is_alive():
            self._io_thread.join(timeout=1.0)
        for conn in (getattr(self, "_tx", None), getattr(self, "_rx", None)):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except Exception:
                proc.kill()


def make_advisory_workers(
    *,
    enable_detector: bool,
    enable_boundary: bool,
    use_gpu: bool,
    out_of_process: bool = True,
    weights_path: str | None = None,
    prompts: str | None = None,
    visual_prompts_path: str | None = None,
    semantic_min_period_s: float = 0.0,
    zbuffer_tol_m: float | None = None,
    log=None,
) -> tuple[Any | None, Any | None, Any | None]:
    """Return (detector_worker, boundary_worker, hub_or_None). Auto-falls back to threads on error."""
    if not enable_detector and not enable_boundary:
        return None, None, None
    env_flag = os.environ.get("WP3_ADVISORY_PROCESS", "1").strip().lower()
    want_proc = out_of_process and env_flag not in ("0", "false", "off", "no")
    if want_proc:
        try:
            hub = ProcessAdvisoryHub(
                enable_detector=enable_detector,
                enable_boundary=enable_boundary,
                use_gpu=use_gpu,
                weights_path=weights_path,
                prompts=prompts,
                visual_prompts_path=visual_prompts_path,
                semantic_min_period_s=semantic_min_period_s,
                zbuffer_tol_m=zbuffer_tol_m,
                log=log,
            )
            return hub.detector_worker, hub.boundary_worker, hub
        except Exception as exc:
            if log:
                log(f"advisory_process could not start ({exc!r}); falling back to in-process threads")

    det_w = None
    bnd_w = None
    if enable_detector:
        det_obj = GPUObjectDetector(
            weights_path=weights_path,
            use_gpu=use_gpu,
            prompts=prompts,
            visual_prompts_path=visual_prompts_path,
            semantic_min_period_s=semantic_min_period_s,
            zbuffer_tol_m=zbuffer_tol_m,
        )
        det_w = AsyncDetectorWorker(det_obj)
    if enable_boundary:
        bnd_w = AsyncBoundaryWorker(GPUBoundaryGenerator(use_gpu=use_gpu))
    return det_w, bnd_w, None


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.exit(_child_main(int(sys.argv[1]), int(sys.argv[2])))
    sys.exit(2)
