"""Optional shared-memory perception worker (WP3_ASYNC_TICK=1, off by default).

The node selects exposures and owns tracking and publication. The spawned worker
copies only the specified slots, checks their identities and computes one epoch.
Use sensor timestamps for frame age and monotonic time for process deadlines.
"""
from __future__ import annotations

import math
import multiprocessing as mp
from numbers import Integral
import queue
import os
import signal
import threading
import time
import traceback
from typing import Any, Callable

import numpy as np

_STRIP_FIELDS = ("primary_img_ctx", "side_img_ctx", "third_img_ctx", "label_map")
ROLES = ("wrist", "side", "third")


# ------------------------------------------------------------------------------------------------ child side
class TickComputeState:
    """Child-side per-process state (camera models, dwell gate, plane monitor, temporal cache)."""

    def __init__(self, init: dict[str, Any]) -> None:
        from .calib_check import CalibrationMonitor, TablePlaneCheck
        from .dwell_gate import WristDwellGate
        from .geometry_cache import CameraModelCache
        from .temporal_cache import EpochTemporalCache

        self.cfg = init["cfg"]
        self.policy = str(init["policy"])
        self.calibration_check = bool(init.get("calibration_check", True))
        off = float(init.get("plane_max_offset_mm", 15.0))
        self.calib_monitor = CalibrationMonitor(plane=TablePlaneCheck(max_offset_mm=off, warn_offset_mm=min(6.0, off)))
        self.cam_cache = CameraModelCache()
        self.temporal_cache = EpochTemporalCache()
        self.dwell_gate = WristDwellGate(require_fk=self.cfg.require_fk_for_moving_wrist)

    def _ref(self):
        c = self.cfg
        return (0.5 * (c.roi_xyz_min[0] + c.roi_xyz_max[0]), 0.5 * (c.roi_xyz_min[1] + c.roi_xyz_max[1]), 0.0)

    def _view(self, client, role: str, v: dict[str, Any], generation: int):
        from .policies import ViewInput

        if client is None or not client.is_connected or client.producer_generation != generation:
            return None, "shm_generation_mismatch"
        meta = v["meta"]
        rgb_d, dep_d = client.copy_pair_arrays(meta)
        if rgb_d is None or dep_d is None:
            return None, "shm_torn_retry_drop"
        if (rgb_d["seq"] != int(meta["rgb_seq"]) or dep_d["seq"] != int(meta["depth_seq"])
                or rgb_d["stamp_ns"] != meta["h_rgb"] or dep_d["stamp_ns"] != meta["h_dep"]):
            return None, "shm_slot_overwritten"
        w, h, K, D, frame_id, scale = v["cam"]
        cam = self.cam_cache.get(role, w, h, np.asarray(K, dtype=np.float64).reshape(-1),
                                 np.asarray(D, dtype=np.float64), frame_id, scale)
        rgb, dep = rgb_d["array"], dep_d["array"]
        if (rgb.shape[0], rgb.shape[1]) != (cam.height, cam.width) or dep.shape[:2] != rgb.shape[:2]:
            return None, "camera_info_shape_mismatch"
        return ViewInput(
            role="tripod" if role == "side" else role, cam=cam, rgb_img=rgb, depth_raw=dep,
            T_table_cam=v["T_tc"], stamp_ns=int(rgb_d["stamp_ns"]), rx_ns=int(rgb_d["rx_ns"]),
            is_fresh=bool(v["is_fresh"]), is_frozen=bool(v["is_frozen"]), pose_frame_mode="table",
        ), None

    def compute(self, client, req: dict[str, Any]) -> dict[str, Any]:
        import cv2
        from .cpp_bridge import get_cpp_core
        from .policies import _select_primary_and_side, run_perception_epoch

        t0 = time.perf_counter()
        generation = int(req.get("generation", 0))
        if req["calib_epoch"] != self.cfg.calib_epoch or generation != getattr(self, "_generation", None):
            from .dwell_gate import WristDwellGate
            from .temporal_cache import EpochTemporalCache
            self._generation = generation
            self.dwell_gate = WristDwellGate(require_fk=self.cfg.require_fk_for_moving_wrist)
            self.temporal_cache = EpochTemporalCache()
            # same as the node's _on_calibration_change: new epoch string, plane monitor restarts
            self.cfg.calib_epoch = req["calib_epoch"]
            self.calib_monitor.reset()
        for t, q in req.get("joints", ()):
            self.dwell_gate.push_joint_state(t, np.asarray(q, dtype=np.float64))
        for t, w in req.get("gyro", ()):
            self.dwell_gate.push_imu_gyro(t, np.asarray(w, dtype=np.float64))
        if client is not None and not client.check_health()[0]:
            client = None
        views: dict[str, Any] = {}
        view_status: dict[str, str] = {}
        copied = {}
        for role in ROLES:
            v = req["views"].get(role)
            if v is None:
                views[role] = None
                continue
            vi, why = self._view(client, role, v, int(req.get("generation", 0)))
            views[role] = vi
            if why:
                view_status[role] = why
            else:
                # _view checked both stamps against the selected slots after copying.
                copied[role] = (vi.stamp_ns, int(v["meta"]["h_dep"]))
        t_copy = time.perf_counter()

        dwell = None
        wrist_vi = views["wrist"]
        if wrist_vi is not None:
            cpp = get_cpp_core()
            if cpp is not None and wrist_vi.rgb_img.ndim == 3:
                hh, ww = wrist_vi.rgb_img.shape[:2]
                gray = cpp.rgb_roi_to_gray_cpp(wrist_vi.rgb_img, 0, 0, ww, hh, 2 if ww >= 960 else 1)
            else:
                gray = cv2.cvtColor(wrist_vi.rgb_img, cv2.COLOR_RGB2GRAY)
            dwell = self.dwell_gate.evaluate(wrist_vi.stamp_ns * 1e-9, gray)
        t_dwell = time.perf_counter()

        calib_rejected: list[str] = []
        calib_diag: dict[str, Any] = {}
        now_s = float(req["now_s"])
        if self.calibration_check:
            # As in the serial path, apply every due plane check before using the view.
            self.calib_monitor.begin_tick()
            for role in ROLES:
                vi = views[role]
                if vi is None:
                    continue
                st = self.calib_monitor.observe(role, now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m,
                                                vi.T_table_cam, ref_xyz_table=self._ref())
                calib_diag[role] = self.calib_monitor.diagnostics(role)
                if st == "mismatch":
                    calib_rejected.append(role)
            for role in calib_rejected:
                views[role] = None
        t_calib = time.perf_counter()

        robot_links = req.get("robot_links")
        if robot_links:
            primary, *_ = _select_primary_and_side(
                views["wrist"], views["side"], dwell, self.cfg.thresholds.max_cross_view_skew_s,
            )
            if primary is None or primary.stamp_ns != req.get("robot_stamp_ns"):
                robot_links = None  # the policy selected another exposure
        epoch = run_perception_epoch(
            wrist=views["wrist"], side=views["side"], config=self.cfg, policy=self.policy, dwell=dwell,
            robot_links=robot_links, epoch_id=int(req["epoch_id"]), external_masks=None,
            temporal_cache=self.temporal_cache, third=views["third"],
        )
        for f in _STRIP_FIELDS:            # overlay-only image contexts: never ship them over the pipe
            if hasattr(epoch, f):
                setattr(epoch, f, None)
        t_pol = time.perf_counter()
        side = views["side"]
        return {
            "req_id": int(req["req_id"]), "epoch_id": int(req["epoch_id"]), "calib_epoch": self.cfg.calib_epoch,
            "stamps": copied, "generation": generation, "now_s": now_s,
            "epoch": epoch, "calib_rejected": calib_rejected, "calib_diag": calib_diag,
            "view_status": view_status, "present": {r: views[r] is not None for r in ROLES},
            "side_fresh_ok": bool(side is not None and side.is_fresh and not side.is_frozen and side.T_table_cam is not None),
            "dwell_stationary": bool(dwell is not None and dwell.stationary),
            "timings_ms": {"copy": round((t_copy - t0) * 1e3, 3), "dwell": round((t_dwell - t_copy) * 1e3, 3),
                           "calib": round((t_calib - t_dwell) * 1e3, 3), "policy": round((t_pol - t_calib) * 1e3, 3),
                           "total": round((t_pol - t0) * 1e3, 3)},
        }


def _child_main(conn, init: dict[str, Any]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # the parent stops us; never die mid-reply on Ctrl-C
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    from .fast_ops import configure_single_thread_libs
    from .shm_ingest_client import ShmIngestClient

    configure_single_thread_libs()
    client = None
    if init.get("shm_name") is not None:
        client = ShmIngestClient(shm_name=init["shm_name"])
        client.connect()
    state = TickComputeState(init)
    try:
        conn.send(("ready", os.getpid()))
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if not msg or msg[0] == "stop":
                break
            if msg[0] == "req":
                req = msg[1]
                try:
                    res = state.compute(client, req)
                except Exception as exc:  # noqa: BLE001
                    conn.send(("err", int(req.get("req_id", -1)), f"{exc!r}\n{traceback.format_exc()}"))
                    continue
                conn.send(("res", res))
    except (BrokenPipeError, EOFError, OSError):
        pass
    finally:
        if client is not None:
            client.close()          # unmap only; the segment belongs to wp3_cpp_ingest
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _positive_ns(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def frame_drop_reason(stamp_ns, now_ns, max_age_s: float) -> str | None:
    """Compare a sensor stamp and ROS time, both in integer nanoseconds."""
    if not _positive_ns(now_ns) or not math.isfinite(max_age_s * 1e9) or max_age_s <= 0:
        return "invalid_clock"
    if not _positive_ns(stamp_ns):
        return "missing_stamp"
    if stamp_ns > now_ns:
        return "future_stamp"
    if now_ns - stamp_ns > round(max_age_s * 1e9):
        return "too_old"
    return None


def async_result_drop_reason(res: dict[str, Any], ctx: dict[str, Any] | None, current_calib_epoch: str,
                             now_s: float, max_age_s: float, *, now_ns: int | None = None,
                             monotonic_ns: int | None = None) -> str | None:
    """Accept only the matching selection, including the primary RGB and every depth exposure."""
    if ctx is None or not _positive_ns(ctx.get("req_id")) or ctx["req_id"] != res.get("req_id"):
        return "request_mismatch"
    if ctx["req_id"] != res.get("epoch_id") or ctx["req_id"] != ctx.get("epoch_id"):
        return "epoch_mismatch"
    if res.get("calib_epoch") != current_calib_epoch or ctx.get("calib_epoch") != current_calib_epoch:
        return "calibration_epoch"
    if ctx.get("generation") is None or res.get("generation") != ctx["generation"]:
        return "producer_changed"
    if now_ns is None:
        if not math.isfinite(now_s * 1e9):
            return "invalid_clock"
        now_ns = round(now_s * 1e9)
    start = ctx.get("now_ns")
    if not _positive_ns(start) or not _positive_ns(now_ns) or now_ns < start:
        return "invalid_clock"
    stamps = ctx.get("stamps")
    if not isinstance(stamps, dict) or not stamps or stamps != res.get("stamps"):
        return "selection_changed"
    if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in stamps.values()):
        return "missing_stamp"
    epoch = res.get("epoch")
    primary = getattr(epoch, "primary_role", None)
    if primary == "tripod":
        primary = "side"
    if primary not in ("wrist", "side") or primary not in stamps:
        return "missing_primary"
    if not _positive_ns(getattr(epoch, "stamp_ns", None)) or epoch.stamp_ns != stamps[primary][0]:
        return "primary_stamp"
    # A paused ROS clock must not turn an arbitrarily slow reply into a fresh one.
    elapsed = 0
    if monotonic_ns is not None:
        sent = ctx.get("sent_mono_ns")
        if not _positive_ns(sent) or monotonic_ns < sent:
            return "invalid_clock"
        elapsed = monotonic_ns - sent
    for pair in stamps.values():
        for stamp in pair:
            drop = frame_drop_reason(stamp, max(now_ns, start + elapsed), max_age_s)
            if drop:
                return drop
            if stamp > start:
                return "future_stamp"
    if not _positive_ns(ctx.get("frame_stamp_ns")) or ctx["frame_stamp_ns"] != min(min(pair) for pair in stamps.values()):
        return "selection_changed"
    return None


# ----------------------------------------------------------------------------------------------- parent side
class AsyncTickWorker:
    """Parent handle: non-blocking submit / take_result, reader thread, timeout + death detection."""

    def __init__(self, *, shm_name: str | None, cfg, policy: str, calibration_check: bool = True,
                 plane_max_offset_mm: float = 15.0, timeout_s: float = 1.0,
                 on_result: Callable[[], None] | None = None, log: Callable[[str], None] = print) -> None:
        self.timeout_s = float(timeout_s)
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("worker timeout must be finite and positive")
        self._started = time.monotonic()
        self._on_result = on_result
        self._log = log
        self._lock = threading.Lock()
        self._outbox = queue.Queue(maxsize=1)
        self._result: dict[str, Any] | None = None
        self.in_flight: int | None = None
        self._t_sent = 0.0
        self.ready = False
        self.failed: str | None = None
        self.child_pid: int | None = None
        self.stats = {"submitted": 0, "results": 0, "dropped_req": 0, "errors": 0}
        ctx = mp.get_context("spawn")      # never fork a process that has rclpy/DDS threads
        self._conn, child_conn = ctx.Pipe(duplex=True)
        init = {"shm_name": shm_name, "cfg": cfg, "policy": policy, "calibration_check": calibration_check,
                "plane_max_offset_mm": plane_max_offset_mm}
        self._proc = ctx.Process(target=_child_main, args=(child_conn, init), name="wp3_async_tick", daemon=True)
        self._reader = threading.Thread(target=self._read_loop, name="wp3_async_tick_rx", daemon=True)
        self._writer = threading.Thread(target=self._write_loop, name="wp3_async_tick_tx", daemon=True)
        try:
            self._proc.start()
            self._writer.start()
            self._reader.start()
        except Exception:
            if self._proc.pid is not None:
                self._proc.terminate()
                self._proc.join(0.5)
            self._conn.close()
            self._outbox.put_nowait(None)
            raise
        finally:
            child_conn.close()

    def _write_loop(self) -> None:
        # The child may be blocked. Never block the tick or its timeout
        # on a full pipe when a request contains many buffered joint samples.
        while True:
            req = self._outbox.get()
            try:
                if req is None:
                    self._conn.send(("stop",))
                    return
                self._conn.send(("req", req))
            except Exception as exc:
                self.failed = self.failed or f"send_failed {exc!r}"
                self._wake()
                return

    def _wake(self) -> None:
        if self._on_result is not None:
            try:
                self._on_result()
            except Exception:  # noqa: BLE001
                pass

    # -- reader thread: the only consumer of the pipe
    def _read_loop(self) -> None:
        while True:
            try:
                msg = self._conn.recv()
            except (EOFError, OSError):
                if self.failed is None:
                    self.failed = "child_exited"
                break
            except Exception as exc:  # noqa: BLE001  (e.g. unpickling error)
                self.failed = f"rx_error {exc!r}"
                break
            kind = msg[0]
            if kind == "ready":
                self.child_pid = int(msg[1])
                self.ready = True
            elif kind == "res":
                res = msg[1]
                with self._lock:
                    if self.in_flight is not None and res["req_id"] == self.in_flight:
                        self.in_flight = None
                        elapsed = time.monotonic() - self._t_sent
                        if elapsed > self.timeout_s:
                            self.failed = f"timeout {self.timeout_s:.2f}s on req {res['req_id']}"
                        elif self.failed is None:
                            res["rtt_ms"] = round(elapsed * 1e3, 3)
                            self._result = res
                            self.stats["results"] += 1
                    else:
                        self.stats["dropped_req"] += 1
                        self.failed = "unexpected_reply"
            elif kind == "err":
                with self._lock:
                    if self.in_flight == msg[1]:
                        self.in_flight = None
                    self.stats["errors"] += 1
                    self.failed = f"child_error: {msg[2][:400]}"
            self._wake()
        self._wake()

    @property
    def usable(self) -> bool:
        return self.ready and self.failed is None

    @property
    def busy(self) -> bool:
        return self.in_flight is not None

    def check(self) -> str | None:
        """Detect timeout / death. Returns the (sticky) failure reason or None."""
        with self._lock:
            if self.failed is None:
                if not self._proc.is_alive():
                    self.failed = f"child_dead exitcode={self._proc.exitcode}"
                elif not self.ready and time.monotonic() - self._started > max(10.0, self.timeout_s):
                    self.failed = "startup_timeout"
                elif self.in_flight is not None and time.monotonic() - self._t_sent > self.timeout_s:
                    self.failed = f"timeout {self.timeout_s:.2f}s on req {self.in_flight}"
            return self.failed

    def submit(self, req: dict[str, Any]) -> bool:
        with self._lock:
            if not self.usable or self.in_flight is not None or self._result is not None:
                return False
            self.in_flight = int(req["req_id"])
            self._t_sent = time.monotonic()
            self._outbox.put_nowait(req)
            self.stats["submitted"] += 1
            return True

    def take_result(self) -> dict[str, Any] | None:
        with self._lock:
            res, self._result = self._result, None
        return res

    def stop(self, timeout_s: float = 1.0) -> None:
        self.failed = self.failed or "stopped"
        try:
            self._outbox.put_nowait(None)
        except queue.Full:
            # The queued request cannot be published. Discard it and stop the sender.
            try:
                self._outbox.get_nowait()
            except queue.Empty:
                pass
            self._outbox.put_nowait(None)
        self._proc.join(timeout_s)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(0.5)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(0.5)
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass
        self._reader.join(0.5)
        self._writer.join(0.5)
