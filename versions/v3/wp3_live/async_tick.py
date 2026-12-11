"""Opt-in overlapped perception tick worker (``WP3_ASYNC_TICK=1``; default off = unchanged serial tick).

Why: the live node is GIL-bound (~46 ms tick: policy ~36 ms, SHM pixel copies ~4.5 ms, periodic plane check
10-30 ms, tracker/publish ~5 ms). Here a persistent child process does the pixel work and the policy, so the
parent keeps only frame selection (metadata), TF, the watchdog, the tracker and ROS I/O, and does the tracker +
publish of epoch N while the child computes N+1.

Design (avoids the mistakes of the 10 Dec ``tick_worker.py`` attempt):
- The child attaches READ-ONLY to the same C++ ingest segment and copies the selected slots itself. The parent
  sends only slot metadata (slot index + seq), never pixels; a slot overwritten in between is detected by its seq
  and that view is dropped for the epoch (reported as ``shm_slot_overwritten``).
- Latest-only, at most one request in flight. The parent never blocks: a reader thread receives results and
  wakes the tick; the tick takes the result, submits the next request immediately, then does tracker + publish.
- Every request/result carries ``req_id``, the frame stamps and the calibration epoch. Results for another
  request or another calibration epoch, or too old, are dropped by the node. The parent's watchdog / skew /
  health gates run on the parent side exactly as before.
- The periodic table-plane check runs in the child AFTER the result is sent (deferred, at most one camera per
  epoch); its sticky verdict (hysteresis ``mismatch``) gates fusion of the following epochs.
- Child death / timeout / error => ``failed`` is set and the node falls back to in-process serial ticks.
- Uses a socketpair Pipe and a spawned process only: nothing is created in /dev/shm, and the ingest segment
  (owned by wp3_cpp_ingest) is never unlinked. The child ignores SIGINT and exits on "stop" or parent EOF.
"""
from __future__ import annotations

import multiprocessing as mp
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
        self.defer_calib = bool(init.get("defer_calib", True))
        off = float(init.get("plane_max_offset_mm", 15.0))
        self.calib_monitor = CalibrationMonitor(plane=TablePlaneCheck(max_offset_mm=off, warn_offset_mm=min(6.0, off)))
        self.cam_cache = CameraModelCache()
        self.temporal_cache = EpochTemporalCache()
        self.dwell_gate = WristDwellGate(require_fk=self.cfg.require_fk_for_moving_wrist)
        self._pending_calib: list[tuple[str, Any]] = []
        self._calib_rr = 0
        self._calib_now_s = 0.0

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
        if rgb_d["seq"] != int(meta["rgb_seq"]) or dep_d["seq"] != int(meta["depth_seq"]):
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
        from .policies import run_perception_epoch

        t0 = time.perf_counter()
        if req["calib_epoch"] != self.cfg.calib_epoch:
            # same as the node's _on_calibration_change: new epoch string, plane monitor restarts
            self.cfg.calib_epoch = req["calib_epoch"]
            self.calib_monitor.reset()
            self._pending_calib = []
        for t, q in req.get("joints", ()):
            self.dwell_gate.push_joint_state(t, np.asarray(q, dtype=np.float64))
        for t, w in req.get("gyro", ()):
            self.dwell_gate.push_imu_gyro(t, np.asarray(w, dtype=np.float64))
        if client is not None:
            client.check_health()          # reconnects after a producer restart (generation change)
        views: dict[str, Any] = {}
        view_status: dict[str, str] = {}
        for role in ROLES:
            v = req["views"].get(role)
            if v is None:
                views[role] = None
                continue
            vi, why = self._view(client, role, v, int(req.get("generation", 0)))
            views[role] = vi
            if why:
                view_status[role] = why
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
        health_roles = set(req.get("health_roles", ROLES))
        now_s = float(req["now_s"])
        if self.calibration_check:
            if self.defer_calib:
                # verdicts so far gate fusion now; the (slow) plane fit itself runs after the reply
                self._pending_calib = [(r, views[r]) for r in ROLES if views[r] is not None and r in health_roles]
                self._calib_now_s = now_s
                for role, _ in self._pending_calib:
                    if self.calib_monitor.status(role) == "mismatch":
                        calib_rejected.append(role)
                    calib_diag[role] = self.calib_monitor.diagnostics(role)
            else:
                for role in ROLES:
                    vi = views[role]
                    if vi is None or role not in health_roles:
                        continue
                    st = self.calib_monitor.observe(role, now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m,
                                                    vi.T_table_cam, ref_xyz_table=self._ref())
                    calib_diag[role] = self.calib_monitor.diagnostics(role)
                    if st == "mismatch":
                        calib_rejected.append(role)
            for role in calib_rejected:
                views[role] = None
        t_calib = time.perf_counter()

        epoch = run_perception_epoch(
            wrist=views["wrist"], side=views["side"], config=self.cfg, policy=self.policy, dwell=dwell,
            robot_links=req.get("robot_links"), epoch_id=int(req["epoch_id"]), external_masks=None,
            temporal_cache=self.temporal_cache, third=views["third"],
        )
        for f in _STRIP_FIELDS:            # overlay-only image contexts: never ship them over the pipe
            if hasattr(epoch, f):
                setattr(epoch, f, None)
        t_pol = time.perf_counter()
        side = views["side"]
        return {
            "req_id": int(req["req_id"]), "epoch_id": int(req["epoch_id"]), "calib_epoch": self.cfg.calib_epoch,
            "stamps": dict(req.get("stamps", {})), "now_s": now_s,
            "epoch": epoch, "calib_rejected": calib_rejected, "calib_diag": calib_diag,
            "view_status": view_status, "present": {r: views[r] is not None for r in ROLES},
            "side_fresh_ok": bool(side is not None and side.is_fresh and not side.is_frozen and side.T_table_cam is not None),
            "dwell_stationary": bool(dwell is not None and dwell.stationary),
            "timings_ms": {"copy": round((t_copy - t0) * 1e3, 3), "dwell": round((t_dwell - t_copy) * 1e3, 3),
                           "calib": round((t_calib - t_dwell) * 1e3, 3), "policy": round((t_pol - t_calib) * 1e3, 3),
                           "total": round((t_pol - t0) * 1e3, 3)},
        }

    def run_deferred_calib(self) -> float:
        """One due plane check (round-robin over the cameras of the last epoch). Returns ms spent."""
        if not self._pending_calib:
            return 0.0
        t0 = time.perf_counter()
        n = len(self._pending_calib)
        for k in range(n):
            role, vi = self._pending_calib[(self._calib_rr + k) % n]
            st = self.calib_monitor._roles.get(role)
            if vi.T_table_cam is None or (st is not None and (self._calib_now_s - st.last_check_s) < self.calib_monitor.period_s):
                continue
            self.calib_monitor.observe(role, self._calib_now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m,
                                       vi.T_table_cam, ref_xyz_table=self._ref())
            self._calib_rr = (self._calib_rr + k + 1) % n
            break
        self._pending_calib = []
        return (time.perf_counter() - t0) * 1e3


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
                try:
                    state.run_deferred_calib()
                except Exception:  # noqa: BLE001  a failed plane fit leaves the verdict unchanged
                    state._pending_calib = []
    except (BrokenPipeError, EOFError, OSError):
        pass
    finally:
        if client is not None:
            client.close()          # unmap only; the segment belongs to wp3_cpp_ingest
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def async_result_drop_reason(res: dict[str, Any], ctx: dict[str, Any] | None, current_calib_epoch: str,
                             now_s: float, max_age_s: float) -> str | None:
    """Why a worker result must NOT be published (None = publish). Wrong request, old calibration, or too old."""
    if ctx is None or ctx.get("req_id") != res.get("req_id"):
        return "request_mismatch"
    if res.get("calib_epoch") != current_calib_epoch or ctx.get("calib_epoch") != current_calib_epoch:
        return "calibration_epoch"
    fs = ctx.get("frame_stamp_ns")
    if fs is not None and (now_s - fs * 1e-9) > max_age_s:
        return "too_old"
    return None


# ----------------------------------------------------------------------------------------------- parent side
class AsyncTickWorker:
    """Parent handle: non-blocking submit / take_result, reader thread, timeout + death detection."""

    def __init__(self, *, shm_name: str | None, cfg, policy: str, calibration_check: bool = True,
                 plane_max_offset_mm: float = 15.0, defer_calib: bool = True, timeout_s: float = 1.0,
                 on_result: Callable[[], None] | None = None, log: Callable[[str], None] = print) -> None:
        self.timeout_s = float(timeout_s)
        self._on_result = on_result
        self._log = log
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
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
                "plane_max_offset_mm": plane_max_offset_mm, "defer_calib": defer_calib}
        self._proc = ctx.Process(target=_child_main, args=(child_conn, init), name="wp3_async_tick", daemon=True)
        self._proc.start()
        child_conn.close()
        self._reader = threading.Thread(target=self._read_loop, name="wp3_async_tick_rx", daemon=True)
        self._reader.start()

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
                        res["rtt_ms"] = round((time.monotonic() - self._t_sent) * 1e3, 3)
                        self._result = res          # latest-only slot
                        self.stats["results"] += 1
                    else:
                        self.stats["dropped_req"] += 1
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
        if self.failed is None:
            if not self._proc.is_alive():
                self.failed = f"child_dead exitcode={self._proc.exitcode}"
            elif self.in_flight is not None and (time.monotonic() - self._t_sent) > self.timeout_s:
                self.failed = f"timeout {self.timeout_s:.2f}s on req {self.in_flight}"
        return self.failed

    def submit(self, req: dict[str, Any]) -> bool:
        if not self.usable or self.in_flight is not None:
            return False
        with self._lock:
            self.in_flight = int(req["req_id"])
            self._t_sent = time.monotonic()
        try:
            with self._send_lock:
                self._conn.send(("req", req))
        except (BrokenPipeError, OSError) as exc:
            self.failed = f"send_failed {exc!r}"
            return False
        self.stats["submitted"] += 1
        return True

    def take_result(self) -> dict[str, Any] | None:
        with self._lock:
            res, self._result = self._result, None
        return res

    def stop(self, timeout_s: float = 1.0) -> None:
        try:
            with self._send_lock:
                self._conn.send(("stop",))
        except Exception:  # noqa: BLE001
            pass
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
        if self.failed is None:
            self.failed = "stopped"
