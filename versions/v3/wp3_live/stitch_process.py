"""Out-of-process 3-camera stitcher (8 Dec 2026, hardened for concurrency, FD hygiene, and ROCm VRAM).

Why: on 4 Dec the live stitcher took 224-265 ms per frame inside the WP3 node, but only ~28 ms when run alone. The
difference is the Python GIL: the 15 Hz block-solver tick, the detector/boundary workers and the stitcher all share
one interpreter, so the stitcher's many short NumPy/torch launches queue behind the tick. Running the stitcher in its
own process gives it its own interpreter (and its own HIP context on the same GPU), so it runs at its isolated speed
and the tick gets the GIL back.

Hardening (8 Dec):
- AutoStitchWorker serialises fallback creation under ``self._lock`` and grabs the active worker reference under the
  lock while doing pipe/worker I/O outside it (safe across MultiThreadedExecutor timer/tick threads).
- ProcessStitchWorker.stop() is idempotent and closes ``_tx`` and ``_rx`` pipes after joining the I/O thread (zero FD
  leaks across restarts or tests).
- ``make_stitch_worker(..., use_gpu=...)`` lets the parent avoid initialising a duplicate ROCm/HIP context unless the
  child actually fails and falls back to in-process stitching.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection
from typing import Any, Mapping

import numpy as np

from .gpu_env_stitcher import AsyncStitchWorker, MultiViewEnvironmentStitcher, StitchedEnvironment, encode_wp3c_binary
from .advisory_process import optional_gpu_lock

_STARTUP_TIMEOUT_S = float(os.environ.get('WP3_STITCH_PROCESS_STARTUP_S', '60'))


# ----------------------------------------------------------------------------------------------- array framing
def _send_array(conn: Connection, a: np.ndarray) -> None:
    a = np.ascontiguousarray(a)
    conn.send((a.dtype.str, a.shape))
    conn.send_bytes(a.reshape(-1).view(np.uint8) if a.size else b'')


def _recv_array(conn: Connection) -> np.ndarray:
    dt, shape = conn.recv()
    buf = conn.recv_bytes()
    return np.frombuffer(buf, dtype=np.dtype(dt)).reshape(shape)


def _view_parts(view: Any):
    """(depth_raw, rgb_img, rays_f32, depth_scale_m, T_table_cam) of a ViewInput or a dict, like the stitcher."""
    if isinstance(view, Mapping):
        return (view['depth_raw'], view['rgb_img'], view['rays_f32'], float(view.get('depth_scale_m', 0.001)),
                view.get('T_table_cam'))
    return view.depth_raw, view.rgb_img, view.cam.rays_f32, float(view.cam.depth_scale_m), view.T_table_cam


# ----------------------------------------------------------------------------------------------- child process
def _child_main(rx_fd: int, tx_fd: int) -> int:
    rx = Connection(rx_fd, writable=False)
    tx = Connection(tx_fd, readable=False)
    try:
        try:
            os.nice(int(os.environ.get('WP3_STITCH_PROCESS_NICE', '0')))
        except Exception:
            pass
        params = rx.recv()
        try:
            import torch  # noqa: F401
            torch.set_num_threads(max(1, int(os.environ.get('WP3_STITCH_PROCESS_THREADS', '2'))))
        except Exception:
            pass
        st = MultiViewEnvironmentStitcher(use_gpu=bool(params['use_gpu']), stride=1)
        st.stride = 1                                  # the parent sub-samples before the pipe
        st.voxel_roi_m = params['voxel_roi_m']
        st.voxel_env_m = params['voxel_env_m']
        st.max_points = params['max_points']
        tx.send(('ready', st.backend, os.getpid()))
        rays: dict[Any, np.ndarray] = {}
        while True:
            try:
                msg = rx.recv()
            except (EOFError, OSError):
                return 0
            kind = msg[0]
            if kind == 'stop':
                return 0
            if kind == 'rays':
                rays[msg[1]] = _recv_array(rx)
                continue
            if kind != 'job':
                continue
            _, seq, stamp_ns, epoch, kw, metas = msg
            views: dict[str, Any] = {}
            for role, meta in metas.items():
                if meta is None:
                    views[role] = None
                    continue
                depth = _recv_array(rx)
                rgb = _recv_array(rx)
                views[role] = {'depth_raw': depth, 'rgb_img': rgb, 'rays_f32': rays[meta['ray_key']],
                               'depth_scale_m': meta['scale'], 'T_table_cam': meta['T']}
            try:
                with optional_gpu_lock(bool(params['use_gpu'])):
                    env = st.stitch(views, **kw)
                pkt = encode_wp3c_binary(env, seq=seq, stamp_ns=stamp_ns, calib_epoch=epoch)
            except Exception as e:  # noqa: BLE001  (report, keep serving)
                tx.send(('error', seq, repr(e)))
                continue
            tx.send(('done', seq, stamp_ns, env.frame_id, env.mode, env.backend, env.latency_ms, env.per_view_counts,
                     env.masked_robot_points))
            for a in (env.pts_xyz, env.rgb_u8, env.normals, env.conf_f32, env.triangles_u32):
                _send_array(tx, a)
            tx.send_bytes(pkt)
    finally:
        for conn in (rx, tx):
            try:
                conn.close()
            except Exception:
                pass


# ----------------------------------------------------------------------------------------------- parent side
class ProcessStitchWorker:
    """Latest-frame-only stitcher in a child process; same API as AsyncStitchWorker."""

    def __init__(self, stitcher: MultiViewEnvironmentStitcher, *, use_gpu: bool | None = None, log=print) -> None:
        self.stitcher = stitcher               # parameters (and the in-process fallback if the child dies)
        self.stride = max(1, int(stitcher.stride))
        self.log = log
        self.dropped = 0
        self.done = 0
        self.ipc_ms = 0.0
        self.child_backend = 'starting'
        self.failed: str | None = None
        self._lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._stopped = False
        self._job = None
        self._result = None
        self._ev = threading.Event()
        self._stop = threading.Event()
        self._sent_rays: set = set()
        if use_gpu is None:
            child_gpu = bool(stitcher._torch is not None and stitcher._device is not None
                             and stitcher._device.type == 'cuda')
        else:
            child_gpu = bool(use_gpu)
        self._child_use_gpu = child_gpu
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        env = dict(os.environ)
        paths = [p for p in sys.path if p and os.path.isdir(p)]
        env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(paths + env.get('PYTHONPATH', '').split(os.pathsep)))
        env.setdefault('OMP_NUM_THREADS', '2')
        try:
            self._proc = subprocess.Popen(
                [sys.executable, '-c', 'import sys; from wp3_live.stitch_process import _child_main; '
                                       f'sys.exit(_child_main({p2c_r}, {c2p_w}))'],
                pass_fds=(p2c_r, c2p_w), env=env, close_fds=True)
        except Exception:
            for fd in (p2c_r, p2c_w, c2p_r, c2p_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        os.close(p2c_r)
        os.close(c2p_w)
        self._tx = Connection(p2c_w, readable=False)
        self._rx = Connection(c2p_r, writable=False)
        try:
            self._tx.send({'use_gpu': child_gpu,
                           'voxel_roi_m': float(stitcher.voxel_roi_m), 'voxel_env_m': float(stitcher.voxel_env_m),
                           'max_points': int(stitcher.max_points)})
        except Exception:
            self.stop()
            raise
        self._thr = threading.Thread(target=self._loop, name='wp3_stitch_proc_io', daemon=True)
        self._thr.start()

    # same API as AsyncStitchWorker
    def submit(self, views, *, seq, stamp_ns, calib_epoch, **kw) -> None:
        if self._stop.is_set():
            return
        with self._lock:
            if self._job is not None:
                self.dropped += 1
            self._job = (views, seq, stamp_ns, calib_epoch, kw)
        self._ev.set()

    def poll(self):
        with self._lock:
            res, self._result = self._result, None
        return res

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
            self._stop.set()
            self._ev.set()
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            if getattr(self, '_thr', None) is not None and self._thr.is_alive():
                self._thr.join(timeout=1.0)
            for conn in (getattr(self, '_tx', None), getattr(self, '_rx', None)):
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    @property
    def alive(self) -> bool:
        return self.failed is None and self._proc.poll() is None

    # io thread: all blocking pipe calls happen here and release the GIL while they wait
    def _loop(self) -> None:
        try:
            if not self._rx.poll(_STARTUP_TIMEOUT_S):
                raise RuntimeError(f'stitch process did not start within {_STARTUP_TIMEOUT_S:.0f} s')
            tag, backend, pid = self._rx.recv()
            self.child_backend = f'{backend}+proc'
            self.log(f'stitcher runs in its own process (pid {pid}, backend {backend})')
            while not self._stop.is_set():
                if not self._ev.wait(timeout=0.1):
                    if self._proc.poll() is not None:
                        raise RuntimeError(f'stitch process exited ({self._proc.returncode})')
                    continue
                self._ev.clear()
                with self._lock:
                    job, self._job = self._job, None
                if job is None:
                    continue
                self._run_job(*job)
        except Exception as e:  # noqa: BLE001
            if not self._stop.is_set():
                self.failed = repr(e)
                self.log(f'stitch process failed ({e!r}); the in-process stitcher takes over')

    def _run_job(self, views, seq, stamp_ns, epoch, kw) -> None:
        t0 = time.perf_counter()
        s = self.stride
        metas: dict[str, Any] = {}
        arrays: list[tuple[np.ndarray, np.ndarray]] = []
        for role, v in views.items():
            if v is None:
                metas[role] = None
                continue
            depth, rgb, rays, scale, T = _view_parts(v)
            if T is None or depth is None or rgb is None:
                metas[role] = None
                continue
            key = (role, rays.shape[0], rays.shape[1], s, float(rays[0, 0, 0]), float(rays[-1, -1, 1]))
            if key not in self._sent_rays:
                self._tx.send(('rays', key))
                _send_array(self._tx, np.asarray(rays, dtype=np.float32)[::s, ::s])
                self._sent_rays.add(key)
            metas[role] = {'ray_key': key, 'scale': scale, 'T': np.asarray(T, dtype=np.float64)}
            arrays.append((np.asarray(depth)[::s, ::s], np.asarray(rgb)[::s, ::s]))
        if not arrays:
            return
        self._tx.send(('job', seq, stamp_ns, epoch, kw, metas))
        for d, c in arrays:
            _send_array(self._tx, d)
            _send_array(self._tx, c)
        msg = self._rx.recv()
        if msg[0] == 'error':
            self.log(f'stitch process: frame {msg[1]} failed: {msg[2]}')
            return
        _, r_seq, r_stamp, frame_id, mode, backend, lat_ms, per_view, masked = msg
        pts, rgb_u8, nrm, conf, tris = (_recv_array(self._rx) for _ in range(5))
        pkt = self._rx.recv_bytes()
        t1 = time.perf_counter()
        self.ipc_ms = round((t1 - t0) * 1000.0 - float(lat_ms), 2)
        env = StitchedEnvironment(
            pts_xyz=pts, rgb_u8=rgb_u8, normals=nrm, conf_f32=conf, triangles_u32=tris, frame_id=frame_id, mode=mode,
            backend=f'{backend}+proc', latency_ms=float(lat_ms), per_view_counts=per_view,
            masked_robot_points=int(masked))
        with self._lock:
            self._result = (env, pkt, r_seq, r_stamp)
            self.done += 1


class AutoStitchWorker:
    """The process worker while it is healthy; the in-process thread worker otherwise (same API, thread-safe)."""

    def __init__(self, stitcher: MultiViewEnvironmentStitcher, *, use_gpu: bool | None = None, log=print) -> None:
        self.stitcher = stitcher
        self._desired_use_gpu = use_gpu
        self.log = log
        self._lock = threading.Lock()
        self._stopping = False
        self._proc: ProcessStitchWorker | None = None
        self._thread: AsyncStitchWorker | None = None
        try:
            self._proc = ProcessStitchWorker(stitcher, use_gpu=use_gpu, log=log)
        except Exception as e:  # noqa: BLE001
            log(f'stitch process could not start ({e!r}); using the in-process stitcher')
            self._thread = self._make_fallback_thread()

    def _make_fallback_thread(self) -> AsyncStitchWorker:
        st = self.stitcher
        if self._desired_use_gpu and not (st._torch is not None and st._device is not None and st._device.type == 'cuda'):
            st = MultiViewEnvironmentStitcher(use_gpu=True, stride=st.stride)
            st.voxel_roi_m = self.stitcher.voxel_roi_m
            st.voxel_env_m = self.stitcher.voxel_env_m
            st.max_points = self.stitcher.max_points
            self.stitcher = st
        return AsyncStitchWorker(st)

    @property
    def mode(self) -> str:
        with self._lock:
            return 'process' if self._thread is None else 'thread'

    def _active(self):
        old_proc = None
        with self._lock:
            if self._stopping:
                return None
            if self._thread is None and self._proc is not None and self._proc.failed is not None:
                old_proc = self._proc
                self._thread = self._make_fallback_thread()
            worker = self._thread if self._thread is not None else self._proc
        if old_proc is not None:
            old_proc.stop()
        return worker

    @property
    def dropped(self) -> int:
        with self._lock:
            p, t = self._proc, self._thread
        return (p.dropped if p else 0) + (t.dropped if t else 0)

    @property
    def done(self) -> int:
        with self._lock:
            p, t = self._proc, self._thread
        return (p.done if p else 0) + (t.done if t else 0)

    @property
    def ipc_ms(self) -> float:
        with self._lock:
            p, t = self._proc, self._thread
        return p.ipc_ms if (p is not None and t is None) else 0.0

    def submit(self, views, **kw) -> None:
        w = self._active()
        if w is not None:
            w.submit(views, **kw)

    def poll(self):
        w = self._active()
        return w.poll() if w is not None else None

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            p, t = self._proc, self._thread
        if p is not None:
            p.stop()
        if t is not None:
            t.stop()


def make_stitch_worker(stitcher: MultiViewEnvironmentStitcher, *, use_gpu: bool | None = None, log=print):
    """WP3_STITCH_PROCESS=1 (default): AutoStitchWorker (child process, thread fallback). 0: the old thread worker."""
    if os.environ.get('WP3_STITCH_PROCESS', '1').strip().lower() in ('0', 'off', 'false', 'no'):
        if use_gpu and not (stitcher._torch is not None and stitcher._device is not None and stitcher._device.type == 'cuda'):
            st = MultiViewEnvironmentStitcher(use_gpu=True, stride=stitcher.stride)
            st.voxel_roi_m = stitcher.voxel_roi_m
            st.voxel_env_m = stitcher.voxel_env_m
            st.max_points = stitcher.max_points
            stitcher = st
        return AsyncStitchWorker(stitcher)
    return AutoStitchWorker(stitcher, use_gpu=use_gpu, log=log)
