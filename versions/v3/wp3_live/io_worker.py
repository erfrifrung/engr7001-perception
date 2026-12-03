"""Bounded asynchronous disk I/O worker so PNG encoding and JSONL flushing never spike live latency."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
from typing import Any, Callable

import cv2
import numpy as np


class AsyncIOArtifactWriter:
    """Single background daemon thread draining JSONL log writes and backpressure-bounded PNG saves."""

    def __init__(self, jsonl_path: Path | None, *, max_pending_png: int = 2, flush_every: int = 10) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.max_pending_png = max(1, int(max_pending_png))
        self.flush_every = max(1, int(flush_every))
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=256)
        self._lock = threading.Lock()
        self._pending_png = 0
        self.dropped_png = 0
        self.dropped_jsonl = 0
        self.written_png = 0
        self.failed_png = 0
        self._written_jsonl = 0
        self._stopped = False

        self._log_fh = None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.jsonl_path, "w", encoding="utf-8")

        self._thr = threading.Thread(target=self._run, name="wp3_async_io", daemon=True)
        self._thr.start()

    def write_jsonl(self, line: str) -> bool:
        if self._log_fh is None or self._stopped:
            return False
        try:
            self._q.put_nowait(("jsonl", line))
            return True
        except queue.Full:
            self.dropped_jsonl += 1
            return False

    def _reserve_png_slot(self) -> bool:
        with self._lock:
            if self._pending_png >= self.max_pending_png:
                self.dropped_png += 1
                return False
            self._pending_png += 1
            return True

    def _enqueue_png(self, kind: str, payload: Any) -> bool:
        try:
            self._q.put_nowait((kind, payload))
            return True
        except queue.Full:
            with self._lock:
                self._pending_png = max(0, self._pending_png - 1)
                self.dropped_png += 1
            return False

    def write_png(self, path: Path, bgr: np.ndarray, *, copy: bool = True) -> bool:
        """Queue an already-rendered image.  `copy=False` when the caller hands over a fresh array it won't reuse."""
        if self._stopped or not self._reserve_png_slot():
            return False
        arr = np.ascontiguousarray(bgr)
        return self._enqueue_png("png", (Path(path), arr.copy() if copy else arr))

    def submit_png_render(self, path: Path, render_fn: Callable[[], np.ndarray]) -> bool:
        """Queue a deferred render + PNG encode + write, so the hot loop pays neither the 3840x720 compose nor I/O.

        `render_fn` runs on the writer thread and must only read per-epoch objects that the caller will not
        mutate afterwards (live_node passes freshly decoded RGB arrays, the epoch result and the new track list).
        Bounded by the same `max_pending_png` budget as `write_png`; when full the frame is dropped, never queued.
        """
        if self._stopped or not self._reserve_png_slot():
            return False
        return self._enqueue_png("png_render", (Path(path), render_fn))

    def _run(self) -> None:
        pending_lines = 0
        while True:
            kind, payload = self._q.get()
            if kind == "stop":
                break
            if kind == "jsonl":
                if self._log_fh is not None:
                    self._log_fh.write(payload + "\n")
                    self._written_jsonl += 1
                    pending_lines += 1
                    if pending_lines >= self.flush_every or self._q.empty():
                        self._log_fh.flush()
                        pending_lines = 0
            elif kind in ("png", "png_render"):
                out_path, item = payload
                try:
                    bgr = item() if kind == "png_render" else item
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_path), bgr)
                    self.written_png += 1
                except Exception:  # noqa: BLE001  a bad overlay must never kill the writer thread
                    self.failed_png += 1
                finally:
                    with self._lock:
                        self._pending_png = max(0, self._pending_png - 1)

        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            finally:
                self._log_fh = None

    def stop(self, timeout_s: float = 2.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self._q.put(("stop", None), timeout=0.25)
        except queue.Full:
            pass
        if self._thr.is_alive():
            self._thr.join(timeout=timeout_s)
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
