"""Rate limit submissions to optional background perception workers."""

import time


class SubmitThrottle:
    """P0 pose-age fix: drop background submits that arrive sooner than ``period_s`` after the last accepted one.
    The stitcher / learned detector are advisory, but each submit costs GIL time and shared-GPU time that the 15 Hz
    geometry tick then waits for. period_s == 0 keeps the old behaviour; period_s < 0 disables submits entirely."""

    def __init__(self, worker, period_s: float):
        self._worker = worker
        self._period_s = float(period_s)
        self._last_submit = -float('inf')
        self.throttled = 0

    def submit(self, *a, **k):
        t = time.monotonic()
        if self._period_s < 0 or (self._period_s > 0 and t - self._last_submit < self._period_s):
            self.throttled += 1
            return None
        self._last_submit = t
        return self._worker.submit(*a, **k)

    def __getattr__(self, name):
        return getattr(self._worker, name)
