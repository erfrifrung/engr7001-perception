from wp3_live.advisory import SubmitThrottle


class _W:
    def __init__(self):
        self.n = 0
        self.dropped = 7

    def submit(self, *a, **k):
        self.n += 1


def test_zero_period_is_passthrough():
    w = _W(); t = SubmitThrottle(w, 0.0)
    for _ in range(5):
        t.submit(1)
    assert w.n == 5 and t.dropped == 7


def test_period_limits_rate():
    w = _W(); t = SubmitThrottle(w, 10.0)
    for _ in range(5):
        t.submit(1)
    assert w.n == 1 and t.throttled == 4


def test_negative_disables():
    w = _W(); t = SubmitThrottle(w, -1.0)
    t.submit(1)
    assert w.n == 0
