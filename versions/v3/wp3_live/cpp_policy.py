"""Opt-in switch for the Lever 1 C++ policy-step kernels (cpp/wp3_policy_kernels.cpp).

``WP3_CPP_POLICY=1`` routes the hot policy-step loops (deprojection, heightmap, depth cues, bilinear RGB
sampling, stripe peaks, coarse RGB gate, small medians) through bit-exact C++ kernels in ``_wp3_cpp_core``.
Default off. ``tests/test_cpp_policy_parity.py`` checks every kernel against the NumPy reference, and
``bench/tick_replay_bench.py --compare`` checks the published poses are identical.

The flag is read once per process (call ``refresh()`` after changing the environment in tests).
"""
from __future__ import annotations

import os
from typing import Any

_PK: Any | None = None
_READ = False


def refresh() -> None:
    global _READ, _PK, _CK_READ, _CK
    _READ = False
    _PK = None
    _CK_READ = False
    _CK = None


def policy_kernels() -> Any | None:
    """The C++ module when WP3_CPP_POLICY is on and the module has the ABI 2 kernels, else None."""
    global _PK, _READ
    if _READ:
        return _PK
    _READ = True
    _PK = None
    if os.environ.get("WP3_CPP_POLICY", "0").strip().lower() not in ("1", "true", "on", "yes"):
        return None
    from .cpp_bridge import get_cpp_core
    mod = get_cpp_core()
    if mod is not None and int(getattr(mod, "ABI_VERSION", 0)) >= 2 and hasattr(mod, "depth_cues_batch"):
        _PK = mod
    return _PK


_CK: Any | None = None
_CK_READ = False


def cloud_kernels() -> Any | None:
    """Lever 4: the multi-core C++ cloud stitcher/encoder when WP3_CPP_CLOUD=1 (default off), else None.

    Only replaces the CPU (NumPy) stitcher path; a ROCm/CUDA Torch stitcher keeps its GPU path."""
    global _CK, _CK_READ
    if _CK_READ:
        return _CK
    _CK_READ = True
    _CK = None
    if os.environ.get("WP3_CPP_CLOUD", "0").strip().lower() not in ("1", "true", "on", "yes"):
        return None
    from .cpp_bridge import get_cpp_core
    mod = get_cpp_core()
    if mod is not None and hasattr(mod, "stitch_cloud"):
        _CK = mod
    return _CK


def cloud_threads() -> int:
    """Worker threads for the C++ cloud kernels (WP3_CLOUD_THREADS, default 3 of the Ryzen 5600's 6 cores)."""
    try:
        return max(1, min(16, int(os.environ.get("WP3_CLOUD_THREADS", "3"))))
    except ValueError:
        return 3


_DOT3: tuple[int, int] | None = None


def blas_dot3_codes() -> tuple[int, int]:
    """(gemm, gemv) evaluation-order codes for the C++ 3-term dot products.

    NumPy sends float32 ``(N, 3) @ (3, 3)`` and ``(N, 3) @ (3,)`` to BLAS, whose kernels may use FMA in a
    machine-specific order. This probes the installed BLAS once with random data and picks the C++ order that
    reproduces it bit for bit (code 0 = plain left-to-right if none matches)."""
    global _DOT3
    if _DOT3 is not None:
        return _DOT3
    import numpy as np
    from .cpp_bridge import get_cpp_core
    mod = get_cpp_core()
    if mod is None or not hasattr(mod, "dot3_probe"):
        _DOT3 = (0, 0)
        return _DOT3
    rng = np.random.default_rng(12345)
    x = rng.normal(size=(4096, 3)).astype(np.float32)
    M = rng.normal(size=(3, 3)).astype(np.float32)
    v = rng.normal(size=3).astype(np.float32)
    ref_gemm = (x @ M.T)[:, 1]
    ref_gemv = x @ v
    codes = range(13)

    def pick(ref, y):
        for c in codes:
            if np.array_equal(mod.dot3_probe(x, np.ascontiguousarray(y), c), ref):
                return c
        return 0
    _DOT3 = (pick(ref_gemm, M[1]), pick(ref_gemv, v))
    return _DOT3
