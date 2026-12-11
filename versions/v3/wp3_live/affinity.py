"""Lever 3: pin each WP3 process to its own CPU cores.

Off unless an env var or node parameter names a CPU list. Lists use the ``taskset -c`` syntax: ``"0-2,6"``.

=====================  ==================================  ===============================================
process                env var                             typical Ryzen 5 5600 split (6 cores/12 threads)
=====================  ==================================  ===============================================
pose node (wp3_live)   ``WP3_CPU_POSE``                    ``0,6,1,7``     (2 physical cores)
layered cloud node     ``WP3_CPU_CLOUD``                   ``2-4,8-10``    (3 physical cores)
shm tick worker        ``WP3_CPU_TICK_WORKER``             ``1,7``         (Lever 5 only)
C++ ingest             ``taskset -c 5,11 <ingest cmd>``    ``5,11``
=====================  ==================================  ===============================================

On Linux, logical CPU n and n+6 are the two SMT threads of one core on a 5600; check with
``lscpu -e`` on the lab PC before copying these lists.

``pin_current_process(role)`` also returns the list, so callers can size thread pools to it
(the cloud node passes ``len(cpus)`` as the C++ stitcher thread count when ``WP3_CLOUD_THREADS`` is unset).
"""

from __future__ import annotations

import os

ENV_BY_ROLE = {
    "pose": "WP3_CPU_POSE",
    "cloud": "WP3_CPU_CLOUD",
    "tick_worker": "WP3_CPU_TICK_WORKER",
}


def parse_cpu_list(spec: str | None) -> list[int]:
    """Parse ``"0-2,6"`` into ``[0, 1, 2, 6]``. Empty or ``None`` gives ``[]``."""
    out: list[int] = []
    if not spec:
        return out
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"bad cpu range {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    seen: set[int] = set()
    uniq = []
    for c in out:
        if c < 0:
            raise ValueError(f"negative cpu {c}")
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def cpus_for(role: str, override: str | None = None) -> list[int]:
    spec = override if override else os.environ.get(ENV_BY_ROLE.get(role, ""), "")
    return parse_cpu_list(spec)


def pin_current_process(role: str, override: str | None = None, *, logger=None) -> list[int]:
    """Pin this process (all its threads, present and future) to the role's CPU list.

    Returns the list actually applied, or ``[]`` when nothing was configured or pinning is unsupported.
    CPUs that do not exist on this machine are dropped with a warning rather than failing the launch.
    """
    cpus = cpus_for(role, override)
    if not cpus or not hasattr(os, "sched_setaffinity"):
        return []
    try:
        allowed = set(os.sched_getaffinity(0))
    except OSError:
        allowed = set(range(os.cpu_count() or 1))
    use = [c for c in cpus if c in allowed]
    dropped = [c for c in cpus if c not in allowed]
    if dropped and logger is not None:
        logger.warning(f"[affinity] {role}: CPUs {dropped} not available here, ignored")
    if not use:
        return []
    # sched_setaffinity(0) only covers the calling thread (new threads inherit it), so also pin every
    # thread that already exists (DDS, executor, pools started before this call).
    os.sched_setaffinity(0, use)
    try:
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), use)
            except OSError:
                pass
    except OSError:
        pass
    if logger is not None:
        logger.info(f"[affinity] {role} pinned to CPUs {use}")
    return use
