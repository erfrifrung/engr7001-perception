#!/usr/bin/env python3
"""Check (and optionally wait for) the C++ ingest's cameras straight from shared memory (11 Dec 2026).

No ROS needed, read-only, safe to run while the twin is live. Use it after launching with ``--cpp-ingest on``
to see why a camera (usually the tripod at start-up) is missing, instead of guessing:

    python3 tools/check_ingest.py                          # one-shot table for wrist, tripod, third
    python3 tools/check_ingest.py --wait 20                # wait up to 20 s for every listed view (exit 0 = ready)
    python3 tools/check_ingest.py --views wrist,tripod     # two-camera run
    python3 tools/check_ingest.py --watch                  # refresh once a second until Ctrl+C

Reasons printed per view:
  no_frames_received       topic never arrived: camera node not running, wrong namespace, or USB enumeration
  stream_stalled           frames arrived, then stopped (USB drop / camera node crash): restart that camera
  frames_dropped_oversize  above 1280x720: change the camera profile
  waiting_camera_info      frames OK but no valid CameraInfo yet
Exit code: 0 all listed views ready, 1 not ready (or timed out), 2 ingest not running.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wp3_live.shm_ingest_client import ShmIngestClient  # noqa: E402


def snapshot(client: ShmIngestClient, views: list[str], max_age_ms: float) -> tuple[int, dict]:
    alive, tel = client.check_health()
    if not tel.get("connected"):
        return 2, {"ingest": tel}
    per = {v: client.view_status(v, max_age_ms=max_age_ms) for v in views}
    code = 0 if alive and all(p["ready"] for p in per.values()) else 1
    return code, {"ingest": tel, "views": per}


def render(rep: dict) -> str:
    ing = rep["ingest"]
    if not ing.get("connected"):
        return f"ingest NOT RUNNING ({ing.get('reason')}, {ing.get('shm')}): start it with --cpp-ingest on"
    lines = [f"ingest pid {ing['producer_pid']} heartbeat {ing['heartbeat_age_ms']} ms"
             f"{'' if ing.get('alive') else '  <-- STALE (ingest hung or killed)'}"]
    for name, v in rep["views"].items():
        state = "READY" if v["ready"] else f"MISSING {','.join(v.get('missing', []))} ({v.get('reason', '')})"
        lines.append(f"  {name:7s} {state:55s} rgb age {v.get('rgb_age_ms')} ms rx {v.get('rgb_rx')} | "
                     f"depth age {v.get('depth_age_ms')} ms rx {v.get('depth_rx')} | info {v.get('camera_info')}"
                     f" | oversize {v.get('dropped_oversize')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", default="wrist,tripod,third")
    ap.add_argument("--shm", default="", help="segment name (default /wp3_ingest_v1_d$ROS_DOMAIN_ID)")
    ap.add_argument("--max-age-ms", type=float, default=1000.0)
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for all views (0 = one-shot)")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    views = [v.strip() for v in a.views.split(",") if v.strip()]
    client = ShmIngestClient(shm_name=a.shm)
    deadline = time.monotonic() + max(0.0, a.wait)
    try:
        while True:
            code, rep = snapshot(client, views, a.max_age_ms)
            done = code == 0 or (not a.watch and time.monotonic() >= deadline)
            if done or a.watch:
                print(json.dumps(rep, indent=1) if a.json else render(rep), flush=True)
            if done and not a.watch:
                return code
            time.sleep(1.0 if a.watch else 0.25)
    except KeyboardInterrupt:
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
