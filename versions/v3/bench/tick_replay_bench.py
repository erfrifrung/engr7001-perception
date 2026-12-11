"""Replay benchmark for the WP3 live pose tick (policy step + calibration check), no ROS and no lab hardware.

Renders a deterministic 3-camera 848x480 sequence (wrist looking down, tripod and third oblique, as on the lab rig)
with fresh sensor noise every frame, then runs exactly what ``_tick_impl`` runs per frame for the pose path:
calibration plane check (rate-limited, as the node does) -> ``run_perception_epoch`` -> tracker update.

It reports per-stage timings (p50/p95) and a pose digest so an optimisation can be A/B tested for speed AND for
identical output. Use it to compare levers:

    python3 bench/tick_replay_bench.py --frames 90 --out /tmp/base.json
    WP3_FAST_POLICY=1 python3 bench/tick_replay_bench.py --frames 90 --out /tmp/fast.json --compare /tmp/base.json

``--scene`` picks the object layout (lab4 = four blocks incl. a flush pair, like the 10/11 Dec lab table).
``--npz DIR`` caches rendered frames so repeated runs skip rendering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

V3 = Path(__file__).resolve().parents[1]
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

from bench.scenes import box, render  # noqa: E402
from wp3_live import ViewInput, run_perception_epoch  # noqa: E402
from wp3_live.calib_check import CalibrationMonitor  # noqa: E402
from wp3_live.config import load_runtime_config  # noqa: E402
from wp3_live.dwell_gate import DwellStatus  # noqa: E402
from wp3_live.fusion_tracker import tracker_from_config  # noqa: E402
from wp3_live.geometry_cache import CameraModelCache  # noqa: E402

LIVE_CFG = V3 / "ros2_ws/src/wp3_live_perception/config/printed_jenga_live.json"
H, L, W = 0.015, 0.075, 0.025


def _look_at(pos, target=(0.0, 0.0, 0.0)):
    pos = np.asarray(pos, float)
    fwd = np.asarray(target, float) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    down /= np.linalg.norm(down)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, pos
    return T


def lab_cameras(width=848, height=480):
    """Wrist D435i ~0.48 m above the table, tripod ~0.64 m and third ~0.78 m oblique (10 Dec lab distances)."""
    cache = CameraModelCache()
    f = 0.7 * width   # ~D435 colour HFOV 69 deg
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])
    cw = cache.get("wrist", width, height, K, np.zeros(5), "wrist_color_optical_frame", 0.001)
    Tw = np.array([[1.0, 0, 0, 0.0], [0, -1.0, 0, 0.0], [0, 0, -1.0, 0.48], [0, 0, 0, 1]])
    cs = cache.get("tripod", width, height, K, np.zeros(5), "tripod_color_optical_frame", 0.001)
    Ts = _look_at((-0.42, -0.36, 0.30))
    ct = cache.get("third", width, height, K, np.zeros(5), "third_color_optical_frame", 0.001)
    Tt = _look_at((0.50, -0.45, 0.38))
    return (cw, Tw), (cs, Ts), (ct, Tt)


def scene_objects(name: str):
    col = (196, 170, 128)
    if name == "lab4":    # two loose blocks + a flush pair (one oversized region -> partition path)
        return [box(-0.07, -0.06, 15, 0, H, color=col), box(0.06, -0.07, -30, 0, H, color=col),
                box(0.0, 0.05 - (W + 0.0004) / 2, 5, 0, H, color=col), box(0.0, 0.05 + (W + 0.0004) / 2, 5, 0, H, color=col)]
    if name == "separated4":
        return [box(-0.07, -0.06, 15, 0, H, color=col), box(0.06, -0.07, -30, 0, H, color=col),
                box(-0.05, 0.07, 60, 0, H, color=col), box(0.07, 0.06, 90, 0, H, color=col)]
    if name == "triple_stack":
        return [box(-0.06, -0.05, 0, 0, H, color=col), box(0.0, 0.0 - W - 0.0005, 0, 0, H, color=col),
                box(0.0, 0.0, 0, 0, H, color=col), box(0.0, W + 0.0005, 0, 0, H, color=col),
                box(0.0, 0.0, 90, H, H, color=col)]
    raise KeyError(name)


def render_sequence(scene: str, frames: int, seed: int = 11, width=848, height=480):
    rng = np.random.default_rng(seed)
    cams = lab_cameras(width, height)
    objs = scene_objects(scene)
    noise = (0.0007, 0.0012, 0.0018)          # 10 Dec temporal sigma_Z per camera (wrist, tripod, third)
    out = []
    for _ in range(frames):
        fr = {}
        for (cam, T), role, nz in zip(cams, ("wrist", "tripod", "third"), noise):
            rgb, d = render(cam, T, objs, rng, noise_m=nz, hole_frac=0.03, edge_drop=0.1)
            fr[role] = (rgb, d)
        out.append(fr)
    return cams, out


def load_or_render(args):
    if args.npz:
        p = Path(args.npz) / f"{args.scene}_{args.frames}_{args.width}x{args.height}.npz"
        if p.exists():
            z = np.load(p)
            cams = lab_cameras(args.width, args.height)
            frames = [{r: (z[f"{r}_rgb_{i}"], z[f"{r}_d_{i}"]) for r in ("wrist", "tripod", "third")}
                      for i in range(args.frames)]
            return cams, frames
        cams, frames = render_sequence(args.scene, args.frames, width=args.width, height=args.height)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **{f"{r}_{k}_{i}": fr[r][j] for i, fr in enumerate(frames)
                       for r in ("wrist", "tripod", "third") for j, k in enumerate(("rgb", "d"))})
        return cams, frames
    return render_sequence(args.scene, args.frames, width=args.width, height=args.height)


def pose_digest(epochs_tracks) -> tuple[str, list]:
    rows = []
    for ep, tracks in epochs_tracks:
        rows.append({
            "status": ep.status, "mode": ep.fallback_mode,
            "poses": [[round(float(v), 9) for v in (*p.xy_m, p.z_top_m, p.yaw_rad, *p.dims_mm, p.fill)] for p in ep.poses],
            "src": list(ep.pose_sources), "amb": len(ep.ambiguous_clusters),
            "tracks": [[t.track_id, t.state, *[round(float(v), 9) for v in (*t.fit.xy_m, t.fit.z_top_m, t.fit.yaw_rad)]]
                       for t in tracks],
        })
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16], rows


def pct(a, q):
    return round(float(np.percentile(np.asarray(a, float), q)), 3) if len(a) else None


def _shm_finish(shm, tracker, now_list):
    """Wait for the oldest in-flight epoch and run the tracker on it (bench helper for --shm-tick)."""
    res = None
    while res is None:
        res = shm.poll(1.0)
    epoch_id, ep, wms = res
    now_s = now_list.pop(0)
    tracks = tracker.update(ep.poses, ep.pose_sources, ep.stamp_ns, now_s, side_fresh_global=True,
                            pose_side_visible=ep.pose_side_visible, free_space=ep.free_space)
    return epoch_id, ep, wms, list(tracks)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="lab4")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--policy", default="merged_corroborated")
    ap.add_argument("--no-third", action="store_true")
    ap.add_argument("--calib-check", choices=("on", "off"), default="on")
    ap.add_argument("--calib-mode", choices=("inline", "stagger", "background"), default="inline",
                    help="Lever 2 calibration check schedule")
    ap.add_argument("--shm-tick", action="store_true",
                    help="Lever 5: run the epoch in the shared-memory worker, overlapped with the next frame's calib check")
    ap.add_argument("--shm-cpus", default="", help="CPU list for the shm worker, e.g. 1,7")
    ap.add_argument("--main-load-ms", type=float, default=0.0,
                    help="simulate the node's own per-tick Python work (decode, publish, overlay) holding the GIL")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=1, help="loop the sequence N times (timings over all loops)")
    ap.add_argument("--npz", default="", help="cache dir for rendered frames")
    ap.add_argument("--profile", action="store_true", help="cProfile the timed loop (top 30 by tottime)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="RuntimeConfig override, e.g. --set enable_parallel_views=false")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="", help="baseline JSON from an earlier run: digest must match")
    args = ap.parse_args(argv)

    cams, frames = load_or_render(args)
    (cw, Tw), (cs, Ts), (ct, Tt) = cams
    overrides = {"enable_temporal_skip": False, "enable_v3_regions": False}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)
    cfg = load_runtime_config(str(LIVE_CFG), overrides=overrides)
    tracker = tracker_from_config(cfg)
    monitor = CalibrationMonitor(schedule=args.calib_mode)
    dwell = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")
    ref = (0.5 * (cfg.roi_xyz_min[0] + cfg.roi_xyz_max[0]), 0.5 * (cfg.roi_xyz_min[1] + cfg.roi_xyz_max[1]), 0.0)

    stages: dict[str, list[float]] = {}
    tick_ms, calib_ms, policy_ms, track_ms = [], [], [], []
    results = []
    period_ns = int(1e9 / 30.0)
    n_total = args.warmup + args.frames * args.repeat
    prof = None
    shm = None
    pending: list = []
    pending_now: list = []
    t_wall0 = time.perf_counter()
    if args.shm_tick:
        from wp3_live.affinity import parse_cpu_list
        from wp3_live.shm_tick import ShmTickWorker
        shm = ShmTickWorker(cfg, max_inflight=1, cpu_list=parse_cpu_list(args.shm_cpus) or None)
    for k in range(n_total):
        i = k % args.frames
        fr = frames[i]
        stamp = 1_000_000_000 + k * period_ns
        now_s = stamp * 1e-9 + 0.05
        wv = ViewInput("wrist", cw, fr["wrist"][0], fr["wrist"][1], Tw, stamp, stamp)
        sv = ViewInput("tripod", cs, fr["tripod"][0], fr["tripod"][1], Ts, stamp, stamp)
        tv = None if args.no_third else ViewInput("third", ct, fr["third"][0], fr["third"][1], Tt, stamp, stamp)
        if k == args.warmup and args.profile:
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        t0 = time.perf_counter()
        if args.calib_check == "on":
            monitor.begin_tick()
            for role, vi in (("wrist", wv), ("side", sv), ("third", tv)):
                if vi is not None:
                    monitor.observe(role, now_s, vi.depth_raw, vi.cam.rays_f32, vi.cam.depth_scale_m, vi.T_table_cam,
                                    ref_xyz_table=ref)
        if args.main_load_ms > 0:
            t_end = time.perf_counter() + args.main_load_ms * 1e-3
            while time.perf_counter() < t_end:
                pass
        t1 = time.perf_counter()
        if shm is not None:
            # overlapped: hand frame k to the worker, then finish frame k-1 (its result is usually ready)
            if shm.busy:
                pending.append(_shm_finish(shm, tracker, pending_now))
            shm.submit(wrist=wv, side=sv, third=tv, policy=args.policy, dwell=dwell, robot_links=None,
                       epoch_id=k + 1, config=cfg)
            pending_now.append(now_s)
            t2 = time.perf_counter()
            if k == n_total - 1:
                while shm.inflight:
                    pending.append(_shm_finish(shm, tracker, pending_now))
            t3 = time.perf_counter()
            if k == args.warmup - 1:
                t_wall0 = time.perf_counter()
            if k < args.warmup:
                pending.clear()
                continue
            calib_ms.append((t1 - t0) * 1e3)
            tick_ms.append((t3 - t0) * 1e3)
            continue
        ep = run_perception_epoch(wrist=wv, side=sv, config=cfg, policy=args.policy, dwell=dwell, epoch_id=k + 1,
                                  third=tv)
        t2 = time.perf_counter()
        tracks = tracker.update(ep.poses, ep.pose_sources, ep.stamp_ns, now_s, side_fresh_global=True,
                                pose_side_visible=ep.pose_side_visible, free_space=ep.free_space)
        t3 = time.perf_counter()
        if k == args.warmup - 1:
            t_wall0 = time.perf_counter()
        if k < args.warmup:
            continue
        calib_ms.append((t1 - t0) * 1e3)
        policy_ms.append((t2 - t1) * 1e3)
        track_ms.append((t3 - t2) * 1e3)
        tick_ms.append((t3 - t0) * 1e3)
        for kk, v in ep.stage_timings_ms.items():
            stages.setdefault(kk, []).append(float(v))
        if k < args.warmup + args.frames:
            results.append((ep, list(tracks)))
    wall_s = time.perf_counter() - t_wall0
    if shm is not None:
        # warm-up epochs were finished and dropped above; keep the first --frames results for the digest
        for (k_ep, ep, wms, trk) in pending:
            if k_ep > args.warmup and k_ep <= args.warmup + args.frames:
                results.append((ep, trk))
            if k_ep > args.warmup:
                policy_ms.append(wms)
                for kk, v in ep.stage_timings_ms.items():
                    stages.setdefault(kk, []).append(float(v))
        shm.close()
    if prof is not None:
        prof.disable()
        import pstats
        pstats.Stats(prof).sort_stats("tottime").print_stats(30)

    digest, rows = pose_digest(results)
    summary = {
        "scene": args.scene, "frames": args.frames, "repeat": args.repeat, "res": f"{args.width}x{args.height}",
        "third": not args.no_third, "calib_check": args.calib_check, "calib_mode": args.calib_mode, "policy": args.policy,
        "env": {k: v for k, v in os.environ.items() if k.startswith("WP3_")},
        "shm_tick": bool(args.shm_tick),
        "throughput_fps": round(args.frames * args.repeat / max(wall_s, 1e-9), 2),
        "tick_ms": {"p50": pct(tick_ms, 50), "p95": pct(tick_ms, 95), "max": pct(tick_ms, 100)},
        "policy_ms": {"p50": pct(policy_ms, 50), "p95": pct(policy_ms, 95)},
        "calib_ms": {"p50": pct(calib_ms, 50), "p95": pct(calib_ms, 95), "max": pct(calib_ms, 100)},
        "tracker_ms": {"p50": pct(track_ms, 50)},
        "stages_p50_ms": {k: pct(v, 50) for k, v in sorted(stages.items())},
        "n_poses_last": len(results[-1][0].poses) if results else 0,
        "status_last": results[-1][0].status if results else None,
        "digest": digest,
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({**summary, "rows": rows}, indent=1))
    if args.compare:
        base = json.loads(Path(args.compare).read_text())
        same = base["digest"] == digest
        print(f"[compare] digest {'IDENTICAL' if same else 'DIFFERENT'} ({base['digest']} vs {digest}); "
              f"tick p50 {base['tick_ms']['p50']} -> {summary['tick_ms']['p50']} ms, "
              f"p95 {base['tick_ms']['p95']} -> {summary['tick_ms']['p95']} ms")
        if not same:
            for i, (a, b) in enumerate(zip(base["rows"], rows)):
                if a != b:
                    print(f"[compare] first difference at frame {i}:\n  base {a}\n  new  {b}")
                    break
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
