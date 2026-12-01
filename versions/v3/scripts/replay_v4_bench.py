#!/usr/bin/env python3
"""Offline replay benchmark for the WP3 V4 3-camera stitcher / geometry detector / boundaries (perception only).

Reads a rosbag2 (sqlite3) directly - no ROS graph, nothing that can command hardware - and feeds time-synchronised
RGB + aligned-depth pairs from the FIXED cameras through MultiViewEnvironmentStitcher, GPUObjectDetector,
GPUBoundaryGenerator and the WP3C v2 encoder, on identical inputs for every backend.

  python3 scripts/replay_v4_bench.py BAG_DIR --calib one-minute-calibration.json [--gpu off|auto|on]
         [--roles tripod third] [--max-sets 120] [--sync-ms 70] [--out results/replay_v4.json]

Camera extrinsics: table_from_optical = calib.transforms[<role>_link] @ link_from_optical (bag /tf_static).
The wrist camera is excluded unless the bag has joint states (its pose moves with the arm).
Reported per stage: backend, frames, p50/p95 latency (ms), throughput (sets/s, single worker), points, payload bytes,
and the pairing audit (camera pairs, sets assembled within --sync-ms, sets dropped).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from wp3_live.bag_reader import chain_tf, load_bag_fast  # noqa: E402
from wp3_live.gpu_boundary_generator import GPUBoundaryGenerator  # noqa: E402
from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher, encode_wp3c_binary  # noqa: E402
from wp3_live.gpu_object_detector import GPUObjectDetector  # noqa: E402
from wp3_live.rocm_venv_bridge import select_gpu_backend  # noqa: E402


def rays_from_info(info: dict) -> tuple[np.ndarray, np.ndarray]:
    K = np.asarray(info['K'], float).reshape(3, 3)
    w, h = int(info['width']), int(info['height'])
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rays = np.stack(((uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)), axis=-1).astype(np.float32)
    return rays, K


def pct(a, q):
    return round(float(np.percentile(a, q)), 2) if len(a) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--calib', required=True, help='Stage A json with transforms[<role>_link] (table_from_link)')
    ap.add_argument('--roles', nargs='+', default=['tripod', 'third'])
    ap.add_argument('--gpu', default='off', choices=('off', 'auto', 'on'))
    ap.add_argument('--max-sets', type=int, default=120)
    ap.add_argument('--sync-ms', type=float, default=70.0)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    gpu = select_gpu_backend(a.gpu)
    if not gpu.get('ok'):
        print(json.dumps({'error': f'--gpu {a.gpu} unavailable', 'gpu': gpu}, default=str))
        return 2
    t_load = time.perf_counter()
    bag = load_bag_fast(a.bag, [(r, f'/perception/{r}') for r in a.roles])
    load_s = time.perf_counter() - t_load
    calib = json.loads(Path(a.calib).read_text(encoding='utf-8'))

    cams = {}
    for r in a.roles:
        cs = bag.cameras[r]
        if not cs.pairs or cs.info is None:
            continue
        rays, K = rays_from_info(cs.info)
        optical = cs.info.get('frame_id') or f'{r}_color_optical_frame'
        T_link_opt = chain_tf(bag.tf_static, f'{r}_link', optical)
        T_table_link = np.asarray(calib['transforms'][f'{r}_link'], float)
        cams[r] = {'pairs': cs.pairs, 'rays': rays, 'K': K, 'T_table_cam': T_table_link @ T_link_opt,
                   'dropped': cs.dropped, 'n_pairs': len(cs.pairs)}
    if not cams:
        print(json.dumps({'error': 'no usable camera pairs'}))
        return 2

    # assemble synchronised sets keyed on the slowest camera
    ref = min(cams, key=lambda r: cams[r]['n_pairs'])
    sets, unsynced = [], 0
    for p in cams[ref]['pairs']:
        t = p['header_ns']
        s = {}
        for r, c in cams.items():
            best = min(c['pairs'], key=lambda q: abs(q['header_ns'] - t))
            if abs(best['header_ns'] - t) <= a.sync_ms * 1e6:
                s[r] = best
        if len(s) == len(cams):
            sets.append((t, s))
        else:
            unsynced += 1
    sets = sets[: a.max_sets]

    stitcher = MultiViewEnvironmentStitcher(use_gpu=bool(gpu.get('use_gpu')), stride=a.stride)
    det = GPUObjectDetector(use_gpu=bool(gpu.get('use_gpu')))
    bnd = GPUBoundaryGenerator(use_gpu=bool(gpu.get('use_gpu')))
    lat = {'stitch': [], 'encode': [], 'detect': [], 'boundary': [], 'total': []}
    pts, payload, per_view = [], [], []
    t_run0 = None
    for i, (t, s) in enumerate(sets):
        views = {r: {'depth_raw': p['depth_u16'], 'rgb_img': p['rgb'], 'rays_f32': cams[r]['rays'],
                     'depth_scale_m': 0.001, 'T_table_cam': cams[r]['T_table_cam']} for r, p in s.items()}
        if i == a.warmup:
            t_run0 = time.perf_counter()
            for v in lat.values():
                v.clear()
            pts.clear(); payload.clear()
        t0 = time.perf_counter()
        env = stitcher.stitch(views, q6=None, frame_id='jenga_table', mode='splats')
        t1 = time.perf_counter()
        pkt = encode_wp3c_binary(env, seq=i, stamp_ns=t, calib_epoch=0)
        t2 = time.perf_counter()
        dres = det.detect_from_points_and_views(env.pts_xyz, env.rgb_u8)
        t3 = time.perf_counter()
        bres = bnd.generate(env.pts_xyz, gpu_detections=dres['detections'])
        t4 = time.perf_counter()
        lat['stitch'].append((t1 - t0) * 1e3); lat['encode'].append((t2 - t1) * 1e3)
        lat['detect'].append((t3 - t2) * 1e3); lat['boundary'].append((t4 - t3) * 1e3); lat['total'].append((t4 - t0) * 1e3)
        pts.append(len(env.pts_xyz)); payload.append(len(pkt)); per_view.append(env.per_view_counts)
    run_s = time.perf_counter() - t_run0 if t_run0 else float('nan')
    n = len(lat['total'])
    bag_dur = (sets[-1][0] - sets[0][0]) / 1e9 if len(sets) > 1 else float('nan')
    rep = {
        'bag': str(a.bag), 'environment': 'offline replay, single worker', 'roles': list(cams),
        'wrist': 'excluded: no joint states/TF in bag, wrist pose unknown' if 'wrist' not in cams else 'included',
        'gpu': {k: v for k, v in gpu.items() if k != 'probe'}, 'stitch_backend': stitcher.backend,
        'detector_backend': det.backend, 'detector_learned': det.learned, 'boundary_backend': bnd.backend,
        'load_s': round(load_s, 1),
        'pairing': {r: {'rgbd_pairs': c['n_pairs'], 'dropped': c['dropped'],
                        'pair_hz': round(c['n_pairs'] / max(1e-9, (c['pairs'][-1]['header_ns'] - c['pairs'][0]['header_ns']) / 1e9), 2)}
                    for r, c in cams.items()},
        'sets_assembled': len(sets), 'sets_unsynced': unsynced, 'sync_ms': a.sync_ms,
        'recorded_set_rate_hz': round(len(sets) / bag_dur, 2) if bag_dur == bag_dur else None,
        'warmup_sets': a.warmup, 'measured_sets': n,
        'throughput_sets_per_s': round(n / run_s, 2) if n else None,
        'latency_ms': {k: {'p50': pct(v, 50), 'p95': pct(v, 95), 'max': round(max(v), 2) if v else None} for k, v in lat.items()},
        'points_p50': int(np.median(pts)) if pts else 0, 'wp3c_bytes_p50': int(np.median(payload)) if payload else 0,
        'per_view_points_last': per_view[-1] if per_view else {},
        'detections_last': dres['count'] if sets else 0, 'boundary_objects_last': len(bres['objects']) if sets else 0,
    }
    print(json.dumps(rep, indent=1, default=str))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
