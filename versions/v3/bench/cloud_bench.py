"""Lever 4 cloud benchmark: 3-camera stitch + WP3C encode, NumPy vs multi-core C++, with a byte-for-byte check.

    python3 bench/cloud_bench.py                          # 120k-point workspace cloud, threads 1,2,4,6
    python3 bench/cloud_bench.py --threads 6,12 --background
    python3 bench/cloud_bench.py --numpy                   # also time NumPy and check the payload bytes match

Scene: the synthetic lab4 frames of tick_replay_bench (848x480, three cameras at the 10 Dec lab poses).
Defaults reproduce the 120k-point configuration: stride 1, 2 mm workspace voxels, 0.6 x 0.6 m ROI.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

V3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", default="1,2,4,6")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--voxel-mm", type=float, default=2.0)
    ap.add_argument("--roi", default="0.30,0.30,0.55", help="roi_max x,y,z (roi_min is -x,-y,0)")
    ap.add_argument("--points", type=int, default=120000, help="max_points / workspace point limit")
    ap.add_argument("--background", action="store_true", help="include the context tier (background refresh frame)")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--numpy", action="store_true", help="also time the NumPy path and compare payload bytes")
    ap.add_argument("--npz", default="/tmp/wp3npz")
    args = ap.parse_args(argv)

    os.environ["WP3_STITCH_VOXEL_ROI_MM"] = str(args.voxel_mm)
    from bench.tick_replay_bench import load_or_render
    from wp3_live import cpp_policy
    from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher, encode_wp3c_binary

    ns = argparse.Namespace(scene="lab4", frames=6, width=848, height=480, npz=args.npz)
    cams, frames = load_or_render(ns)
    views = [{r: {"depth_raw": fr[r][1], "rgb_img": fr[r][0], "rays_f32": c.rays_f32, "depth_scale_m": 0.001,
                  "T_table_cam": T} for (c, T), r in zip(cams, ("wrist", "tripod", "third"))} for fr in frames]
    rx, ry, rz = (float(v) for v in args.roi.split(","))
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=args.stride, max_points=args.points,
                                      roi_min=(-rx, -ry, -0.02), roi_max=(rx, ry, rz))
    kw = dict(q6=[0.0, -0.5, -0.8, 0.0, 1.2, 0.0], include_background=args.background, split_normals=True,
              batch_readback=True, workspace_point_limit=args.points,
              background_point_limit=max(1, args.points // 5))

    def run(n):
        out, ts = [], []
        for k in range(n):
            t0 = time.perf_counter()
            env = st.stitch(views[k % len(views)], **kw)
            t1 = time.perf_counter()
            pk = encode_wp3c_binary(env, seq=1, stamp_ns=5, calib_epoch=3)
            ts.append(((t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3))
            out.append(pk)
        return np.asarray(ts), out, env

    ref = None
    if args.numpy:
        os.environ["WP3_CPP_CLOUD"] = "0"
        cpp_policy.refresh()
        ts, ref, env = run(len(views))
        print(f"numpy      stitch p50 {np.median(ts[:, 0]):7.2f} ms  encode {np.median(ts[:, 1]):5.2f} ms  "
              f"points {len(env.pts_xyz)}")
    os.environ["WP3_CPP_CLOUD"] = "1"
    cpp_policy.refresh()
    if cpp_policy.cloud_kernels() is None:
        print("C++ cloud kernels not available: run cpp/build_cpp_core.sh")
        return 1
    for thr in args.threads.split(","):
        os.environ["WP3_CLOUD_THREADS"] = thr
        run(3)                                           # warm the pool and buffers
        ts, out, env = run(args.frames)
        tot = ts.sum(axis=1)
        tm = st.last_cpp_timing
        same = ""
        if ref is not None:
            same = "  payload " + ("IDENTICAL" if all(out[k] == ref[k % len(ref)] for k in range(len(views))) else "DIFFERENT")
        print(f"cpp {int(thr):2d} thr stitch p50 {np.median(ts[:, 0]):7.2f} ms  encode {np.median(ts[:, 1]):5.2f} ms  "
              f"total p50 {np.median(tot):6.2f} p95 {np.percentile(tot, 95):6.2f} ms  "
              f"(extract {tm['extract_ms']:.1f}, fuse {tm['fuse_workspace_ms'] + tm['fuse_context_ms']:.1f})  "
              f"input {int(tm['input_points'])} -> {len(env.pts_xyz)} pts{same}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
