"""WP3 error-budget Monte Carlo: how much calibration / depth error can the real pipeline absorb and still meet
the WP3 acceptance gates (3 mm XY, 2 mm Z, 2 deg yaw per block)?

Each trial draws one scene from bench/scenes.py's families, renders it with the repo's own ray-caster, applies a
stereo-style depth noise (sigma = k * z^2 * subpixel / (f_px * baseline), i.e. grows with range squared like a
RealSense D4xx) plus holes / edge dropout, perturbs the camera->table transforms handed to the pipeline (the render
keeps the true ones), runs run_perception_epoch in-process and scores every ground-truth block.

A block PASSES only if a published pose is matched to it (Hungarian on 3D centre, 15 mm gate) AND
|xy error| <= 3 mm AND |z error| <= 2 mm AND yaw error <= 2 deg (180-deg symmetric).  A missed block is a fail;
an unmatched published pose is a false positive.  Abstaining (ambiguous cluster) is a miss, not an error: the
summary keeps 'wrong' (published and outside the gates) separate from 'missed'.

Usage (CPU, any machine with numpy/scipy/opencv):
    python bench/error_budget.py --trials 2000 --workers 8 --out /tmp/eb.jsonl
    python bench/error_budget.py --summarise /tmp/eb.jsonl
Synthetic only: the pass rate is an upper bound until it is checked against real frames.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

V3 = Path(__file__).resolve().parents[1]
for p in (V3, V3 / "bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

GATE_XY_MM, GATE_Z_MM, GATE_YAW_DEG, MATCH_MM = 3.0, 2.0, 2.0, 15.0

# Families with at least one ground-truth block (clutter_block_like has none by design).
FAMILIES = ["flush_pair", "flush_triple", "end_to_end", "stagger", "L_T", "mixed_yaw", "false_seam_single",
            "separated", "stack2", "bridge", "holes_pair", "clutter_slab", "occluded_pair"]

# Factor ranges sampled uniformly per trial (deliberately wider than the lab is expected to be).
RANGES = dict(
    calib_mm=(0.0, 4.0),        # RMS translation error of each camera->table transform
    calib_deg=(0.0, 0.6),       # RMS rotation error of each camera->table transform (0.25 deg ~ 2 mm at 0.45 m)
    noise_k=(0.5, 3.0),         # multiplier on the stereo depth-noise model (1.0 ~ D4xx datasheet at subpixel 0.08)
    holes=(0.0, 0.3),           # fraction parameter for elliptical depth holes
    edge_drop=(0.0, 0.3),       # probability of dropping depth at range discontinuities
    gap_mm=(0.0, 1.5),          # max gap between touching blocks
    yaw_jitter_deg=(0.0, 1.5),  # per-block yaw scatter within a family layout
)


def sample_factors(rng: np.random.Generator, fixed: dict | None = None) -> dict:
    f = {k: float(rng.uniform(*v)) for k, v in RANGES.items()}
    f["family"] = str(rng.choice(FAMILIES))
    f.update(fixed or {})
    return f


def stereo_sigma(z_m: np.ndarray, f_px: float, noise_k: float, baseline_m: float = 0.050,
                 subpixel: float = 0.08) -> np.ndarray:
    return noise_k * (z_m ** 2) * subpixel / (f_px * baseline_m)


def _add_depth_noise(d16: np.ndarray, cam, rng, noise_k: float) -> np.ndarray:
    """Add stereo noise to a z-depth image (the renderer's rays have z = 1, so d16 is z in mm)."""
    z = d16.astype(np.float64) / 1000.0
    sig = stereo_sigma(z, float(cam.K_f64[0, 0]), noise_k)
    z = np.where(z > 0, z + rng.normal(0.0, 1.0, z.shape) * sig, 0.0)
    return np.clip(np.round(z * 1000.0), 0, 65535).astype(np.uint16)


def run_trial(trial: int, seed: int, factors: dict, method: str = "v3prove_mc") -> dict:
    import scenes as S
    from wp3_live import ViewInput, preset_config, run_perception_epoch
    from wp3_live.dwell_gate import DwellStatus

    rng = np.random.default_rng(seed)
    fz = dict(gap_mm=factors["gap_mm"], size_mm=0.3, col=15, yaw_deg=factors["yaw_jitter_deg"], seam_p=0.3)
    objs, note = S.family(factors["family"], rng, fz)
    cw, Tw, cs, Ts = S.cameras()
    holes_w = 0.6 if factors["family"] == "holes_pair" else factors["holes"]
    rgb_w, d_w = S.render(cw, Tw, objs, rng, noise_m=0.0, hole_frac=holes_w, edge_drop=factors["edge_drop"])
    rgb_s, d_s = S.render(cs, Ts, objs, rng, noise_m=0.0, hole_frac=factors["holes"], edge_drop=factors["edge_drop"])
    d_w = _add_depth_noise(d_w, cw, rng, factors["noise_k"])
    d_s = _add_depth_noise(d_s, cs, rng, factors["noise_k"])
    Tw_g = S.jitter_T(Tw, rng, factors["calib_mm"] / 1000.0, factors["calib_deg"])
    Ts_g = S.jitter_T(Ts, rng, factors["calib_mm"] / 1000.0, factors["calib_deg"])

    cfg = preset_config("printed_jenga")
    cfg.calib_epoch = "synthetic"
    cfg.enable_v3_regions = True
    cfg.v3_solver = "prove"
    dwell = DwellStatus(True, True, True, True, 0.0, 0.1, 0.2, 80.0, "ok")
    far = {"link6": ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]), "link_tcp": ([1.0, 1.0, 0.8], [0.0, 0.0, 0.0, 1.0])}
    stamp = 1_000_000_000 * (trial + 1)
    t0 = time.perf_counter()
    r = run_perception_epoch(
        wrist=ViewInput("wrist", cw, rgb_w, d_w, Tw_g, stamp, stamp),
        side=ViewInput("tripod", cs, rgb_s, d_s, Ts_g, stamp, stamp),
        config=cfg, policy="merged_corroborated", dwell=dwell, epoch_id=trial + 1, robot_links=far)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    poses = [dict(xy=[float(v) for v in f.xy_m], z=float(f.z_center_m), yaw=float(f.yaw_rad)) for f in r.poses]
    blocks = [b for b in objs if b["kind"] == "block"]
    return dict(trial=trial, seed=seed, factors=factors, n_amb=len(r.ambiguous_clusters),
                wall_ms=round(wall_ms, 2), blocks=score_blocks(poses, blocks), n_pred=len(poses))


def _yaw_err_deg(a: float, b: float) -> float:
    d = np.degrees(a - b) % 180.0
    return float(min(d, 180.0 - d))


def score_blocks(poses: list[dict], blocks: list[dict]) -> list[dict]:
    from scipy.optimize import linear_sum_assignment
    out = [dict(matched=False, xy_mm=None, z_mm=None, yaw_deg=None, passed=False, upper=b["z0"] > 1e-4)
           for b in blocks]
    if not poses or not blocks:
        return out
    P = np.array([[*p["xy"], p["z"]] for p in poses])
    G = np.array([[b["cx"], b["cy"], 0.5 * (b["z0"] + b["z1"])] for b in blocks])
    D = np.linalg.norm(P[:, None] - G[None], axis=2) * 1000.0
    ri, ci = linear_sum_assignment(np.where(D <= MATCH_MM, D, 1e6))
    for i, j in zip(ri, ci):
        if D[i, j] > MATCH_MM:
            continue
        exy = float(np.linalg.norm(P[i, :2] - G[j, :2]) * 1000.0)
        ez = float((P[i, 2] - G[j, 2]) * 1000.0)
        ey = _yaw_err_deg(poses[i]["yaw"], blocks[j]["yaw"])
        out[j].update(matched=True, xy_mm=round(exy, 3), z_mm=round(ez, 3), yaw_deg=round(ey, 3),
                      passed=bool(exy <= GATE_XY_MM and abs(ez) <= GATE_Z_MM and ey <= GATE_YAW_DEG))
    return out


def _worker(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    trial, seed, factors = args
    try:
        return run_trial(trial, seed, factors)
    except Exception as e:  # keep the campaign running; failures are counted, not hidden
        return dict(trial=trial, seed=seed, factors=factors, error=f"{type(e).__name__}: {e}")


def campaign(trials: int, workers: int, out: str, base_seed: int = 20261204, fixed: dict | None = None,
             start: int = 0, progress_every: int = 200) -> str:
    """Run trials [start, start+trials) and append JSONL.  Re-running with the same out + start resumes."""
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {json.loads(l)["trial"] for l in fh if l.strip()}
    jobs = []
    for t in range(start, start + trials):
        if t in done:
            continue
        rng = np.random.default_rng(base_seed + 7919 * t)
        jobs.append((t, base_seed + t, sample_factors(rng, fixed)))
    if not jobs:
        return out
    t0 = time.time()
    with open(out, "a") as fh:
        if workers <= 1:
            it = map(_worker, jobs)
        else:
            import multiprocessing as mp
            pool = mp.get_context("fork").Pool(workers)
            it = pool.imap_unordered(_worker, jobs, chunksize=4)
        for n, rec in enumerate(it, 1):
            fh.write(json.dumps(rec) + "\n")
            if n % progress_every == 0:
                fh.flush()
                print(f"{n}/{len(jobs)} trials, {time.time() - t0:.0f} s", flush=True)
        if workers > 1:
            pool.close(); pool.join()
    return out


def grid_campaign(out: str, calib_mm=(0, 0.5, 1, 1.5, 2, 3, 4), calib_deg=(0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45),
                  per_cell: int = 30, workers: int = 1, nominal: dict | None = None, base_seed: int = 777) -> str:
    """Calibration grid with the other factors held at nominal lab values; trial ids encode the cell so the run
    resumes.  Families are still drawn at random per trial."""
    nominal = dict(noise_k=1.0, holes=0.05, edge_drop=0.05, gap_mm=0.5, yaw_jitter_deg=0.5, **(nominal or {}))
    t = 0
    for a in calib_mm:
        for b in calib_deg:
            campaign(per_cell, workers, out, base_seed=base_seed, start=t,
                     fixed=dict(nominal, calib_mm=float(a), calib_deg=float(b)), progress_every=10 ** 9)
            t += per_cell
    return out


def load(path: str):
    """Flatten JSONL into one row per ground-truth block (pandas DataFrame)."""
    import pandas as pd
    rows, errs = [], 0
    with open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            if "error" in rec:
                errs += 1
                continue
            for k, b in enumerate(rec["blocks"]):
                rows.append(dict(trial=rec["trial"], block=k, **rec["factors"], **b, n_pred=rec["n_pred"],
                                 n_amb=rec["n_amb"], wall_ms=rec["wall_ms"]))
    df = pd.DataFrame(rows)
    df.attrs["errors"] = errs
    return df


def tolerance(df, factor: str, target: float = 0.95, bins: int = 8, base: dict | None = None,
              given_published: bool = True):
    """Pass rate per bin of one factor (others marginalised, optionally restricted by `base` upper bounds) and the
    largest bin edge whose pass rate is still >= target.  given_published=True scores accuracy of the poses the
    pipeline chose to publish (abstaining on a seamless flush pair is correct behaviour, not a calibration effect)."""
    import pandas as pd
    d = df[df.matched] if given_published else df
    for k, hi in (base or {}).items():
        d = d[d[k] <= hi]
    lo, hi = RANGES[factor]
    edges = np.linspace(lo, hi, bins + 1)
    d = d.assign(bin=pd.cut(d[factor], edges, include_lowest=True))
    g = d.groupby("bin", observed=False)["passed"].agg(["mean", "count"]).reset_index()
    g["hi"] = edges[1:]
    # tolerance = last bin before the first failing bin
    tol = None
    for _, row in g.iterrows():
        if row["count"] < 20:
            continue
        if row["mean"] >= target:
            tol = row["hi"]
        else:
            break
    return g, tol


def summarise(path: str) -> dict:
    df = load(path)
    m = df[df.matched]
    s = dict(
        trials=int(df.trial.nunique()), blocks=int(len(df)), errors=int(df.attrs["errors"]),
        pass_rate=round(float(df.passed.mean()), 4),
        detect_rate=round(float(df.matched.mean()), 4),
        wrong_rate=round(float((df.matched & ~df.passed).mean()), 4),
        pass_given_published=round(float(m.passed.mean()), 4) if len(m) else None,
        xy_mm_p50_p95=[round(float(m.xy_mm.quantile(q)), 3) for q in (0.5, 0.95)],
        z_abs_mm_p50_p95=[round(float(m.z_mm.abs().quantile(q)), 3) for q in (0.5, 0.95)],
        yaw_deg_p50_p95=[round(float(m.yaw_deg.quantile(q)), 3) for q in (0.5, 0.95)],
        wall_ms_p50=round(float(df.drop_duplicates("trial").wall_ms.median()), 1),
    )
    clean = dict(calib_mm=1.0, calib_deg=0.25, noise_k=1.5, holes=0.1, edge_drop=0.1)
    s["tolerance_95"] = {f: tolerance(df, f, base={k: v for k, v in clean.items() if k != f})[1]
                         for f in ("calib_mm", "calib_deg", "noise_k", "holes", "edge_drop")}
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="error_budget.jsonl")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--summarise", metavar="JSONL")
    a = ap.parse_args()
    if a.summarise:
        print(json.dumps(summarise(a.summarise), indent=1))
    else:
        campaign(a.trials, a.workers, a.out, start=a.start)
        print(json.dumps(summarise(a.out), indent=1))
