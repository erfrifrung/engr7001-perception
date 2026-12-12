"""Unattended, resumable batch runner for the procedural scene gym.

    python -m sim_gym.procedural.run_batch --out OUT --campaign-seed 1 --static 20000 --sequences 2000
    python -m sim_gym.procedural.run_batch --out OUT --replay s1_0000123     # re-render one scene, save images

Work is split into shards of --shard-size scenes. Each shard writes OUT/rows/<shard>.jsonl atomically, so a
killed run (Colab disconnect) resumes by skipping shards that already exist. OUT/manifest.json records the git
commit, WP3 root and config hash, sensor parameters, library versions and the exact command, so every number in
the summary traces back to this script and a seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import GYM_VERSION
from ._paths import DEFAULT_WP3_ROOT, REPO_ROOT, wp3_root
from .scene_gen import sample_sequence_scene, sample_static_scene

_EVAL = None


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _repo_commit() -> str:
    c = _git("rev-parse", "HEAD")
    f = REPO_ROOT / "SOURCE_COMMIT"   # written into the Drive zip, which has no .git
    if c == "unknown" and f.exists():
        c = f.read_text().strip() + " (from SOURCE_COMMIT)"
    return c


def _init_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    global _EVAL
    from .evaluate import Evaluator
    from wp3_live import configure_single_thread_libs
    configure_single_thread_libs()
    _EVAL = Evaluator()


def _scene(kind: str, campaign_seed: int, idx: int, overrides: dict | None = None) -> dict:
    if kind == "static":
        return sample_static_scene(campaign_seed, idx, overrides)
    return sample_sequence_scene(campaign_seed, idx, overrides)


def _run_shard(kind: str, campaign_seed: int, start: int, stop: int, out_path: str,
               overrides: dict | None = None) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    rows, n_err = [], 0
    for idx in range(start, stop):
        scene = _scene(kind, campaign_seed, idx, overrides)
        try:
            rows.extend(_EVAL.run_scene(scene))
        except Exception as exc:  # keep the batch alive; the error row is counted in the summary
            n_err += 1
            rows.append({"scene_id": scene["scene_id"], "kind": kind, "family": scene["family"], "frame": -1,
                         "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:],
                         **{f"f_{k}": v for k, v in scene["factors"].items()}})
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=_json_default) + "\n")
    os.replace(tmp, out_path)
    return out_path, len(rows), n_err, time.perf_counter() - t0


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_manifest(out: Path, args: argparse.Namespace) -> dict:
    from .evaluate import P2_FIT_PATH, WP3_POLICY, WP3_PRESET, Evaluator
    from . import scene_gen
    ev = Evaluator()
    try:
        import cv2
        cv_ver = cv2.__version__
    except Exception:
        cv_ver = "missing"
    import scipy
    p2_bytes = Path(P2_FIT_PATH).read_bytes()
    man = {
        "gym_version": GYM_VERSION,
        "command": " ".join([sys.executable, "-m", "sim_gym.procedural.run_batch", *sys.argv[1:]]),
        "repo_commit": _repo_commit(), "repo_dirty": bool(_git("status", "--porcelain")),
        "repo_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "wp3_root": str(wp3_root()), "wp3_commit": (_repo_commit() if wp3_root() == DEFAULT_WP3_ROOT.resolve()
                       else _git("rev-parse", "HEAD", cwd=wp3_root())),
        "wp3_preset": WP3_PRESET, "wp3_policy": WP3_POLICY, "wp3_config_hash": ev.cfg_hash,
        "p2_fit_file": str(P2_FIT_PATH), "p2_fit_sha256": hashlib.sha256(p2_bytes).hexdigest(),
        "campaign_seed": args.campaign_seed, "overrides": json.loads(args.overrides or "{}"), "n_static": args.static, "n_sequences": args.sequences,
        "shard_size": args.shard_size, "factor_levels": {k: {str(kk): vv for kk, vv in v.items()}
                                                          for k, v in scene_gen.FACTOR_LEVELS.items()},
        "seq_factor_levels": {k: {str(kk): vv for kk, vv in v.items()} for k, v in scene_gen.SEQ_FACTOR_LEVELS.items()},
        "python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv_ver, "scipy": scipy.__version__,
        "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def replay(out: Path, scene_id: str, overrides: dict | None = None) -> None:
    """Re-render one scene, save RGB/depth PNGs + a JSON of GT vs WP3 poses for inspection."""
    import cv2
    from .evaluate import Evaluator
    kind = "static" if scene_id.startswith("s") else "sequence"
    seed_s, idx_s = scene_id[1:].split("_")
    if overrides is None and (out / "manifest.json").exists():
        overrides = json.loads((out / "manifest.json").read_text()).get("overrides") or None
    scene = _scene(kind, int(seed_s), int(idx_s), overrides)
    ev = Evaluator()
    rows = ev.run_scene(scene, keep_images=True)
    d = out / "replay" / scene_id
    d.mkdir(parents=True, exist_ok=True)
    summary = []
    for r in rows:
        imgs = r.pop("_images")
        for role, im in imgs.items():
            cv2.imwrite(str(d / f"f{r['frame']:02d}_{role}_rgb.png"), cv2.cvtColor(im["rgb"], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / f"f{r['frame']:02d}_{role}_depth_mm.png"), im["depth_u16"])
        summary.append(r)
    (d / "scene.json").write_text(json.dumps(scene, indent=2, default=_json_default) + "\n", encoding="utf-8")
    (d / "result.json").write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(f"replay written to {d}")
    for r in summary:
        print({k: r[k] for k in ("frame", "status", "n_gt", "n_detectable", "n_pred", "tp", "fp", "fail_mode",
                                 "xy_err_max_mm", "yaw_err_max_deg")})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--campaign-seed", type=int, default=1)
    ap.add_argument("--static", type=int, default=200, help="number of static scenes")
    ap.add_argument("--sequences", type=int, default=20, help="number of motion sequences (10 frames each)")
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=0, help="0 = os.cpu_count()")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop submitting new shards after this long")
    ap.add_argument("--overrides", default="", help='JSON factor overrides, e.g. \'{"dims": ["jenga_nominal"]}\'')
    ap.add_argument("--replay", default="", help="scene_id to re-render with images (no batch)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.replay:
        replay(out, args.replay, json.loads(args.overrides) if args.overrides else None)
        return
    (out / "rows").mkdir(exist_ok=True)
    man_path = out / "manifest.json"
    if man_path.exists():
        old = json.loads(man_path.read_text())
        if old.get("campaign_seed") != args.campaign_seed or old.get("overrides", {}) != json.loads(args.overrides or "{}"):
            raise SystemExit(f"{out} holds a different campaign seed/overrides; use a new --out")
    write_manifest(out, args)

    overrides = json.loads(args.overrides) if args.overrides else None
    jobs = []
    for kind, n in (("static", args.static), ("sequence", args.sequences)):
        ss = args.shard_size if kind == "static" else max(1, args.shard_size // 10)
        for start in range(0, n, ss):
            stop = min(n, start + ss)
            path = out / "rows" / f"{kind}_{start:07d}_{stop:07d}.jsonl"
            if not path.exists():
                jobs.append((kind, args.campaign_seed, start, stop, str(path), overrides))
    workers = args.workers or os.cpu_count() or 1
    print(f"[gym] {len(jobs)} shards to run on {workers} workers -> {out}", flush=True)
    t0 = time.time()
    done_rows = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        pending = {}
        it = iter(jobs)
        for _ in range(workers * 2):
            j = next(it, None)
            if j:
                pending[pool.submit(_run_shard, *j)] = j
        while pending:
            for fut in as_completed(list(pending)):
                pending.pop(fut)
                path, n_rows, n_err, dt = fut.result()
                done_rows += n_rows
                el = (time.time() - t0) / 60
                print(f"[gym] {Path(path).name}: {n_rows} rows, {n_err} errors, {dt:.0f}s  "
                      f"(total {done_rows} rows, {el:.1f} min)", flush=True)
                if not args.max_minutes or el < args.max_minutes:
                    j = next(it, None)
                    if j:
                        pending[pool.submit(_run_shard, *j)] = j
                break
    print(f"[gym] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
