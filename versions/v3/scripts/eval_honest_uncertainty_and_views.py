#!/usr/bin/env python3
"""Research-question harness: does WP3 flag its own mistakes ("honest uncertainty"), and what does each camera buy?

RQ1  Honest uncertainty.  Every pose WP3 emits carries a label it chose itself:
        valid         track state MEASURED/DISPLACED and identity_ambiguous == False
        uncertain_id  identity_ambiguous == True                       (fusion_tracker.py identity flag)
        stale         track state STALE or OCCLUDED                    (held pose, not re-observed)
     plus `ambiguous` clusters, which are abstentions (no pose claim, only an envelope).
     If the labels are honest, errors should concentrate in the flagged categories: P(wrong | valid) should be far
     below P(wrong | flagged), and ranking claims by the label should give a low area under the risk-coverage
     curve (AURC) close to the oracle ranking.

RQ2  View ablation.  Replays the same bag with 1 (wrist or side), 2 (both) and 3 (three) cameras through
     scripts/compare_bag.py `--views` and scores every predictions/<view>__<policy>.jsonl the same way.

Inputs
  * live JSONL: `live_predictions.jsonl` written by the live node (schema wp3_scene_observation_v2.1,
    wp3_live/contract.py:91-116) - has track states and identity flags, so supports RQ1 fully.
  * compare_bag predictions/<run>.jsonl (scripts/compare_bag.py:621-628) - poses + ambiguous clusters only;
    every pose is treated as `valid`, abstentions as `ambiguous`.
  * labels CSV in the format read by wp3_live.scoring.load_ground_truth_labels (t_start_s, t_end_s, x_m, y_m,
    optional z_m / yaw_deg / scorable / annotation_id=EMPTY).

A claim is WRONG if it matches no label within the association gate (default 30 mm), or if its error exceeds any
acceptance tolerance (defaults = project requirements XY <= 3 mm, Z <= 2 mm, yaw <= 2 deg; Z and yaw only when the
label has them; yaw is compared modulo --sym-deg).

Usage
  python scripts/eval_honest_uncertainty_and_views.py honest --pred live/live_predictions.jsonl --labels labels.csv --out results/rq1
  python scripts/eval_honest_uncertainty_and_views.py views  --compare-dir results/cmp_bag01 --labels labels.csv --out results/rq2
  python scripts/eval_honest_uncertainty_and_views.py views  --run-bag BAG --labels labels.csv --out results/rq2 [-- extra compare_bag args]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

IMPL_ROOT = Path(__file__).resolve().parents[1]
if str(IMPL_ROOT) not in sys.path:
    sys.path.insert(0, str(IMPL_ROOT))

from wp3_live.scoring import clopper_pearson_upper_95, load_ground_truth_labels  # noqa: E402

CATEGORIES = ("valid", "uncertain_id", "stale", "other")
FLAGGED = ("uncertain_id", "stale", "other")
# Higher = more trusted.  Used to rank claims for the risk-coverage curve.
CATEGORY_RANK = {"valid": 3, "uncertain_id": 2, "stale": 1, "other": 0}
VIEW_CAMERAS = {"wrist": 1, "side": 1, "both": 2, "three": 3}


@dataclass(frozen=True)
class Tolerances:
    xy_mm: float = 3.0
    z_mm: float = 2.0
    yaw_deg: float = 2.0
    gate_mm: float = 30.0
    sym_deg: float = 180.0


@dataclass
class Claim:
    xy: tuple[float, float]
    z: float | None
    yaw_deg: float | None
    category: str
    score: float = 0.0          # secondary ranking key inside a category (e.g. mds_score)
    block_id: str = ""


@dataclass
class Abstention:
    xy: tuple[float, float]
    radius_m: float


@dataclass
class Frame:
    t: float
    claims: list[Claim] = field(default_factory=list)
    abstentions: list[Abstention] = field(default_factory=list)


# ------------------------------------------------------------------ loading

def categorize_track(track: dict[str, Any]) -> str:
    state = str(track.get("state", "")).upper()
    if track.get("identity_ambiguous"):
        return "uncertain_id"
    if state in ("MEASURED", "DISPLACED"):
        return "valid"
    if state in ("STALE", "OCCLUDED"):
        return "stale"
    return "other"


def frame_from_record(rec: dict[str, Any], t0_ns: int | None) -> Frame | None:
    """Parse one JSONL record (live scene payload or compare_bag prediction line)."""
    if "tracks" in rec:  # live contract payload
        stamp = rec.get("observation_stamp_ns") or rec.get("publish_stamp_ns")
        if stamp is None or t0_ns is None:
            return None
        fr = Frame(t=(int(stamp) - int(t0_ns)) * 1e-9)
        for tr in rec.get("tracks") or ():
            p = tr.get("pose_table_m") or [None, None, None]
            if p[0] is None or p[1] is None or not (math.isfinite(p[0]) and math.isfinite(p[1])):
                continue
            z = p[2] if len(p) > 2 and p[2] is not None and math.isfinite(p[2]) else None
            vm = tr.get("validity_mask") or {}
            yaw = tr.get("yaw_deg_mod") if vm.get("yaw", True) else None
            fr.claims.append(Claim((float(p[0]), float(p[1])), z, None if yaw is None else float(yaw),
                                   categorize_track(tr), float(tr.get("mds_score") or 0.0), str(tr.get("block_id", ""))))
        for c in rec.get("ambiguous_clusters") or ():
            xy = c.get("envelope_xy_m")
            if xy:
                span = c.get("span_mm") or [80.0, 80.0]
                fr.abstentions.append(Abstention((float(xy[0]), float(xy[1])), 0.5e-3 * float(max(span))))
        return fr
    if "poses" in rec:  # compare_bag predictions line
        fr = Frame(t=float(rec["t"]))
        for p in rec.get("poses") or ():
            xy = p.get("xy_m")
            if not xy:
                continue
            fr.claims.append(Claim((float(xy[0]), float(xy[1])), p.get("z_m"), p.get("yaw_deg"), "valid"))
        for a in rec.get("ambiguous") or ():
            if a.get("xy_m"):
                fr.abstentions.append(Abstention((float(a["xy_m"][0]), float(a["xy_m"][1])), 0.040))
        return fr
    return None


def load_frames(path: str | Path, t0_ns: int | None = None) -> list[Frame]:
    recs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if t0_ns is None:
        stamps = [r.get("observation_stamp_ns") for r in recs if "tracks" in r and r.get("observation_stamp_ns")]
        t0_ns = int(min(stamps)) if stamps else None
    return [f for f in (frame_from_record(r, t0_ns) for r in recs) if f is not None]


# ------------------------------------------------------------------ scoring

def sym_err(a: float, b: float, sym: float) -> float:
    d = (a - b) % sym
    return float(min(d, sym - d))


def score_frame(frame: Frame, labels: Sequence[dict[str, Any]], tol: Tolerances) -> tuple[list[dict], dict] | None:
    """Return (claim records, GT coverage) for one frame, or None if no label window covers it."""
    act = [l for l in labels if l["t0"] <= frame.t <= l["t1"]]
    if not act:
        return None
    empty = any(l["is_empty"] for l in act)
    gt = [l for l in act if l["scorable"] and l["xy"] is not None]
    excl = [l["xy"] for l in act if not l["scorable"] and l["xy"] is not None]
    recs: list[dict] = []
    match: dict[int, int] = {}
    if gt and frame.claims and not empty:
        D = np.array([[math.hypot(c.xy[0] - g["xy"][0], c.xy[1] - g["xy"][1]) for g in gt] for c in frame.claims])
        gate = tol.gate_mm * 1e-3
        r, c = linear_sum_assignment(np.where(D <= gate, D, 1e3))
        match = {int(i): int(j) for i, j in zip(r, c) if D[i, j] <= gate}
    for i, cl in enumerate(frame.claims):
        rec = {"t": round(frame.t, 3), "category": cl.category, "rank": CATEGORY_RANK.get(cl.category, 0),
               "score": cl.score, "matched": i in match, "err_xy_mm": None, "err_z_mm": None, "err_yaw_deg": None}
        if i in match:
            g = gt[match[i]]
            rec["err_xy_mm"] = 1e3 * math.hypot(cl.xy[0] - g["xy"][0], cl.xy[1] - g["xy"][1])
            if g.get("z_m") is not None and cl.z is not None:
                rec["err_z_mm"] = 1e3 * abs(float(cl.z) - float(g["z_m"]))
            if g.get("yaw_deg") is not None and cl.yaw_deg is not None:
                rec["err_yaw_deg"] = sym_err(float(cl.yaw_deg), float(g["yaw_deg"]), tol.sym_deg)
            rec["wrong"] = bool(rec["err_xy_mm"] > tol.xy_mm
                                or (rec["err_z_mm"] is not None and rec["err_z_mm"] > tol.z_mm)
                                or (rec["err_yaw_deg"] is not None and rec["err_yaw_deg"] > tol.yaw_deg))
        else:
            near_excl = any(math.hypot(cl.xy[0] - e[0], cl.xy[1] - e[1]) <= 0.040 for e in excl)
            if near_excl:
                continue  # claim on an unscorable (excluded) object: neither right nor wrong
            rec["wrong"] = True
        recs.append(rec)
    claimed = set(match.values())
    good = sum(1 for r in recs if r["matched"] and not r["wrong"] and r["category"] == "valid")
    abst = sum(1 for j, g in enumerate(gt) if j not in claimed and any(
        math.hypot(g["xy"][0] - a.xy[0], g["xy"][1] - a.xy[1]) <= a.radius_m for a in frame.abstentions))
    cov = {"t": round(frame.t, 3), "empty_frame": empty, "n_gt": len(gt), "n_claims": len(frame.claims),
           "gt_valid_correct": good, "gt_claimed": len(claimed), "gt_abstained": abst,
           "gt_missed": len(gt) - len(claimed) - abst}
    return recs, cov


def _pct(vals: Iterable[float | None], q: float) -> float | None:
    v = [x for x in vals if x is not None]
    return round(float(np.percentile(v, q)), 3) if v else None


def category_summary(recs: Sequence[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cat in CATEGORIES:
        rs = [r for r in recs if r["category"] == cat]
        n = len(rs)
        nw = sum(r["wrong"] for r in rs)
        out[cat] = {
            "n": n,
            "n_matched": sum(r["matched"] for r in rs),
            "n_wrong": nw,
            "wrong_rate": round(nw / n, 4) if n else None,
            "wrong_rate_cp95_upper": None if not n else round(clopper_pearson_upper_95(nw, n), 4),
            "xy_mm": {"p50": _pct((r["err_xy_mm"] for r in rs), 50), "p95": _pct((r["err_xy_mm"] for r in rs), 95),
                      "max": _pct((r["err_xy_mm"] for r in rs), 100)},
            "z_mm": {"p50": _pct((r["err_z_mm"] for r in rs), 50), "p95": _pct((r["err_z_mm"] for r in rs), 95)},
            "yaw_deg": {"p50": _pct((r["err_yaw_deg"] for r in rs), 50), "p95": _pct((r["err_yaw_deg"] for r in rs), 95)},
        }
    return out


def risk_coverage(recs: Sequence[dict], key: str = "label") -> dict[str, Any]:
    """Selective-prediction curve.  key='label' ranks by (category rank, score); 'oracle' puts correct claims first."""
    if not recs:
        return {"coverage": [], "risk": [], "aurc": None}
    if key == "oracle":
        order = sorted(recs, key=lambda r: r["wrong"])
    else:
        order = sorted(recs, key=lambda r: (-r["rank"], -float(r.get("score") or 0.0)))
    wrong = np.cumsum([r["wrong"] for r in order], dtype=float)
    k = np.arange(1, len(order) + 1, dtype=float)
    risk = wrong / k
    cov = k / len(order)
    return {"coverage": [round(float(x), 4) for x in cov], "risk": [round(float(x), 4) for x in risk],
            "aurc": round(float(np.mean(risk)), 5)}


def honesty_report(recs: Sequence[dict], covs: Sequence[dict]) -> dict[str, Any]:
    cats = category_summary(recs)
    valid = [r for r in recs if r["category"] == "valid"]
    flagged = [r for r in recs if r["category"] in FLAGGED]
    wrong = [r for r in recs if r["wrong"]]
    p_v = (sum(r["wrong"] for r in valid) / len(valid)) if valid else None
    p_f = (sum(r["wrong"] for r in flagged) / len(flagged)) if flagged else None
    rc = risk_coverage(recs)
    oracle = risk_coverage(recs, key="oracle")
    n_gt = sum(c["n_gt"] for c in covs)
    return {
        "n_frames_scored": len(covs),
        "n_claims": len(recs),
        "categories": cats,
        "p_wrong_given_valid": None if p_v is None else round(p_v, 4),
        "p_wrong_given_flagged": None if p_f is None else round(p_f, 4),
        "honesty_gap": None if p_v is None or p_f is None else round(p_f - p_v, 4),
        # Of all wrong claims, how many did the system itself flag? (recall of the uncertainty flag on errors)
        "flag_recall_on_errors": round(sum(r["category"] in FLAGGED for r in wrong) / len(wrong), 4) if wrong else None,
        # Of flagged claims, how many were really wrong? (precision of the flag)
        "flag_precision": None if p_f is None else round(p_f, 4),
        "aurc": rc["aurc"],
        "aurc_oracle": oracle["aurc"],
        "e_aurc": None if rc["aurc"] is None else round(rc["aurc"] - oracle["aurc"], 5),
        "overall_risk": round(len(wrong) / len(recs), 4) if recs else None,
        "gt_total": n_gt,
        "gt_valid_correct_rate": round(sum(c["gt_valid_correct"] for c in covs) / n_gt, 4) if n_gt else None,
        "gt_abstained_rate": round(sum(c["gt_abstained"] for c in covs) / n_gt, 4) if n_gt else None,
        "gt_missed_rate": round(sum(c["gt_missed"] for c in covs) / n_gt, 4) if n_gt else None,
        "empty_frames": sum(c["empty_frame"] for c in covs),
        "risk_coverage": rc,
        "risk_coverage_oracle": oracle,
    }


def evaluate_frames(frames: Sequence[Frame], labels: Sequence[dict], tol: Tolerances) -> dict[str, Any]:
    recs: list[dict] = []
    covs: list[dict] = []
    for fr in frames:
        res = score_frame(fr, labels, tol)
        if res is None:
            continue
        recs.extend(res[0])
        covs.append(res[1])
    return honesty_report(recs, covs)


# ------------------------------------------------------------------ view ablation

def compare_bag_command(bag: str, out_dir: Path, labels: str, views: str = "wrist,side,both,three",
                        extra: Sequence[str] = ()) -> list[str]:
    return [sys.executable, str(IMPL_ROOT / "scripts" / "compare_bag.py"), bag, "--out", str(out_dir),
            "--labels", labels, "--views", views, *extra]


def evaluate_views(compare_dir: Path, labels: Sequence[dict], tol: Tolerances) -> dict[str, Any]:
    pred_dir = Path(compare_dir) / "predictions"
    runs: dict[str, Any] = {}
    for p in sorted(pred_dir.glob("*.jsonl")):
        view, _, policy = p.stem.partition("__")
        if view not in VIEW_CAMERAS:
            continue
        rep = evaluate_frames(load_frames(p), labels, tol)
        runs[p.stem] = {
            "view": view, "policy": policy, "n_cameras": VIEW_CAMERAS[view],
            "n_frames_scored": rep["n_frames_scored"], "n_claims": rep["n_claims"],
            "wrong_rate": rep["overall_risk"],
            "wrong_rate_cp95_upper": rep["categories"]["valid"]["wrong_rate_cp95_upper"],
            "gt_valid_correct_rate": rep["gt_valid_correct_rate"],
            "gt_abstained_rate": rep["gt_abstained_rate"], "gt_missed_rate": rep["gt_missed_rate"],
            "xy_mm_p95": rep["categories"]["valid"]["xy_mm"]["p95"],
            "z_mm_p95": rep["categories"]["valid"]["z_mm"]["p95"],
            "yaw_deg_p95": rep["categories"]["valid"]["yaw_deg"]["p95"],
            "aurc": rep["aurc"],
        }
    deltas = {}
    by_pol: dict[str, dict[int, dict]] = {}
    for r in runs.values():
        prev = by_pol.setdefault(r["policy"], {}).get(r["n_cameras"])
        # with two 1-camera runs (wrist, side) keep the wrist one as the 1-camera baseline
        if prev is None or r["view"] == "wrist":
            by_pol[r["policy"]][r["n_cameras"]] = r
    for pol, m in by_pol.items():
        if 1 in m:
            for n in (2, 3):
                if n in m and m[1]["gt_valid_correct_rate"] is not None and m[n]["gt_valid_correct_rate"] is not None:
                    deltas[f"{pol}:{n}cam_vs_1cam"] = {
                        "gt_valid_correct_rate": round(m[n]["gt_valid_correct_rate"] - m[1]["gt_valid_correct_rate"], 4),
                        "wrong_rate": None if m[n]["wrong_rate"] is None or m[1]["wrong_rate"] is None
                        else round(m[n]["wrong_rate"] - m[1]["wrong_rate"], 4),
                    }
    return {"runs": runs, "deltas": deltas}


# ------------------------------------------------------------------ output

def _fmt(v: Any) -> str:
    return "-" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))


def honesty_markdown(rep: dict[str, Any], tol: Tolerances, src: str) -> str:
    lines = [f"# Honest-uncertainty report: `{src}`", "",
             f"Tolerances: XY <= {tol.xy_mm} mm, Z <= {tol.z_mm} mm, yaw <= {tol.yaw_deg} deg (mod {tol.sym_deg}), "
             f"association gate {tol.gate_mm} mm.", "",
             "| category | n | wrong | wrong rate | CP95 upper | XY p50/p95 mm | Z p95 mm | yaw p95 deg |",
             "|---|---|---|---|---|---|---|---|"]
    for cat, s in rep["categories"].items():
        lines.append(f"| {cat} | {s['n']} | {s['n_wrong']} | {_fmt(s['wrong_rate'])} | {_fmt(s['wrong_rate_cp95_upper'])} | "
                     f"{_fmt(s['xy_mm']['p50'])}/{_fmt(s['xy_mm']['p95'])} | {_fmt(s['z_mm']['p95'])} | {_fmt(s['yaw_deg']['p95'])} |")
    lines += ["",
              f"- P(wrong | valid) = {_fmt(rep['p_wrong_given_valid'])}; P(wrong | flagged) = {_fmt(rep['p_wrong_given_flagged'])}; "
              f"gap = {_fmt(rep['honesty_gap'])}",
              f"- flag recall on errors = {_fmt(rep['flag_recall_on_errors'])}",
              f"- AURC = {_fmt(rep['aurc'])} (oracle {_fmt(rep['aurc_oracle'])}, excess {_fmt(rep['e_aurc'])}, random = {_fmt(rep['overall_risk'])})",
              f"- GT blocks: {rep['gt_total']}; valid & correct {_fmt(rep['gt_valid_correct_rate'])}, "
              f"abstained {_fmt(rep['gt_abstained_rate'])}, missed {_fmt(rep['gt_missed_rate'])}; EMPTY frames {rep['empty_frames']}"]
    return "\n".join(lines) + "\n"


def views_markdown(rep: dict[str, Any]) -> str:
    lines = ["# Camera-count ablation", "",
             "| run | cams | frames | claims | valid&correct GT | abstained | missed | wrong rate | XY p95 | Z p95 | yaw p95 | AURC |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in sorted(rep["runs"].items(), key=lambda kv: (kv[1]["policy"], kv[1]["n_cameras"], kv[0])):
        lines.append(f"| {k} | {r['n_cameras']} | {r['n_frames_scored']} | {r['n_claims']} | {_fmt(r['gt_valid_correct_rate'])} | "
                     f"{_fmt(r['gt_abstained_rate'])} | {_fmt(r['gt_missed_rate'])} | {_fmt(r['wrong_rate'])} | {_fmt(r['xy_mm_p95'])} | "
                     f"{_fmt(r['z_mm_p95'])} | {_fmt(r['yaw_deg_p95'])} | {_fmt(r['aurc'])} |")
    if rep["deltas"]:
        lines += ["", "| policy: comparison | delta valid&correct | delta wrong rate |", "|---|---|---|"]
        for k, d in rep["deltas"].items():
            lines.append(f"| {k} | {_fmt(d['gt_valid_correct_rate'])} | {_fmt(d['wrong_rate'])} |")
    return "\n".join(lines) + "\n"


def maybe_plot(rep: dict[str, Any], out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001  plotting is optional
        return None
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name, rc, style in (("WP3 labels", rep["risk_coverage"], "-"), ("oracle", rep["risk_coverage_oracle"], "--")):
        if rc["coverage"]:
            ax.plot(rc["coverage"], rc["risk"], style, label=f"{name} (AURC {rc['aurc']:.3f})")
    if rep["overall_risk"] is not None:
        ax.axhline(rep["overall_risk"], color="grey", lw=0.8, ls=":", label="random ranking")
    ax.set_xlabel("coverage (fraction of claims accepted)")
    ax.set_ylabel("risk (fraction wrong)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / "risk_coverage.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("honest", "views"):
        p = sub.add_parser(name)
        p.add_argument("--labels", required=True)
        p.add_argument("--labels-bag", default=None, help="only label rows whose `bag` column equals this")
        p.add_argument("--out", required=True)
        p.add_argument("--xy-mm", type=float, default=3.0)
        p.add_argument("--z-mm", type=float, default=2.0)
        p.add_argument("--yaw-deg", type=float, default=2.0)
        p.add_argument("--gate-mm", type=float, default=30.0)
        p.add_argument("--sym-deg", type=float, default=180.0)
        if name == "honest":
            p.add_argument("--pred", required=True, help="live_predictions.jsonl or compare_bag predictions/<run>.jsonl")
            p.add_argument("--t0-ns", type=int, default=None, help="bag start stamp for live JSONL (default: first frame)")
            p.add_argument("--plot", action="store_true", help="also write risk_coverage.svg (needs matplotlib)")
        else:
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--compare-dir", help="existing compare_bag.py --out directory")
            g.add_argument("--run-bag", help="run compare_bag.py on this bag first (extra args after `--`)")
            p.add_argument("--views", default="wrist,side,both,three")
    a = ap.parse_args(argv)
    tol = Tolerances(a.xy_mm, a.z_mm, a.yaw_deg, a.gate_mm, a.sym_deg)
    labels = load_ground_truth_labels(a.labels, a.labels_bag)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "honest":
        rep = evaluate_frames(load_frames(a.pred, a.t0_ns), labels, tol)
        (out / "honest_uncertainty.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        (out / "honest_uncertainty.md").write_text(honesty_markdown(rep, tol, a.pred), encoding="utf-8")
        if a.plot:
            maybe_plot(rep, out)
        print(honesty_markdown(rep, tol, a.pred))
        return 0
    compare_dir = Path(a.compare_dir) if a.compare_dir else out / "compare_bag"
    if a.run_bag:
        cmd = compare_bag_command(a.run_bag, compare_dir, a.labels, a.views, extra)
        print("+", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            print(f"compare_bag.py exited {rc}", file=sys.stderr)
            return rc
    rep = evaluate_views(compare_dir, labels, tol)
    (out / "view_ablation.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out / "view_ablation.md").write_text(views_markdown(rep), encoding="utf-8")
    print(views_markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
