#!/usr/bin/env python3
"""Score physical ground-truth trials (A4 template or stop jig) and attach an ``uncertainty_mm`` column.

Input ``--trials`` CSV, one row per perception estimate, already expressed in the station's frame
(``paper_A4_P1`` / ``paper_A4_P2``: checkerboard-saddle origin; ``jig_*``: L-datum corner origin):

    trial_id, station_id, est_x_mm, est_y_mm [, est_yaw_deg] [, method]

``method`` (optional per row) is ``paper``, ``fdm`` or ``cnc``; paper stations default to ``paper`` and jig
stations to ``--jig-process`` (default ``fdm``).  Nominal poses come from ``ground_truth_stations.csv``.

Output adds: ``gt_x_mm, gt_y_mm, gt_yaw_deg, err_x_mm, err_y_mm, err_xy_mm, err_yaw_deg, uncertainty_mm,
uncertainty_deg, err_exceeds_uncertainty``.

``uncertainty_mm`` is the 95 % radius of the ground-truth centre position (2-D, isotropic):
``2.448 * u`` where ``u`` is the root-sum-square of the per-axis standard uncertainties.  Every tolerance
below is read as a +-a rectangular (uniform) limit, so its standard uncertainty is ``a / sqrt(3)``.
``uncertainty_deg`` is the k = 2 yaw uncertainty ``2 * sqrt(2) * u / L`` (L = block length).  See
``outputs/JIG_UNCERTAINTY.md`` (generated from this module) for the budget and its assumptions.
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_STATIONS = HERE / "outputs" / "ground_truth_stations.csv"

# Tolerances given in the trial brief (+-mm).  CNC was not specified: 0.05 is an assumption (typical for
# a pocket position machined from datums on a mill/router); override with --cnc-mm.
TOLERANCES_MM = {"caliper": 0.02, "laser_print": 0.15, "fdm": 0.20, "cnc": 0.05}
# Further terms this budget needs that were not in the brief (all +-mm, rectangular).  They are
# assumptions, listed separately so they can be changed or zeroed.
OUTLINE_ALIGN_MM = 0.10   # paper: block edge set on the centre of a 0.2 mm printed line by eye
POCKET_CLEARANCE_MM = 0.30  # jig: per-side clearance (generator JigParams.clearance); block may sit anywhere
K95_2D = math.sqrt(-2.0 * math.log(0.05))  # 2.448: 95 % radius of an isotropic 2-D normal, in units of sigma
K_YAW = 2.0


@dataclass(frozen=True)
class Term:
    name: str
    half_width_mm: float
    why: str

    @property
    def u(self) -> float:
        return self.half_width_mm / math.sqrt(3.0)


def budget(method: str, tol: dict | None = None, clearance: float = POCKET_CLEARANCE_MM,
           outline_align: float = OUTLINE_ALIGN_MM, registration_u_mm: float = 0.0) -> list[Term]:
    t = dict(TOLERANCES_MM, **(tol or {}))
    block = Term("printed block size (FDM/2)", t["fdm"] / 2,
                 "a +-0.20 mm block shifts its centre by up to half that when one edge is registered")
    cal = Term("caliper verification", t["caliper"], "scale ruler / pocket position checked with calipers")
    if method == "paper":
        terms = [Term("laser print position", t["laser_print"], "outline/checkerboard position on the page"),
                 cal, Term("outline alignment (assumed)", outline_align, "block edge on a 0.2 mm line by eye"),
                 block]
    elif method in ("fdm", "cnc"):
        proc = "FDM jig feature" if method == "fdm" else "CNC jig feature (assumed +-0.05)"
        terms = [Term(proc, t[method], "pocket position/size relative to the L-datum"), cal,
                 Term("pocket clearance rattle", clearance, "block anywhere within the per-side clearance"),
                 block]
    else:
        raise ValueError(f"unknown method {method!r}")
    if registration_u_mm:
        # given as a standard uncertainty; convert to an equivalent rectangular half-width
        terms.append(Term("frame registration", registration_u_mm * math.sqrt(3.0),
                          "camera/robot to template/jig frame (checkerboard or TCP divots)"))
    return terms


def u_axis(terms) -> float:
    return math.sqrt(sum(t.u ** 2 for t in terms))


def uncertainty_mm(method: str, **kw) -> float:
    return K95_2D * u_axis(budget(method, **kw))


def uncertainty_deg(method: str, block_L_mm: float, **kw) -> float:
    return math.degrees(K_YAW * math.sqrt(2.0) * u_axis(budget(method, **kw)) / block_L_mm)


def yaw_err_deg(a: float, b: float, sym_deg: float) -> float:
    d = (a - b) % sym_deg
    return min(d, sym_deg - d)


def load_stations(path: Path) -> dict:
    with open(path, newline="") as f:
        return {r["station_id"]: r for r in csv.DictReader(f)}


def score_rows(trials, stations, jig_process="fdm", ruler_x_mm=100.0, ruler_y_mm=100.0, **kw):
    out = []
    for r in trials:
        st = stations[r["station_id"]]
        method = (r.get("method") or "").strip() or ("paper" if st["source"] == "paper" else jig_process)
        gx, gy, gyaw = float(st["x_mm"]), float(st["y_mm"]), float(st["yaw_deg"])
        if st["source"] == "paper":  # measured print scale (100 mm ruler readings) corrects nominal poses
            gx *= ruler_x_mm / 100.0
            gy *= ruler_y_mm / 100.0
        L, W = float(st["block_L_mm"]), float(st["block_W_mm"])
        ex, ey = float(r["est_x_mm"]) - gx, float(r["est_y_mm"]) - gy
        row = dict(r)
        row.update(method=method, gt_x_mm=f"{gx:.4f}", gt_y_mm=f"{gy:.4f}", gt_yaw_deg=f"{gyaw:.3f}",
                   err_x_mm=f"{ex:.4f}", err_y_mm=f"{ey:.4f}", err_xy_mm=f"{math.hypot(ex, ey):.4f}")
        yaw = (r.get("est_yaw_deg") or "").strip()
        row["err_yaw_deg"] = f"{yaw_err_deg(float(yaw), gyaw, 90.0 if L == W else 180.0):.3f}" if yaw else ""
        U = uncertainty_mm(method, **kw)
        row["uncertainty_mm"] = f"{U:.3f}"
        row["uncertainty_deg"] = f"{uncertainty_deg(method, L, **kw):.3f}"
        row["err_exceeds_uncertainty"] = str(math.hypot(ex, ey) > U)
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--stations", type=Path, default=DEFAULT_STATIONS)
    ap.add_argument("--out", type=Path, default=None, help="default: <trials>_scored.csv")
    ap.add_argument("--jig-process", choices=("fdm", "cnc"), default="fdm")
    ap.add_argument("--ruler-x-mm", type=float, default=100.0, help="caliper reading of the X ruler (paper)")
    ap.add_argument("--ruler-y-mm", type=float, default=100.0, help="caliper reading of the Y ruler (paper)")
    ap.add_argument("--cnc-mm", type=float, default=TOLERANCES_MM["cnc"])
    ap.add_argument("--clearance-mm", type=float, default=POCKET_CLEARANCE_MM)
    ap.add_argument("--registration-u-mm", type=float, default=0.0,
                    help="standard uncertainty of the camera-to-frame registration, added in quadrature")
    a = ap.parse_args(argv)
    with open(a.trials, newline="") as f:
        trials = list(csv.DictReader(f))
    rows = score_rows(trials, load_stations(a.stations), a.jig_process, a.ruler_x_mm, a.ruler_y_mm,
                      tol={"cnc": a.cnc_mm}, clearance=a.clearance_mm, registration_u_mm=a.registration_u_mm)
    out = a.out or a.trials.with_name(a.trials.stem + "_scored.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_x = sum(r["err_exceeds_uncertainty"] == "True" for r in rows)
    print(f"scored {len(rows)} trials -> {out}  ({n_x} with err_xy_mm > uncertainty_mm)")
    return 0


# ----------------------------------------------------------------------------------------------------
# JIG_UNCERTAINTY.md (written by generate_ground_truth_jig.py so the document always matches the code)


def uncertainty_markdown(layouts: dict | None = None) -> str:
    lines = [
        "# Ground-truth jig and template uncertainty",
        "",
        "Generated by `generate_ground_truth_jig.py` from the budget in `score_trials.py`; do not edit by hand.",
        "",
        "`score_trials.py` writes `uncertainty_mm` for every trial: the **95 % radius** of where the block",
        "centre really is, relative to the station's nominal pose in the template/jig frame.",
        "Each tolerance is a ±a rectangular limit (standard uncertainty a/√3); terms add in quadrature",
        f"per axis, and the 2-D 95 % radius is {K95_2D:.3f}·u. `uncertainty_deg` is the k = 2 yaw",
        "uncertainty 2·√2·u/L for a block of length L.",
        "",
        "## Tolerances",
        "",
        "| Source | ± mm | Status |",
        "|---|---:|---|",
        f"| Caliper | {TOLERANCES_MM['caliper']:.2f} | given |",
        f"| Laser print | {TOLERANCES_MM['laser_print']:.2f} | given |",
        f"| FDM (jig features and printed blocks) | {TOLERANCES_MM['fdm']:.2f} | given |",
        f"| CNC jig features | {TOLERANCES_MM['cnc']:.2f} | **assumed** (not in the brief; `--cnc-mm`) |",
        f"| Outline alignment on paper | {OUTLINE_ALIGN_MM:.2f} | **assumed**: half the 0.2 mm line width |",
        f"| Pocket clearance (per side) | {POCKET_CLEARANCE_MM:.2f} | design value, `JigParams.clearance` |",
        "",
        "## Budget per method",
        "",
    ]
    for method, title in (("paper", "A4 paper template"), ("fdm", "FDM-printed jig"), ("cnc", "CNC-machined jig")):
        terms = budget(method)
        u = u_axis(terms)
        lines += [f"### {title} (`method={method}`)", "", "| Term | ± a (mm) | u = a/√3 (mm) | Why |",
                  "|---|---:|---:|---|"]
        lines += [f"| {t.name} | {t.half_width_mm:.3f} | {t.u:.4f} | {t.why} |" for t in terms]
        lines += ["", f"Per-axis u = **{u:.3f} mm**; `uncertainty_mm` = **{K95_2D * u:.2f} mm**; "
                  f"`uncertainty_deg` = **{uncertainty_deg(method, 75.0):.2f}°** (75 mm block), "
                  f"**{uncertainty_deg(method, 45.0):.2f}°** (45 mm cube).", ""]
    lines += [
        "## What the number covers, and what it does not",
        "",
        "* It covers the ground truth only: where the block is in the template or jig frame.",
        "* It does **not** cover registering that frame to the cameras or robot. Add that with",
        "  `--registration-u-mm` (a standard uncertainty), e.g. the checkerboard pose residual or the",
        "  3-divot touch-off fit RMS from the xArm.",
        "* For FDM and CNC jigs the pocket clearance dominates. Pushing each block into the pocket corner",
        "  nearest the L-datum removes most of it, but the nominal pose in `ground_truth_stations.csv` is the",
        "  pocket centre, so use the default (centred) budget unless you score against corner-registered poses.",
        "* Paper prints: measure both 100.0 mm rulers and pass `--ruler-x-mm/--ruler-y-mm`; nominal paper",
        "  poses are then scaled about the checkerboard origin. Reject a print outside 99.85–100.15 mm",
        "  rather than correcting it: a large error usually means 'fit to page' was on.",
        "* Yaw: the jig's outlines and pockets are exact; jenga yaw is scored modulo 180°, cube yaw modulo 90°",
        "  (so the cube 90° station is the 0° station turned a quarter turn).",
        "",
        "## Procedure",
        "",
        "1. Print `ground_truth_template_A4_1to1.pdf` at 100 % / actual size, A4, no fit-to-page.",
        "2. Measure both 100.0 mm rulers with calipers and record them on the sheet.",
        "3. Tape the sheet flat. Detect the 4×4 × 10 mm checkerboard; its centre saddle is the origin.",
        "4. Place one block per trial on one outline, run perception, convert the estimate into the page",
        "   frame and append `trial_id, station_id, est_x_mm, est_y_mm, est_yaw_deg` to a CSV.",
        "5. `python score_trials.py --trials trials.csv --ruler-x-mm <X> --ruler-y-mm <Y>`.",
        "",
        "For the jig: touch the xArm TCP into the three divots (D1–D3 on the drawing), fit the jig frame",
        "from those three points, then score with `--jig-process fdm` or `cnc`.",
    ]
    if layouts:
        lines += ["", "## Jig geometry", "", "| File | Plate (mm) | Pockets | Divots D1–D3 (x, y) mm |",
                  "|---|---|---:|---|"]
        for fn, (frame, lay) in layouts.items():
            x0, y0, x1, y1 = lay.plate
            dv = "; ".join(f"({x:.1f}, {y:.1f})" for x, y in lay.divots)
            lines.append(f"| `{fn}` | {x1 - x0:.1f} × {y1 - y0:.1f} × {lay.params.plate_t:g} "
                         f"(+{lay.params.fence_h:g} fence) | {len(lay.pockets)} | {dv} |")
        p = next(iter(layouts.values()))[1].params
        lines += ["", f"Pockets are block + 2 × {p.clearance:.2f} mm, {p.pocket_depth:g} mm deep in a "
                  f"{p.plate_t:g} mm plate. Divots are 90° cones, Ø{2 * p.divot_r:g} mm, {p.divot_r:g} mm deep. "
                  "Frame origin is the intersection of the two L-datum fence faces (x = 0 and y = 0), "
                  "+Z up from the plate's underside."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
