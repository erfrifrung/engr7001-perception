"""Tests for generate_ground_truth_jig.py, jig_drawing.py and score_trials.py.

Run:  python -m pytest versions/v3/tools/ground_truth_jig -q
"""
from __future__ import annotations

import collections
import csv
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_ground_truth_jig as g  # noqa: E402
import score_trials as st  # noqa: E402

OUT = HERE / "outputs"
STLS = sorted(g.LAYOUTS)
MM_PT = 72.0 / 25.4


@pytest.fixture(scope="module")
def regen(tmp_path_factory):
    out = tmp_path_factory.mktemp("jig")
    g.generate(out)
    return out


@pytest.fixture(scope="module")
def layouts():
    return g.all_layouts()


# ---------------------------------------------------------------------------- STL validity


def _mesh_stats(path):
    header, tris = g.read_binary_stl(path)
    directed = collections.Counter()
    verts = set()
    degenerate = 0
    vol = 0.0
    normals_ok = 0
    for n, a, b, c in tris:
        for p, q in ((a, b), (b, c), (c, a)):
            directed[(p, q)] += 1
        verts.update((a, b, c))
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        area2 = math.sqrt(sum(x * x for x in cr))
        degenerate += area2 < 1e-9
        if area2 > 0 and sum(cr[i] / area2 * n[i] for i in range(3)) > 0.999:
            normals_ok += 1
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return header, tris, directed, verts, degenerate, vol, normals_ok


@pytest.mark.parametrize("fn", STLS)
def test_stl_is_binary_watertight_and_manifold(fn, layouts):
    path = OUT / fn
    assert path.read_bytes()[:5] != b"solid", "must be binary, not ASCII STL"
    header, tris, directed, verts, degenerate, vol, normals_ok = _mesh_stats(path)
    assert len(tris) > 100
    assert degenerate == 0
    # closed + 2-manifold + consistently oriented: every directed edge once, and its reverse exactly once
    bad = [e for e, k in directed.items() if k != 1 or directed.get((e[1], e[0])) != 1]
    assert not bad, f"{len(bad)} non-manifold / open / flipped edges, e.g. {bad[:3]}"
    # single closed genus-0 shell (plate with blind pockets, bosses and cone divots): V - E + F == 2
    n_edges = len(directed) // 2
    assert len(verts) - n_edges + len(tris) == 2
    # outward orientation and exact volume against the analytic solid
    frame, lay = layouts[fn]
    assert vol > 0
    assert vol == pytest.approx(g.analytic_volume(lay), rel=1e-6)
    assert normals_ok == len(tris), "stored facet normals must match the winding"
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    x0, y0, x1, y1 = lay.plate
    assert (min(xs), min(ys), max(xs), max(ys)) == pytest.approx((x0, y0, x1, y1), abs=1e-4)
    assert (min(zs), max(zs)) == pytest.approx((0.0, lay.params.plate_t + lay.params.fence_h), abs=1e-6)


@pytest.mark.parametrize("fn", STLS)
def test_committed_stl_matches_generator(fn, regen):
    assert (OUT / fn).read_bytes() == (regen / fn).read_bytes(), "re-run generate_ground_truth_jig.py"


def test_split_plates_fit_a_256mm_bed(layouts):
    for fn in STLS[1:]:
        x0, y0, x1, y1 = layouts[fn][1].plate
        assert max(x1 - x0, y1 - y0) <= 250.0, fn


# ---------------------------------------------------------------------------- jig dimensions


@pytest.mark.parametrize("fn", STLS)
def test_pocket_sizes_yaws_and_offsets(fn, layouts):
    frame, lay = layouts[fn]
    c = lay.params.clearance
    blocks = {b.code for b in g.LAYOUTS[fn][1]}
    keys = {pk.station_key for pk in lay.pockets}
    for b in blocks:
        assert {f"{b}-OFF{o:02.0f}" for o in g.OFFSETS_MM} <= keys
        assert {f"{b}-YAW{y:02.0f}" for y in g.YAWS_DEG} <= keys
    for pk in lay.pockets:
        P = pk.poly
        e0 = math.dist(P[0], P[1])
        e1 = math.dist(P[1], P[2])
        assert e0 == pytest.approx(pk.block.L + 2 * c, abs=3e-3)
        assert e1 == pytest.approx(pk.block.W + 2 * c, abs=3e-3)
        ang = math.degrees(math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0]))
        assert ang == pytest.approx(pk.yaw_deg, abs=0.01)
        assert g.poly_area(P) > 0  # CCW
    # stepped stops: the offset pockets' -X walls step by exactly 0/5/10/15 mm
    for b in blocks:
        off = sorted((pk for pk in lay.pockets if pk.block.code == b and pk.kind == "offset"),
                     key=lambda pk: pk.offset_mm)
        walls = [min(q[0] for q in pk.poly) for pk in off]
        assert [w - walls[0] for w in walls] == pytest.approx(list(g.OFFSETS_MM), abs=2e-3)


@pytest.mark.parametrize("fn", STLS)
def test_features_are_separated_and_inside_plate(fn, layouts):
    _, lay = layouts[fn]
    p = lay.params
    x0, y0, x1, y1 = lay.plate
    feats = [g.bbox(pk.poly) for pk in lay.pockets]
    feats += [g.bbox(f) for f in lay.fences]
    feats += [(x - p.divot_r, y - p.divot_r, x + p.divot_r, y + p.divot_r) for x, y in lay.divots]
    for a in feats:
        assert a[0] > x0 + 1 and a[1] > y0 + 1 and a[2] < x1 - 1 and a[3] < y1 - 1
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            sep = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
            assert sep >= 2.0 - 1e-6, (a, b)
    # pocket field keeps the datum gap from both L-datum faces
    for pk in lay.pockets:
        bx0, by0, _, _ = g.bbox(pk.poly)
        assert bx0 >= p.datum_gap - 1e-6 and by0 >= p.datum_gap - 1e-6
    # three non-collinear divots, well spread for a 3-point frame fit
    (ax, ay), (bx, by), (cx, cy) = lay.divots
    area = abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2
    assert area > 0.3 * (x1 - x0) * (y1 - y0) / 2


def test_divot_is_90_degree_cone(layouts):
    _, lay = layouts[STLS[0]]
    _, tris = g.read_binary_stl(OUT / STLS[0])
    cx, cy = lay.divots[0]
    apex_z = lay.params.plate_t - lay.params.divot_r
    apex = [v for _, *vs in tris for v in vs
            if abs(v[0] - cx) < 1e-3 and abs(v[1] - cy) < 1e-3 and abs(v[2] - apex_z) < 1e-4]
    assert len(apex) == lay.params.divot_segments


# ---------------------------------------------------------------------------- A4 template


def test_template_pdf_is_a4_unscaled_and_labelled():
    pypdf = pytest.importorskip("pypdf")
    r = pypdf.PdfReader(OUT / "ground_truth_template_A4_1to1.pdf")
    assert len(r.pages) == 2
    for page in r.pages:
        assert float(page.mediabox.width) == pytest.approx(210 * MM_PT, abs=0.01)
        assert float(page.mediabox.height) == pytest.approx(297 * MM_PT, abs=0.01)
        assert "/Rotate" not in page or page["/Rotate"] == 0
        text = page.extract_text()
        assert "PRINT AT 100% / ACTUAL SIZE" in text
        assert "100.0 mm CALIPER CHECK (X)" in text and "100.0 mm CALIPER CHECK (Y)" in text
    assert r.trailer["/Root"]["/ViewerPreferences"]["/PrintScaling"] == "/None"


def test_template_matches_generator(regen):
    a = (OUT / "ground_truth_template_A4_1to1.pdf").read_bytes()
    b = (regen / "ground_truth_template_A4_1to1.pdf").read_bytes()
    assert a == b, "re-run generate_ground_truth_jig.py"


def _runs(row):
    runs, start, prev = [], None, None
    for x, dark in enumerate(row):
        if dark and start is None:
            start = x
        if not dark and start is not None:
            runs.append((start + x - 1) / 2)
            start = None
    return runs


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="pdftoppm (poppler) not installed")
def test_template_rulers_measure_100mm_when_rasterised(tmp_path):
    """Rasterise at 254 dpi (10 px/mm) and measure tick-centre spacing on both rulers."""
    for i, pg in enumerate(g.TEMPLATE_PAGES, 1):
        stem = tmp_path / f"p{i}"
        subprocess.run(["pdftoppm", "-r", "254", "-gray", "-f", str(i), "-l", str(i),
                        str(OUT / "ground_truth_template_A4_1to1.pdf"), str(stem)], check=True)
        pgm = next(tmp_path.glob(f"p{i}*.pgm")).read_bytes()
        magic, dims, maxv, px = pgm.split(b"\n", 3)
        w, h = map(int, dims.split())
        hx, hy = pg.hruler
        row = h - round((hy + 3.0) * 10)  # 3 mm up the ticks: only 2 mm ticks and longer are crossed
        ticks = _runs([px[row * w + x] < 128 for x in range(round((hx - 3) * 10), round((hx + 103) * 10))])
        assert len(ticks) == 21  # 5 mm and 10 mm ticks reach 3 mm
        assert (ticks[-1] - ticks[0]) / 10 == pytest.approx(100.0, abs=0.15)
        vx, vy = pg.vruler
        col = round((vx - 3.0) * 10)
        rows = range(h - round((vy + 103) * 10), h - round((vy - 3) * 10))
        vt = _runs([px[r * w + col] < 128 for r in rows])
        assert len(vt) == 21
        assert (vt[-1] - vt[0]) / 10 == pytest.approx(100.0, abs=0.15)


def test_template_stations_are_exact():
    rows = g.template_stations()
    assert len(rows) == 2 * (len(g.OFFSETS_MM) + len(g.YAWS_DEG))
    for pg in g.TEMPLATE_PAGES:
        mine = [s for s in rows if s.frame == f"paper_A4_{pg.page_id}"]
        off = sorted((s for s in mine if s.kind == "offset"), key=lambda s: s.offset_mm)
        assert [s.x_mm - off[0].x_mm for s in off] == pytest.approx(list(g.OFFSETS_MM), abs=1e-12)
        assert off[0].x_mm == pytest.approx(pg.datum_x + pg.block.L / 2 - pg.origin[0])
        yaws = [s for s in mine if s.kind == "yaw"]
        assert sorted(s.yaw_deg for s in yaws) == sorted(g.YAWS_DEG)
        assert len({(s.x_mm, s.y_mm) for s in yaws}) == 1
        # every outline stays on the printable page (>= 8 mm from the edge)
        for s in mine:
            x0, y0, x1, y1 = g.bbox(g.rect_poly(s.x_mm + pg.origin[0], s.y_mm + pg.origin[1],
                                                pg.block.L, pg.block.W, s.yaw_deg))
            assert x0 >= 8 and y0 >= 8 and x1 <= g.A4_W - 8 and y1 <= g.A4_H - 25


def test_rect_poly_rotation():
    P = g.rect_poly(0, 0, 75, 25, 30)
    assert math.degrees(math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0])) == pytest.approx(30)
    assert g.poly_area(P) == pytest.approx(75 * 25)


# ---------------------------------------------------------------------------- stations CSV, drawing, md


def test_station_csv_matches_generator(regen):
    assert (OUT / "ground_truth_stations.csv").read_text() == (regen / "ground_truth_stations.csv").read_text()
    with open(OUT / "ground_truth_stations.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["station_id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert {r["frame"] for r in rows} == {"paper_A4_P1", "paper_A4_P2", "jig_combined", "jig_plateA", "jig_plateB"}


def test_drawing_svg_and_pdf(regen):
    svg = (OUT / "jig_workshop_drawing.svg").read_text()
    assert svg == (regen / "jig_workshop_drawing.svg").read_text()
    root = ET.fromstring(svg)
    assert root.get("width") == "420mm" and root.get("height") == "297mm"
    text = "".join(t.text or "" for t in root.iter("{http://www.w3.org/2000/svg}text"))
    for needle in ("FIRST ANGLE", "ISO 2768-mK", "BS 8888", "FEATURE TABLE", "D1", "J-YAW45", "C-OFF15"):
        assert needle in text
    pypdf = pytest.importorskip("pypdf")
    r = pypdf.PdfReader(OUT / "jig_workshop_drawing.pdf")
    assert float(r.pages[0].mediabox.width) == pytest.approx(420 * MM_PT, abs=0.01)


def test_uncertainty_md_matches_generator(regen):
    assert (OUT / "JIG_UNCERTAINTY.md").read_text() == (regen / "JIG_UNCERTAINTY.md").read_text()


# ---------------------------------------------------------------------------- score_trials


def test_budget_values():
    # paper: print 0.15, caliper 0.02, outline 0.10, block 0.10 -> u = sqrt(sum a^2 / 3)
    u = math.sqrt((0.15 ** 2 + 0.02 ** 2 + 0.10 ** 2 + 0.10 ** 2) / 3)
    assert st.u_axis(st.budget("paper")) == pytest.approx(u)
    assert st.uncertainty_mm("paper") == pytest.approx(st.K95_2D * u)
    assert st.K95_2D == pytest.approx(2.4477, abs=1e-4)
    u_fdm = math.sqrt((0.20 ** 2 + 0.02 ** 2 + 0.30 ** 2 + 0.10 ** 2) / 3)
    assert st.u_axis(st.budget("fdm")) == pytest.approx(u_fdm)
    assert st.uncertainty_mm("cnc") < st.uncertainty_mm("fdm")
    assert st.uncertainty_mm("cnc", tol={"cnc": 0.2}) == pytest.approx(st.uncertainty_mm("fdm"))
    # registration adds in quadrature as a standard uncertainty
    assert st.u_axis(st.budget("paper", registration_u_mm=0.5)) == pytest.approx(math.hypot(u, 0.5))
    with pytest.raises(ValueError):
        st.budget("laser")


def test_yaw_symmetry():
    assert st.yaw_err_deg(179.0, 0.0, 180.0) == pytest.approx(1.0)
    assert st.yaw_err_deg(89.0, 0.0, 90.0) == pytest.approx(1.0)
    assert st.yaw_err_deg(46.0, 45.0, 180.0) == pytest.approx(1.0)


def test_score_trials_cli(tmp_path):
    trials = tmp_path / "trials.csv"
    trials.write_text("trial_id,station_id,est_x_mm,est_y_mm,est_yaw_deg\n"
                      "t1,P1-J-OFF05,47.60,157.50,0.5\n"
                      "t2,P2-C-YAW30,115.0,80.0,-59.0\n"
                      "t3,COMBINED-J-YAW45,0,0,\n")
    assert st.main(["--trials", str(trials), "--ruler-x-mm", "100.1"]) == 0
    with open(tmp_path / "trials_scored.csv", newline="") as f:
        rows = {r["trial_id"]: r for r in csv.DictReader(f)}
    t1 = rows["t1"]
    assert t1["method"] == "paper"
    assert float(t1["gt_x_mm"]) == pytest.approx(47.5 * 1.001)
    assert float(t1["err_xy_mm"]) == pytest.approx(abs(47.60 - 47.5 * 1.001), abs=1e-4)
    assert float(t1["uncertainty_mm"]) == pytest.approx(st.uncertainty_mm("paper"), abs=1e-3)
    assert t1["err_exceeds_uncertainty"] == "False"
    assert float(rows["t2"]["err_yaw_deg"]) == pytest.approx(1.0)  # cube: modulo 90
    t3 = rows["t3"]
    assert t3["method"] == "fdm" and t3["err_yaw_deg"] == ""
    assert float(t3["uncertainty_mm"]) == pytest.approx(st.uncertainty_mm("fdm"), abs=1e-3)
    assert t3["err_exceeds_uncertainty"] == "True"
