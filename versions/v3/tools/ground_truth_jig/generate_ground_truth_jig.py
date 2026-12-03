#!/usr/bin/env python3
"""Generate the WP3 physical ground-truth kit for printed-block perception trials.

Outputs (written to ``outputs/`` next to this file by default):

* ``jenga_stop_jig_75x25x15.stl``            combined stop jig (all stations, 3 xArm TCP divots)
* ``jenga_stop_jig_75x25x15_plateA_jenga.stl`` FDM-bed-sized split: 75x25x15 block stations only
* ``jenga_stop_jig_75x25x15_plateB_cube.stl``  FDM-bed-sized split: 45x45x45 cube stations only
* ``ground_truth_template_A4_1to1.pdf``       2-page A4 template, true 1:1 (print at 100 % / actual size)
* ``jig_workshop_drawing.svg`` / ``.pdf``      BS 8888-style dimensioned drawing of the combined jig (A3, 1:2)
* ``ground_truth_stations.csv``               nominal block pose for every outline / pocket (frame per row)
* ``JIG_UNCERTAINTY.md``                       tolerance propagation, generated from ``score_trials.py``

Geometry is pure Python (no CAD kernel).  The STL is a 2.5-D solid: a plate with blind pockets, raised
L-datum fences and 90-degree conical divots.  The top face is triangulated with a slab (trapezoid)
decomposition and every wall is split at the same slab lines, so the mesh is conforming, closed and
2-manifold by construction; ``test_ground_truth_jig.py`` checks this on the written files.

Dependencies: Python >= 3.10 and ``reportlab`` (PDF output).  Tests also use ``pypdf`` and ``pytest``;
pdftoppm (poppler) is optional and enables a raster scale test.  Tested versions are pinned in
``requirements.txt``.
"""
from __future__ import annotations

import argparse
import csv
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "outputs"
sys.path.insert(0, str(HERE))

import score_trials  # noqa: E402  (uncertainty model lives with the scorer)

SNAP = 1e-3  # mm; every STL polygon vertex is snapped to a 1 micrometre grid
A4_W, A4_H = 210.0, 297.0
A3_W, A3_H = 420.0, 297.0
OFFSETS_MM = (0.0, 5.0, 10.0, 15.0)
YAWS_DEG = (0.0, 30.0, 45.0, 60.0, 90.0)


@dataclass(frozen=True)
class Block:
    code: str
    name: str
    L: float  # mm, along block x at yaw 0
    W: float  # mm, along block y at yaw 0
    H: float  # mm

    @property
    def label(self) -> str:
        return f"{self.L:g}x{self.W:g}x{self.H:g}"


JENGA = Block("J", "jenga_75x25x15", 75.0, 25.0, 15.0)
CUBE = Block("C", "cube_45x45x45", 45.0, 45.0, 45.0)
BLOCKS = (JENGA, CUBE)


@dataclass(frozen=True)
class JigParams:
    plate_t: float = 6.0          # plate thickness
    pocket_depth: float = 3.0     # blind pocket depth
    clearance: float = 0.30       # per side, pocket = block + 2*clearance (FDM blocks are +-0.20)
    web: float = 6.0              # minimum material between pocket bounding boxes
    datum_gap: float = 6.0        # L-datum face to nearest pocket
    fence_w: float = 8.0
    fence_h: float = 10.0         # fence height above plate top
    fence_margin: float = 3.0     # plate edge outside the fences
    corner_relief: float = 3.0    # gap at the L corner (no fence) so chips/burrs cannot hold a part off
    divot_r: float = 3.0          # 90 deg included cone, so depth == radius
    divot_segments: int = 32
    divot_strip: float = 12.0     # plate strip on +X and +Y sides that carries the divots
    max_width: float = 0.0        # 0 = choose the most square packing automatically


# ----------------------------------------------------------------------------------------------------
# small geometry helpers


def _snap(v: float) -> float:
    return round(round(v / SNAP) * SNAP, 6)


def rect_poly(cx: float, cy: float, L: float, W: float, yaw_deg: float, snap: bool = False):
    """CCW corners of an L x W rectangle centred at (cx, cy) rotated by yaw (deg, CCW from +X)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    pts = []
    for dx, dy in ((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)):
        x, y = cx + dx * c - dy * s, cy + dx * s + dy * c
        pts.append((_snap(x), _snap(y)) if snap else (x, y))
    return pts


def poly_area(poly) -> float:
    n = len(poly)
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))


def bbox(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def regular_poly(cx, cy, r, n):
    return [(_snap(cx + r * math.cos(2 * math.pi * i / n)), _snap(cy + r * math.sin(2 * math.pi * i / n)))
            for i in range(n)]


# ----------------------------------------------------------------------------------------------------
# stations (shared by jig and documentation)


@dataclass
class Station:
    station_id: str
    frame: str
    source: str        # "paper" or "jig"
    block: Block
    kind: str          # "offset" or "yaw"
    offset_mm: float
    yaw_deg: float     # nominal block yaw in the frame
    x_mm: float        # nominal block centre in the frame
    y_mm: float

    def row(self) -> dict:
        return dict(station_id=self.station_id, frame=self.frame, source=self.source, block=self.block.name,
                    block_L_mm=f"{self.block.L:.3f}", block_W_mm=f"{self.block.W:.3f}",
                    block_H_mm=f"{self.block.H:.3f}", kind=self.kind, offset_mm=f"{self.offset_mm:.3f}",
                    yaw_deg=f"{self.yaw_deg:.3f}", x_mm=f"{self.x_mm:.4f}", y_mm=f"{self.y_mm:.4f}")


STATION_FIELDS = list(Station("", "", "", JENGA, "", 0, 0, 0, 0).row().keys())


# ----------------------------------------------------------------------------------------------------
# A4 1:1 template


@dataclass(frozen=True)
class TemplatePage:
    block: Block
    page_id: str
    origin: tuple[float, float]           # page mm of the checkerboard centre saddle = frame origin
    datum_x: float                        # page x of the 0 mm offset datum line
    offset_rows_y: tuple[float, ...]      # page y of the lower block edge of each offset outline
    rosette: tuple[float, float]          # page centre of the yaw rosette
    table_xy: tuple[float, float]         # page top-left of the pose table
    vruler: tuple[float, float]           # (x, y0) of the vertical 100 mm ruler
    hruler: tuple[float, float] = (70.0, 20.0)


TEMPLATE_PAGES = (
    TemplatePage(JENGA, "P1", (35.0, 35.0), 40.0, (150.0, 180.0, 210.0, 240.0), (140.0, 100.0),
                 (15.0, 140.0), (193.0, 150.0)),
    TemplatePage(CUBE, "P2", (35.0, 35.0), 40.0, (70.0, 120.0, 170.0, 220.0), (150.0, 115.0),
                 (112.0, 262.0), (196.0, 160.0)),
)


def template_stations() -> list[Station]:
    out = []
    for pg in TEMPLATE_PAGES:
        b, (ox, oy) = pg.block, pg.origin
        frame = f"paper_A4_{pg.page_id}"
        for off, ry in zip(OFFSETS_MM, pg.offset_rows_y):
            cx, cy = pg.datum_x + off + b.L / 2, ry + b.W / 2
            out.append(Station(f"{pg.page_id}-{b.code}-OFF{off:02.0f}", frame, "paper", b, "offset", off, 0.0,
                               cx - ox, cy - oy))
        for yaw in YAWS_DEG:
            out.append(Station(f"{pg.page_id}-{b.code}-YAW{yaw:02.0f}", frame, "paper", b, "yaw", 0.0, yaw,
                               pg.rosette[0] - ox, pg.rosette[1] - oy))
    return out


_DASHES = {0.0: None, 5.0: (3, 1.2), 10.0: (1.2, 1.2), 15.0: (4, 1, 1, 1),
           30.0: (3, 1.2), 45.0: (1.2, 1.2), 60.0: (4, 1, 1, 1), 90.0: (6, 1.5)}


def write_template_pdf(path: Path) -> dict:
    """Write the 2-page A4 template.  Returns layout facts used by the tests."""
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=(A4_W * mm, A4_H * mm), invariant=1, pageCompression=0)
    c.setTitle("WP3 ground-truth template A4 1:1")
    c.setAuthor("engr7001-perception generate_ground_truth_jig.py")
    c.setViewerPreference("PrintScaling", "None")  # ask viewers not to "fit to page"
    stations = template_stations()
    facts = {"pages": []}

    def L(x0, y0, x1, y1):
        c.line(x0 * mm, y0 * mm, x1 * mm, y1 * mm)

    def T(x, y, s, size=7, font="Helvetica", anchor="l"):
        c.setFont(font, size)
        f = {"l": c.drawString, "c": c.drawCentredString, "r": c.drawRightString}[anchor]
        f(x * mm, y * mm, s)

    def poly(pts, dash=None, width=0.2):
        c.setLineWidth(width * mm)
        c.setDash([d * mm for d in dash] if dash else [])
        p = c.beginPath()
        p.moveTo(pts[0][0] * mm, pts[0][1] * mm)
        for x, y in pts[1:]:
            p.lineTo(x * mm, y * mm)
        p.close()
        c.drawPath(p, stroke=1, fill=0)
        c.setDash([])

    for pg in TEMPLATE_PAGES:
        b, (ox, oy) = pg.block, pg.origin
        c.setStrokeColorRGB(0, 0, 0)
        c.setFillColorRGB(0, 0, 0)
        # header
        T(15, 289, f"WP3 GROUND-TRUTH TEMPLATE {pg.page_id}/2  -  {b.label} mm blocks  -  frame paper_A4_{pg.page_id}",
          8.5, "Helvetica-Bold")
        T(15, 284.5, "PRINT AT 100% / ACTUAL SIZE.  Turn OFF 'Fit to page', 'Shrink oversized pages' and "
          "'Scale to fit'.  A4 portrait, no duplex.", 7.5, "Helvetica-Bold")
        T(15, 280.5, "Before use: the 100.0 mm rulers must read 100.0 mm with calipers (accept 99.85-100.15). "
          "Record both readings: X ____ mm  Y ____ mm", 6.5)
        T(15, 276.5, "Outlines are exact block footprints (line centre = block edge).  Origin = centre saddle of "
          "the checkerboard, +X right, +Y up.  Poses: ground_truth_stations.csv", 6.5)

        # checkerboard 4x4 x 10 mm centred on origin
        sq = 10.0
        for i in range(4):
            for j in range(4):
                if (i + j) % 2 == 0:
                    c.rect((ox - 2 * sq + i * sq) * mm, (oy - 2 * sq + j * sq) * mm, sq * mm, sq * mm, stroke=0, fill=1)
        c.setLineWidth(0.15 * mm)
        c.rect((ox - 2 * sq) * mm, (oy - 2 * sq) * mm, 4 * sq * mm, 4 * sq * mm, stroke=1, fill=0)
        # axes from the board edge
        c.setLineWidth(0.3 * mm)
        L(ox + 2 * sq + 2, oy, ox + 2 * sq + 14, oy)
        L(ox + 2 * sq + 14, oy, ox + 2 * sq + 11.5, oy + 1.2)
        L(ox + 2 * sq + 14, oy, ox + 2 * sq + 11.5, oy - 1.2)
        T(ox + 2 * sq + 15, oy - 1, "+X", 7, "Helvetica-Bold")
        L(ox, oy + 2 * sq + 2, ox, oy + 2 * sq + 14)
        L(ox, oy + 2 * sq + 14, ox - 1.2, oy + 2 * sq + 11.5)
        L(ox, oy + 2 * sq + 14, ox + 1.2, oy + 2 * sq + 11.5)
        T(ox - 2, oy + 2 * sq + 15, "+Y", 7, "Helvetica-Bold")
        T(ox - 2 * sq, oy - 2 * sq - 4, "ORIGIN = centre saddle, 4x4 x 10.0 mm", 5.5)

        # 100 mm rulers (X and Y, printers can scale the axes differently)
        hx, hy = pg.hruler
        c.setLineWidth(0.15 * mm)
        L(hx, hy, hx + 100, hy)
        for k in range(101):
            ln = 5 if k % 10 == 0 else (3.5 if k % 5 == 0 else 2)
            L(hx + k, hy, hx + k, hy + ln)
            if k % 10 == 0:
                T(hx + k, hy + 6, str(k), 5.5, anchor="c")
        T(hx + 50, hy - 4, "100.0 mm CALIPER CHECK (X): measure between the centres of the 0 and 100 ticks", 5.5,
          anchor="c")
        vx, vy = pg.vruler
        L(vx, vy, vx, vy + 100)
        for k in range(101):
            ln = 5 if k % 10 == 0 else (3.5 if k % 5 == 0 else 2)
            L(vx - ln, vy + k, vx, vy + k)
            if k % 10 == 0:
                T(vx - 6.5, vy + k - 0.8, str(k), 5.5, anchor="r")
        c.saveState()
        c.translate((vx + 3.5) * mm, (vy + 50) * mm)
        c.rotate(90)
        T(0, 0, "100.0 mm CALIPER CHECK (Y)", 5.5, anchor="c")
        c.restoreState()

        # offset staircase
        c.setLineWidth(0.15 * mm)
        c.setDash([1 * mm, 1 * mm])
        top = pg.offset_rows_y[-1] + b.W + 4
        L(pg.datum_x, pg.offset_rows_y[0] - 4, pg.datum_x, top)
        c.setDash([])
        T(pg.datum_x - 1, top + 1, "0 mm offset datum", 5.5)
        pst = {s.station_id: s for s in stations}
        for off, ry in zip(OFFSETS_MM, pg.offset_rows_y):
            sid = f"{pg.page_id}-{b.code}-OFF{off:02.0f}"
            s = pst[sid]
            pts = rect_poly(s.x_mm + ox, s.y_mm + oy, b.L, b.W, 0.0)
            poly(pts, None, 0.2)
            T(pg.datum_x + off + 1.5, ry + b.W / 2 - 1, f"{sid}  +{off:g} mm", 6, "Helvetica-Bold")
            # offset witness marks on the datum line
            c.setLineWidth(0.15 * mm)
            if off:
                L(pg.datum_x, ry + b.W / 2, pg.datum_x + off, ry + b.W / 2)

        # yaw rosette (outlines overlap: use one at a time)
        rx, ry = pg.rosette
        for yaw in YAWS_DEG:
            sid = f"{pg.page_id}-{b.code}-YAW{yaw:02.0f}"
            poly(rect_poly(rx, ry, b.L, b.W, yaw), _DASHES[yaw], 0.2)
            r = math.hypot(b.L, b.W) / 2 + 2.5
            # label beyond the +X end of the block's long axis direction
            a = math.radians(yaw)
            lx, ly = rx + (b.L / 2 + 3) * math.cos(a), ry + (b.L / 2 + 3) * math.sin(a)
            if b.L == b.W:  # cube: label at the corner direction to separate labels
                lx, ly = rx + r * math.cos(a + math.radians(45)), ry + r * math.sin(a + math.radians(45))
            T(lx, ly - 1, f"{yaw:g}°", 6.5, "Helvetica-Bold", anchor="c")
        c.setLineWidth(0.15 * mm)
        L(rx - 3, ry, rx + 3, ry)
        L(rx, ry - 3, rx, ry + 3)
        T(rx, ry - math.hypot(b.L, b.W) / 2 - 6, "YAW ROSETTE: centre (+) is the block centre; place ONE block at a time",
          5.5, anchor="c")

        # pose table
        tx, ty = pg.table_xy
        T(tx, ty, "Nominal block pose in this page's frame (mm, deg)", 6, "Helvetica-Bold")
        T(tx, ty - 4, "station            x          y        yaw", 6, "Courier-Bold")
        k = 0
        for s in stations:
            if s.frame != f"paper_A4_{pg.page_id}":
                continue
            k += 1
            T(tx, ty - 4 - 3.6 * k, f"{s.station_id:<13}{s.x_mm:9.2f}{s.y_mm:10.2f}{s.yaw_deg:8.1f}", 6, "Courier")
        T(tx, ty - 4 - 3.6 * (k + 1) - 1, "Uncertainty: JIG_UNCERTAINTY.md (paper row)", 5.5)

        facts["pages"].append(dict(page=pg.page_id, hruler=(hx, hy, hx + 100, hy), vruler=(vx, vy, vx, vy + 100)))
        c.showPage()
    c.save()
    return facts


# ----------------------------------------------------------------------------------------------------
# jig layout


@dataclass
class Pocket:
    station_key: str
    block: Block
    kind: str
    offset_mm: float
    yaw_deg: float
    cx: float
    cy: float
    poly: list  # snapped CCW pocket outline (block + clearance)


def _items_for(block: Block, p: JigParams):
    """Packing items: (w, h, builder(x0, y0) -> [Pocket])."""
    c2 = 2 * p.clearance
    items = []
    # staircase of offset stops: each row's pocket wall steps +5 mm from the 0 mm row
    pitch = block.W + c2 + p.web
    w = block.L + c2 + max(OFFSETS_MM)
    h = len(OFFSETS_MM) * (block.W + c2) + (len(OFFSETS_MM) - 1) * p.web

    def stair(x0, y0, block=block):
        out = []
        for i, off in enumerate(OFFSETS_MM):
            cx = x0 + off + p.clearance + block.L / 2
            cy = y0 + i * pitch + p.clearance + block.W / 2
            out.append(Pocket(f"{block.code}-OFF{off:02.0f}", block, "offset", off, 0.0, cx, cy,
                              rect_poly(cx, cy, block.L + c2, block.W + c2, 0.0, snap=True)))
        return out

    items.append((w, h, stair, f"{block.code}-STAIR"))
    for yaw in YAWS_DEG:
        x0, y0, x1, y1 = bbox(rect_poly(0, 0, block.L + c2, block.W + c2, yaw))

        def one(xa, ya, yaw=yaw, x0=x0, y0=y0, block=block):
            cx, cy = xa - x0, ya - y0
            return [Pocket(f"{block.code}-YAW{yaw:02.0f}", block, "yaw", 0.0, yaw, cx, cy,
                           rect_poly(cx, cy, block.L + c2, block.W + c2, yaw, snap=True))]

        items.append((x1 - x0, y1 - y0, one, f"{block.code}-YAW{yaw:02.0f}"))
    return items


def _pack(items, gap, max_w):
    """Bottom-left rectangle packing.  Returns placements [(x, y, item)] and the used (W, H)."""
    order = sorted(items, key=lambda it: (-it[1], -it[0], it[3]))
    placed = []
    for it in order:
        w, h = it[0], it[1]
        xs = sorted({0.0} | {px + pw + gap for px, py, pw, ph, _ in placed})
        ys = sorted({0.0} | {py + ph + gap for px, py, pw, ph, _ in placed})
        best = None
        for y in ys:
            for x in xs:
                if x + w > max_w + 1e-9:
                    continue
                if any(x < px + pw + gap and px < x + w + gap and y < py + ph + gap and py < y + h + gap
                       for px, py, pw, ph, _ in placed):
                    continue
                best = (x, y)
                break
            if best:
                break
        if best is None:
            return None, (math.inf, math.inf)
        placed.append((best[0], best[1], w, h, it))
    W = max(px + pw for px, py, pw, ph, _ in placed)
    H = max(py + ph for px, py, pw, ph, _ in placed)
    return placed, (W, H)


@dataclass
class JigLayout:
    name: str
    params: JigParams
    plate: tuple[float, float, float, float]   # x0, y0, x1, y1 (jig frame: origin at L-datum corner)
    pockets: list
    fences: list        # CCW rectangles
    divots: list        # (cx, cy)
    inner: tuple[float, float]  # (x, y) extent of the pocket field incl. datum gaps

    def stations(self, frame: str) -> list[Station]:
        return [Station(f"{frame.split('_', 1)[1].upper()}-{pk.station_key}", frame, "jig", pk.block, pk.kind,
                        pk.offset_mm, pk.yaw_deg, round(pk.cx, 4), round(pk.cy, 4)) for pk in self.pockets]


def build_layout(name: str, blocks, p: JigParams = JigParams()) -> JigLayout:
    items = [it for b in blocks for it in _items_for(b, p)]
    widest = max(it[0] for it in items)
    if p.max_width:
        placed, (W, H) = _pack(items, p.web, p.max_width)
    else:
        best = None
        mw = widest
        total = sum(it[0] for it in items) + p.web * len(items)
        while mw <= total + 1:
            pl, (W, H) = _pack(items, p.web, mw)
            if pl is not None:
                key = (round(max(W, H), 3), round(W * H, 1))
                if best is None or key < best[0]:
                    best = (key, pl, W, H)
            mw += 2.5
        _, placed, W, H = best
    g = p.datum_gap
    pockets = []
    for x, y, w, h, it in sorted(placed, key=lambda t: t[4][3]):
        pockets.extend(it[2](g + x, g + y))
    xin, yin = g + W + g, g + H + g
    edge = p.fence_w + p.fence_margin
    plate = (-edge, -edge, _snap(xin + p.divot_strip), _snap(yin + p.divot_strip))
    fences = [
        rect_from(p.corner_relief, -p.fence_w, xin, 0.0),   # X fence: datum face y = 0
        rect_from(-p.fence_w, p.corner_relief, 0.0, yin),   # Y fence: datum face x = 0
    ]
    divots = [(_snap(xin + p.divot_strip / 2), _snap(-edge / 2)),
              (_snap(xin + p.divot_strip / 2), _snap(yin + p.divot_strip / 2)),
              (_snap(-edge / 2), _snap(yin + p.divot_strip / 2))]
    return JigLayout(name, p, plate, pockets, fences, divots, (_snap(xin), _snap(yin)))


def rect_from(x0, y0, x1, y1):
    x0, y0, x1, y1 = map(_snap, (x0, y0, x1, y1))
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# ----------------------------------------------------------------------------------------------------
# meshing


def _top_face(outer, holes):
    """Slab decomposition of (outer minus holes).  Returns (triangles, edge_points_fn)."""
    polys = [outer] + holes
    xs = sorted({x for poly in polys for x, _ in poly})
    xi = {x: i for i, x in enumerate(xs)}
    edges = []
    for poly in polys:
        for i in range(len(poly)):
            edges.append((poly[i], poly[(i + 1) % len(poly)]))

    def y_at(e, k):
        (x0, y0), (x1, y1) = e
        x = xs[k]
        if x == x0:
            return y0
        if x == x1:
            return y1
        return y0 + (x - x0) / (x1 - x0) * (y1 - y0)

    spans = []
    for e in edges:
        (x0, _), (x1, _) = e
        if x0 != x1:
            spans.append((min(xi[x0], xi[x1]), max(xi[x0], xi[x1]), e))
    traps = []
    line_pts = [set() for _ in xs]
    for k in range(len(xs) - 1):
        act = [e for a, b, e in spans if a <= k and b >= k + 1]
        act.sort(key=lambda e: y_at(e, k) + y_at(e, k + 1))
        if len(act) % 2:
            raise ValueError("odd number of edges in slab; polygons overlap or touch")
        for j in range(0, len(act), 2):
            lo, hi = act[j], act[j + 1]
            t = (k, y_at(lo, k), y_at(hi, k), y_at(lo, k + 1), y_at(hi, k + 1))
            if t[1] > t[2] + 1e-9 or t[3] > t[4] + 1e-9:
                raise ValueError("crossing edges; polygons overlap")
            traps.append(t)
            line_pts[k].update((t[1], t[2]))
            line_pts[k + 1].update((t[3], t[4]))
    line_sorted = [sorted(s) for s in line_pts]
    tris = []
    for k, la, ha, lb, hb in traps:
        xa, xb = xs[k], xs[k + 1]
        ring = [(xa, la), (xb, lb)]
        ring += [(xb, y) for y in line_sorted[k + 1] if lb < y < hb]
        ring += [(xb, hb), (xa, ha)]
        ring += [(xa, y) for y in reversed(line_sorted[k]) if la < y < ha]
        ring = _dedup_ring(ring)
        tris.extend(_fan(ring))

    def edge_points(p, q):
        if p[0] != q[0]:
            a, b = xi[p[0]], xi[q[0]]
            ks = range(a, b + 1) if a < b else range(a, b - 1, -1)
            return [(xs[k], y_at((p, q), k)) for k in ks]
        k = xi[p[0]]
        lo, hi = sorted((p[1], q[1]))
        ys = [y for y in line_sorted[k] if lo < y < hi]
        ys = ys if p[1] < q[1] else ys[::-1]
        return [p] + [(p[0], y) for y in ys] + [q]

    return tris, edge_points


def _dedup_ring(ring):
    out = []
    for pt in ring:
        if not out or out[-1] != pt:
            out.append(pt)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _fan(ring):
    """Triangulate a convex ring (possibly with collinear points) by a fan from its vertex centroid."""
    if len(ring) == 3:
        return [tuple(ring)]
    cx = sum(p[0] for p in ring) / len(ring)
    cy = sum(p[1] for p in ring) / len(ring)
    c = (cx, cy)
    return [(c, ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]


def _ring(poly, edge_points):
    pts = []
    for i in range(len(poly)):
        pts.extend(edge_points(poly[i], poly[(i + 1) % len(poly)])[:-1])
    return pts


def mesh_layout(lay: JigLayout):
    """Return a list of triangles ((x,y,z) x 3), outward-facing CCW."""
    p = lay.params
    T = p.plate_t
    x0, y0, x1, y1 = lay.plate
    outer = rect_from(x0, y0, x1, y1)
    pockets = [pk.poly for pk in lay.pockets]
    divots = [regular_poly(cx, cy, p.divot_r, p.divot_segments) for cx, cy in lay.divots]
    holes = pockets + lay.fences + divots
    top, ep = _top_face(outer, holes)
    tris = [tuple((x, y, T) for x, y in t) for t in top]

    def walls(poly, z0, z1, outward_right):
        ring = _ring(poly, ep)
        out = []
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            ab, bb, bt, at = (a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)
            if outward_right:
                out += [(ab, bb, bt), (ab, bt, at)]
            else:
                out += [(bb, ab, at), (bb, at, bt)]
        return out, ring

    def cap(ring, z, up):
        out = []
        for t in _fan(ring):
            t3 = tuple((x, y, z) for x, y in t)
            out.append(t3 if up else (t3[0], t3[2], t3[1]))
        return out

    w, ring = walls(outer, 0.0, T, True)
    tris += w + cap(ring, 0.0, False)
    for poly in pockets:
        w, ring = walls(poly, T - p.pocket_depth, T, False)
        tris += w + cap(ring, T - p.pocket_depth, True)
    for poly in lay.fences:
        w, ring = walls(poly, T, T + p.fence_h, True)
        tris += w + cap(ring, T + p.fence_h, True)
    for (cx, cy), poly in zip(lay.divots, divots):
        ring = _ring(poly, ep)
        apex = (cx, cy, T - p.divot_r)
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            tris.append(((a[0], a[1], T), (b[0], b[1], T), apex))
    return tris


def analytic_volume(lay: JigLayout) -> float:
    p = lay.params
    x0, y0, x1, y1 = lay.plate
    v = (x1 - x0) * (y1 - y0) * p.plate_t
    v -= sum(poly_area(pk.poly) for pk in lay.pockets) * p.pocket_depth
    v += sum(poly_area(f) for f in lay.fences) * p.fence_h
    v -= sum(poly_area(regular_poly(cx, cy, p.divot_r, p.divot_segments)) * p.divot_r / 3 for cx, cy in lay.divots)
    return v


def write_binary_stl(path: Path, tris, name: str) -> None:
    header = f"WP3 ground-truth jig {name} mm".encode()[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            n = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            f.write(struct.pack("<12fH", nx / n, ny / n, nz / n, *a, *b, *c, 0))


def read_binary_stl(path: Path):
    data = Path(path).read_bytes()
    (n,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * n:
        raise ValueError(f"{path}: size {len(data)} != 84 + 50*{n}")
    tris = []
    for i in range(n):
        vals = struct.unpack_from("<12f", data, 84 + 50 * i)
        tris.append((vals[0:3], vals[3:6], vals[6:9], vals[9:12]))
    return data[:80], tris


# ----------------------------------------------------------------------------------------------------
# drivers


LAYOUTS = {
    "jenga_stop_jig_75x25x15.stl": ("jig_combined", BLOCKS),
    "jenga_stop_jig_75x25x15_plateA_jenga.stl": ("jig_plateA", (JENGA,)),
    "jenga_stop_jig_75x25x15_plateB_cube.stl": ("jig_plateB", (CUBE,)),
}


def all_layouts(p: JigParams = JigParams()):
    return {fn: (frame, build_layout(frame, blocks, p)) for fn, (frame, blocks) in LAYOUTS.items()}


def write_stations_csv(path: Path, stations) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STATION_FIELDS, lineterminator="\n")
        w.writeheader()
        for s in stations:
            w.writerow(s.row())


def generate(out: Path, only: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    if only in (None, "pdf"):
        result["template"] = write_template_pdf(out / "ground_truth_template_A4_1to1.pdf")
    stations = template_stations()
    layouts = all_layouts()
    for fn, (frame, lay) in layouts.items():
        stations += lay.stations(frame)
        if only in (None, "stl"):
            write_binary_stl(out / fn, mesh_layout(lay), frame)
    write_stations_csv(out / "ground_truth_stations.csv", stations)
    if only in (None, "drawing"):
        import jig_drawing  # noqa: PLC0415
        frame, lay = layouts["jenga_stop_jig_75x25x15.stl"]
        jig_drawing.write_drawing(out / "jig_workshop_drawing", lay, frame)
    if only in (None, "md"):
        (out / "JIG_UNCERTAINTY.md").write_text(score_trials.uncertainty_markdown(layouts))
    result["layouts"] = {fn: lay for fn, (frame, lay) in layouts.items()}
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", choices=("pdf", "stl", "drawing", "md"), default=None)
    a = ap.parse_args(argv)
    res = generate(a.out, a.only)
    for fn, lay in res["layouts"].items():
        x0, y0, x1, y1 = lay.plate
        print(f"{fn}: plate {x1 - x0:.1f} x {y1 - y0:.1f} x {lay.params.plate_t + lay.params.fence_h:.1f} mm, "
              f"{len(lay.pockets)} pockets")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
